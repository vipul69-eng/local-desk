import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  VoiceErrorPayload,
  VoiceLevelPayload,
  VoicePhase,
  VoiceStatus,
  VoiceTranscriptPayload,
  VoiceTtsStatePayload,
} from "../types";

interface VoiceBargeInPayload {
  windowLabel: string;
}

interface UseLocalVoiceOptions {
  windowLabel: "main" | "quick-bar";
  languageName: string;
  isStreaming: boolean;
  isCapturingScreen?: boolean;
  hasStreamingText?: boolean;
  onFinalTranscript: (transcript: string) => void | Promise<void>;
  onInterruptStream?: () => void;
}

interface BrowserSpeechRecognition extends EventTarget {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  start(): void;
  stop(): void;
  abort(): void;
  onresult: ((event: any) => void) | null;
  onerror: ((event: any) => void) | null;
  onend: (() => void) | null;
}

const CONVERSATIONAL_CUE_WORDS = new Set([
  "wait",
  "stop",
  "pause",
  "hold",
  "cancel",
  "quiet",
  "actually",
  "listen",
  "no",
  "nope",
  "yes",
  "yeah",
  "yep",
  "okay",
  "ok",
  "next",
  "back",
  "skip",
  "done",
  "why",
  "how",
  "where",
  "what",
]);

const CONTRACTION_MAP: Record<string, string[]> = {
  "you're": ["you", "are"],
  youre: ["you", "are"],
  "it's": ["it", "is"],
  "i'm": ["i", "am"],
  im: ["i", "am"],
  "that's": ["that", "is"],
  thats: ["that", "is"],
  "there's": ["there", "is"],
  theres: ["there", "is"],
  "what's": ["what", "is"],
  whats: ["what", "is"],
  "here's": ["here", "is"],
  heres: ["here", "is"],
  "let's": ["let", "us"],
  "can't": ["cannot"],
  cant: ["cannot"],
  "don't": ["do", "not"],
  dont: ["do", "not"],
  "doesn't": ["does", "not"],
  doesnt: ["does", "not"],
  "isn't": ["is", "not"],
  isnt: ["is", "not"],
  "aren't": ["are", "not"],
  arent: ["are", "not"],
  "won't": ["will", "not"],
  wont: ["will", "not"],
  "we're": ["we", "are"],
  "they're": ["they", "are"],
  theyre: ["they", "are"],
  "i'll": ["i", "will"],
  "you'll": ["you", "will"],
  "we'll": ["we", "will"],
  "i've": ["i", "have"],
  "you've": ["you", "have"],
};

function mapLanguageToBcp47(languageName: string): string {
  const low = languageName.toLowerCase();
  if (low.includes("hin")) return "hi-IN";
  if (low.includes("spa")) return "es-ES";
  if (low.includes("fre")) return "fr-FR";
  if (low.includes("ger")) return "de-DE";
  return "en-US";
}

function cleanSpeechTextClient(raw: string): string {
  return raw
    .replace(/```[\s\S]*?```/g, " See the code snippet in chat. ")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\[[^\]]*(?:\.pdf|\.docx|p\.\s*\d+|page\s+\d+)[^\]]*\]/gi, "")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/[*_`~#>]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function expandRawWordToTokens(rawWord: string): string[] {
  const cleaned = rawWord
    .toLowerCase()
    .replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "")
    .replace(/’/g, "'");
  if (!cleaned) return [];
  if (CONTRACTION_MAP[cleaned]) {
    return CONTRACTION_MAP[cleaned];
  }
  return cleaned
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

interface WordTokenEntry {
  rawWord: string;
  tokens: string[];
}

function tokenizeWithWordMap(rawText: string): {
  entries: WordTokenEntry[];
  flatTokens: string[];
  tokenToWordIdx: number[];
} {
  const entries: WordTokenEntry[] = [];
  const flatTokens: string[] = [];
  const tokenToWordIdx: number[] = [];

  for (const rawWord of rawText.trim().split(/\s+/).filter(Boolean)) {
    const tokens = expandRawWordToTokens(rawWord);
    const wordIdx = entries.length;
    entries.push({ rawWord, tokens });
    for (const tok of tokens) {
      flatTokens.push(tok);
      tokenToWordIdx.push(wordIdx);
    }
  }
  return { entries, flatTokens, tokenToWordIdx };
}

function isOneEditOrLess(a: string, b: string): boolean {
  if (a === b) return true;
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > 1) return false;

  let i = 0;
  let j = 0;
  let edits = 0;
  while (i < la && j < lb) {
    if (a[i] === b[j]) {
      i++;
      j++;
    } else {
      edits++;
      if (edits > 1) return false;
      if (la > lb) i++;
      else if (lb > la) j++;
      else {
        i++;
        j++;
      }
    }
  }
  if (i < la || j < lb) edits++;
  return edits <= 1;
}

function tokensRoughlyMatch(a: string, b: string): boolean {
  if (a === b) return true;
  const minLen = Math.min(a.length, b.length);
  const diff = Math.abs(a.length - b.length);
  if (minLen >= 4 && diff <= 2 && (a.startsWith(b) || b.startsWith(a))) {
    return true;
  }
  if (minLen >= 5 && isOneEditOrLess(a, b)) {
    return true;
  }
  return false;
}

function isQuietVoiceCommand(raw: string): boolean {
  const command = raw
    .trim()
    .toLowerCase()
    .replace(/[.!?…]+$/g, "")
    .replace(/[,\s]+/g, " ");
  return /^(?:(?:please|hey local desk|local desk) )?(?:quiet|be quiet|stop speaking|stop talking|end call|end voice(?: chat)?|turn (?:the )?voice(?: mode)? off|turn off voice(?: mode)?|disable voice(?: mode)?|no more voice)$/.test(
    command
  );
}

/**
 * Measures the longest sequential (ordered) prefix of `heardTokens` that aligns with
 * a contiguous window inside `refTokens` (allowing at most 1 minor STT drop/substitution per 4 words).
 */
function longestOrderedEchoPrefix(heardTokens: string[], refTokens: string[]): number {
  if (heardTokens.length === 0 || refTokens.length === 0) return 0;

  let bestConsumed = 0;

  for (let r = 0; r < refTokens.length; r++) {
    if (!tokensRoughlyMatch(heardTokens[0], refTokens[r])) continue;

    let h = 0;
    let k = r;
    let matched = 0;
    let mismatches = 0;

    while (h < heardTokens.length && k < refTokens.length) {
      if (tokensRoughlyMatch(heardTokens[h], refTokens[k])) {
        matched++;
        h++;
        k++;
      } else if (
        mismatches < Math.floor((matched + 1) / 3) &&
        h + 1 < heardTokens.length &&
        k + 1 < refTokens.length &&
        tokensRoughlyMatch(heardTokens[h + 1], refTokens[k + 1])
      ) {
        // 1 substituted word in a longer sequential TTS phrase
        mismatches++;
        h++;
        k++;
      } else if (
        mismatches < Math.floor((matched + 1) / 3) &&
        k + 1 < refTokens.length &&
        tokensRoughlyMatch(heardTokens[h], refTokens[k + 1])
      ) {
        // 1 quiet TTS word skipped by STT
        mismatches++;
        k++;
      } else {
        break;
      }

      if (matched >= 2 && matched / h >= 0.75 && h > bestConsumed) {
        bestConsumed = h;
      }
    }
  }

  return bestConsumed;
}

interface EchoAnalysisResult {
  isEcho: boolean;
  shouldBargeIn: boolean;
  cleanUserText: string;
}

/**
 * Distinguishes sequential speaker echo from real user speech (even if the user
 * asks a short question or reuses words the assistant just spoke).
 */
function analyzeTranscriptAgainstEcho(
  heardRaw: string,
  assistantReferenceRaw: string,
  ttsCurrentlyPlaying: boolean
): EchoAnalysisResult {
  const trimmed = heardRaw.trim();
  if (!trimmed) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }
  if (isQuietVoiceCommand(trimmed)) {
    return { isEcho: false, shouldBargeIn: true, cleanUserText: trimmed };
  }

  const { entries, flatTokens: heardTokens, tokenToWordIdx } = tokenizeWithWordMap(trimmed);
  if (heardTokens.length === 0) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }

  const { flatTokens: refTokens } = tokenizeWithWordMap(assistantReferenceRaw.slice(-900));
  if (refTokens.length === 0) {
    return {
      isEcho: false,
      shouldBargeIn:
        heardTokens.length >= 2 || CONVERSATIONAL_CUE_WORDS.has(heardTokens[0]),
      cleanUserText: trimmed,
    };
  }

  // Single-word check while TTS is actively playing out of speakers
  if (heardTokens.length === 1) {
    const word = heardTokens[0];
    const recentTail = refTokens.slice(-14);
    const inRecentTail = recentTail.some((rt) => tokensRoughlyMatch(word, rt));

    if (CONVERSATIONAL_CUE_WORDS.has(word) && !inRecentTail) {
      return { isEcho: false, shouldBargeIn: true, cleanUserText: trimmed };
    }
    if (ttsCurrentlyPlaying && inRecentTail) {
      return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
    }
    return {
      isEcho: false,
      shouldBargeIn: !ttsCurrentlyPlaying || CONVERSATIONAL_CUE_WORDS.has(word),
      cleanUserText: trimmed,
    };
  }

  // Check if the entire heard phrase is a sequential ordered run from TTS output
  const prefixTokens = longestOrderedEchoPrefix(heardTokens, refTokens);
  if (prefixTokens >= heardTokens.length) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }

  // Strip a leading TTS bleed prefix only when it's a clear >=3-token sequential run
  // (or followed immediately by an interruption cue word like "wait" / "no" / "stop"),
  // so user sentences like "Click the Downloads tab" never lose their opening verb.
  let stripWordCount = 0;
  const nextTokAfterPrefix = heardTokens[prefixTokens] ?? "";
  if (
    prefixTokens >= 3 ||
    (prefixTokens >= 1 && CONVERSATIONAL_CUE_WORDS.has(nextTokAfterPrefix))
  ) {
    const lastEchoWordIdx = tokenToWordIdx[prefixTokens - 1] ?? -1;
    stripWordCount = lastEchoWordIdx + 1;
  }

  const remainingEntries = entries.slice(stripWordCount);
  const cleanUserText = remainingEntries
    .map((e) => e.rawWord)
    .join(" ")
    .trim();
  const remTokens = remainingEntries.flatMap((e) => e.tokens);

  if (!cleanUserText || remTokens.length === 0) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }

  // Verify the remaining slice isn't itself another sequential TTS echo chunk
  const remEchoLen = longestOrderedEchoPrefix(remTokens, refTokens);
  if (remTokens.length >= 2 && remEchoLen >= remTokens.length) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }

  return {
    isEcho: false,
    shouldBargeIn: true,
    cleanUserText,
  };
}

export function useLocalVoice({
  windowLabel,
  languageName,
  isStreaming,
  isCapturingScreen = false,
  hasStreamingText = false,
  onFinalTranscript,
  onInterruptStream,
}: UseLocalVoiceOptions) {
  const storageKeyTts = `local_desk_tts_${windowLabel}`;

  const [ttsEnabled, setTtsEnabled] = useState<boolean>(() => {
    try {
      return localStorage.getItem(storageKeyTts) === "1";
    } catch {
      return false;
    }
  });
  const [isCallActive, setIsCallActive] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [justInterrupted, setJustInterrupted] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [missingPermission, setMissingPermission] = useState<"microphone" | "speech" | null>(null);
  const [permissionDeniedHint, setPermissionDeniedHint] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const statusRef = useRef<VoiceStatus | null>(null);
  const ttsEnabledRef = useRef(ttsEnabled);
  const isCallActiveRef = useRef(isCallActive);
  const isMutedRef = useRef(isMuted);
  const isListeningRef = useRef(isListening);
  const isSpeakingRef = useRef(isSpeaking);
  const isStreamingRef = useRef(isStreaming);
  const languageRef = useRef(languageName);
  const onFinalRef = useRef(onFinalTranscript);
  const onInterruptRef = useRef(onInterruptStream);

  const browserRecRef = useRef<BrowserSpeechRecognition | null>(null);
  const browserSilenceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const browserAccumTextRef = useRef("");
  const browserTouchedTtsRef = useRef(false);
  const listenerStartInFlightRef = useRef(false);

  const spokenTurnHistoryRef = useRef("");
  const latestStreamTextRef = useRef("");
  const lastTtsEndedAtRef = useRef(0);
  const bargeInUnlockedRef = useRef(false);
  const activeTurnSuppressedRef = useRef(false);
  const activeStreamMsgIdRef = useRef<string | null>(null);
  const spokenCursorRef = useRef(0);
  const firstClauseInTurnRef = useRef(true);
  const interruptedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  ttsEnabledRef.current = ttsEnabled;
  isCallActiveRef.current = isCallActive;
  isMutedRef.current = isMuted;
  isListeningRef.current = isListening;
  isSpeakingRef.current = isSpeaking;
  isStreamingRef.current = isStreaming;
  languageRef.current = languageName;
  onFinalRef.current = onFinalTranscript;
  onInterruptRef.current = onInterruptStream;

  const getAssistantReferencePool = useCallback(() => {
    return `${spokenTurnHistoryRef.current} ${latestStreamTextRef.current}`.trim();
  }, []);

  const isWithinTtsEchoWindow = useCallback((msAfterEnd = 850) => {
    if (isSpeakingRef.current) return true;
    const elapsed = Date.now() - lastTtsEndedAtRef.current;
    return lastTtsEndedAtRef.current > 0 && elapsed < msAfterEnd;
  }, []);

  const stopSpeaking = useCallback(async (forBargeIn = false) => {
    if (isSpeakingRef.current) {
      lastTtsEndedAtRef.current = Date.now();
    }
    setIsSpeaking(false);
    isSpeakingRef.current = false;
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    await invoke("stop_speaking", { forBargeIn }).catch(() => {});
  }, []);

  const flashInterruptedBadge = useCallback(() => {
    setJustInterrupted(true);
    if (interruptedTimerRef.current) {
      clearTimeout(interruptedTimerRef.current);
    }
    interruptedTimerRef.current = setTimeout(() => {
      setJustInterrupted(false);
    }, 1800);
  }, []);

  const performMidSpeechBargeIn = useCallback(
    (alreadyStoppedNatively = false) => {
      activeTurnSuppressedRef.current = true;
      bargeInUnlockedRef.current = true;

      if (alreadyStoppedNatively) {
        if (isSpeakingRef.current) {
          lastTtsEndedAtRef.current = Date.now();
        }
        setIsSpeaking(false);
        isSpeakingRef.current = false;
        if (typeof window !== "undefined" && "speechSynthesis" in window) {
          window.speechSynthesis.cancel();
        }
      } else {
        void stopSpeaking(true);
      }

      if (isStreamingRef.current) {
        onInterruptRef.current?.();
      }
      flashInterruptedBadge();
    },
    [flashInterruptedBadge, stopSpeaking]
  );

  const enqueueSpeechChunk = useCallback(
    async (rawChunk: string, interrupt: boolean) => {
      if (activeTurnSuppressedRef.current) return;
      const cleaned = cleanSpeechTextClient(rawChunk);
      if (!cleaned) return;

      bargeInUnlockedRef.current = false;
      browserTouchedTtsRef.current = true;
      spokenTurnHistoryRef.current = `${spokenTurnHistoryRef.current} ${cleaned}`
        .trim()
        .slice(-900);

      try {
        const handledNatively = await invoke<boolean>("speak_text", {
          windowLabel,
          text: cleaned,
          language: languageRef.current,
          interrupt,
          rate: 1.04,
        });
        if (handledNatively) {
          if (!activeTurnSuppressedRef.current) {
            setIsSpeaking(true);
            isSpeakingRef.current = true;
          }
          return;
        }
      } catch {
        // Fall through to WebView speechSynthesis
      }

      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        if (activeTurnSuppressedRef.current) return;
        if (interrupt) {
          window.speechSynthesis.cancel();
        }
        const utter = new SpeechSynthesisUtterance(cleaned);
        utter.lang = mapLanguageToBcp47(languageRef.current);
        utter.rate = 1.03;
        utter.onstart = () => {
          browserTouchedTtsRef.current = true;
          setIsSpeaking(true);
          isSpeakingRef.current = true;
        };
        utter.onend = () => {
          if (!window.speechSynthesis.speaking && !window.speechSynthesis.pending) {
            lastTtsEndedAtRef.current = Date.now();
            setIsSpeaking(false);
            isSpeakingRef.current = false;
            if (browserRecRef.current && !bargeInUnlockedRef.current) {
              setTimeout(() => {
                if (!isSpeakingRef.current && !bargeInUnlockedRef.current) {
                  browserAccumTextRef.current = "";
                  browserTouchedTtsRef.current = false;
                  browserRecRef.current?.abort();
                }
              }, 420);
            }
          }
        };
        utter.onerror = () => {
          lastTtsEndedAtRef.current = Date.now();
          setIsSpeaking(false);
          isSpeakingRef.current = false;
        };
        setIsSpeaking(true);
        isSpeakingRef.current = true;
        window.speechSynthesis.speak(utter);
      }
    },
    [windowLabel]
  );

  const prepareTurnForSpeech = useCallback((assistantMessageId?: string) => {
    spokenCursorRef.current = 0;
    firstClauseInTurnRef.current = true;
    activeTurnSuppressedRef.current = false;
    bargeInUnlockedRef.current = false;
    spokenTurnHistoryRef.current = "";
    latestStreamTextRef.current = "";
    activeStreamMsgIdRef.current = assistantMessageId ?? "__next__";
  }, []);

  const resetSpeechTurn = useCallback(() => {
    prepareTurnForSpeech("__next__");
  }, [prepareTurnForSpeech]);

  const feedAssistantStream = useCallback(
    (fullText: string, streamDone: boolean, messageId?: string) => {
      latestStreamTextRef.current = cleanSpeechTextClient(fullText).slice(-900);

      if ((!ttsEnabledRef.current && !isCallActiveRef.current) || activeTurnSuppressedRef.current) {
        return;
      }

      if (activeStreamMsgIdRef.current === null) {
        return;
      }
      if (activeStreamMsgIdRef.current === "__next__" && messageId) {
        activeStreamMsgIdRef.current = messageId;
      } else if (messageId && activeStreamMsgIdRef.current !== messageId) {
        return;
      }

      let cursor = spokenCursorRef.current;
      if (cursor > fullText.length) {
        cursor = 0;
        spokenCursorRef.current = 0;
      }

      while (cursor < fullText.length) {
        const slice = fullText.slice(cursor);

        const fenceIdx = slice.indexOf("```");
        if (fenceIdx === 0) {
          const closeFence = slice.indexOf("```", 3);
          if (closeFence === -1) {
            if (streamDone) {
              spokenCursorRef.current = fullText.length;
              activeStreamMsgIdRef.current = null;
            }
            return;
          }
          const shouldInterrupt = firstClauseInTurnRef.current;
          firstClauseInTurnRef.current = false;
          void enqueueSpeechChunk("See the code snippet in chat.", shouldInterrupt);
          cursor += closeFence + 3;
          spokenCursorRef.current = cursor;
          continue;
        }

        const searchable = fenceIdx > 0 ? slice.slice(0, fenceIdx) : slice;
        let splitAt = -1;
        const isFirstChunk = firstClauseInTurnRef.current;
        const minChars = isFirstChunk ? 16 : 24;

        for (let i = minChars; i < searchable.length; i++) {
          const ch = searchable[i];
          const next = searchable[i + 1];
          const isSentenceBreak =
            ch === "\n" ||
            ((ch === "." || ch === "?" || ch === "!" || ch === ":") &&
              (next === " " || next === "\n"));
          const isFastClauseBreak =
            (isFirstChunk || i >= 95) &&
            (ch === "," || ch === ";" || ch === "—" || ch === "–") &&
            next === " ";

          if (isSentenceBreak || isFastClauseBreak) {
            splitAt = i + 1;
            break;
          }
        }

        if (splitAt !== -1) {
          const chunkText = searchable.slice(0, splitAt);
          const shouldInterrupt = firstClauseInTurnRef.current;
          firstClauseInTurnRef.current = false;
          void enqueueSpeechChunk(chunkText, shouldInterrupt);
          cursor += splitAt;
          spokenCursorRef.current = cursor;
          continue;
        }

        if (fenceIdx > 0) {
          const beforeFence = slice.slice(0, fenceIdx);
          if (beforeFence.trim().length > 0) {
            const shouldInterrupt = firstClauseInTurnRef.current;
            firstClauseInTurnRef.current = false;
            void enqueueSpeechChunk(beforeFence, shouldInterrupt);
          }
          cursor += fenceIdx;
          spokenCursorRef.current = cursor;
          continue;
        }

        if (streamDone) {
          const tail = fullText.slice(cursor);
          if (tail.trim().length > 0) {
            const shouldInterrupt = firstClauseInTurnRef.current;
            firstClauseInTurnRef.current = false;
            void enqueueSpeechChunk(tail, shouldInterrupt);
          }
          spokenCursorRef.current = fullText.length;
          activeStreamMsgIdRef.current = null;
        }
        break;
      }
    },
    [enqueueSpeechChunk]
  );

  const speakMessageOnce = useCallback(
    async (fullText: string) => {
      activeTurnSuppressedRef.current = false;
      bargeInUnlockedRef.current = false;
      spokenTurnHistoryRef.current = "";
      latestStreamTextRef.current = cleanSpeechTextClient(fullText).slice(-900);
      await enqueueSpeechChunk(fullText, true);
    },
    [enqueueSpeechChunk]
  );

  const checkPermissions = useCallback(
    async (prompt = false): Promise<VoiceStatus | null> => {
      try {
        const st = await invoke<VoiceStatus>("check_voice_status", { prompt });
        statusRef.current = st;
        if (st.nativeSttSupported) {
          if (!st.micPermission) {
            setMissingPermission("microphone");
            setPermissionDeniedHint(st.micStatus === "denied");
          } else if (!st.speechPermission) {
            setMissingPermission("speech");
            setPermissionDeniedHint(st.speechStatus === "denied");
          } else {
            setMissingPermission(null);
            setPermissionDeniedHint(false);
          }
        } else {
          setMissingPermission(null);
          setPermissionDeniedHint(false);
        }
        return st;
      } catch (err) {
        setVoiceError(String(err));
        return null;
      }
    },
    []
  );

  const dispatchUserUtterance = useCallback(
    (rawTranscript: string) => {
      const transcript = rawTranscript.trim();
      if (!transcript) return;

      if (isQuietVoiceCommand(transcript)) {
        setIsCallActive(false);
        isCallActiveRef.current = false;
        setIsMuted(false);
        isMutedRef.current = false;
        setIsListening(false);
        isListeningRef.current = false;
        setLiveTranscript("");
        setMicLevel(0);
        if (isStreamingRef.current) {
          onInterruptRef.current?.();
        }
        browserRecRef.current?.abort();
        browserRecRef.current = null;
        void invoke("cancel_voice_listening").catch(() => {});
        void stopSpeaking(false);
        return;
      }

      let finalUserText = transcript;
      const overlappedTts =
        bargeInUnlockedRef.current ||
        browserTouchedTtsRef.current ||
        isWithinTtsEchoWindow(900);

      if (overlappedTts) {
        const analysis = analyzeTranscriptAgainstEcho(
          transcript,
          getAssistantReferencePool(),
          isSpeakingRef.current
        );
        if (analysis.isEcho || !analysis.cleanUserText) {
          bargeInUnlockedRef.current = false;
          browserTouchedTtsRef.current = false;
          return;
        }
        finalUserText = analysis.cleanUserText;
      }

      bargeInUnlockedRef.current = false;
      browserTouchedTtsRef.current = false;

      if (isSpeakingRef.current || isStreamingRef.current) {
        performMidSpeechBargeIn(false);
      }

      prepareTurnForSpeech("__next__");
      void onFinalRef.current(finalUserText);
    },
    [
      getAssistantReferencePool,
      isWithinTtsEchoWindow,
      performMidSpeechBargeIn,
      prepareTurnForSpeech,
      stopSpeaking,
    ]
  );

  const ensureMicRunning = useCallback(
    async (interruptCurrentOutput: boolean): Promise<boolean> => {
      if (isListeningRef.current || listenerStartInFlightRef.current) return true;
      listenerStartInFlightRef.current = true;

      try {
        setVoiceError(null);

        if (interruptCurrentOutput) {
          await stopSpeaking(false);
          if (isStreamingRef.current) {
            onInterruptRef.current?.();
          }
        }

        const st = await checkPermissions(true);
        if (!st) return false;

        if (st.nativeSttSupported) {
          if (!st.micPermission) {
            setMissingPermission("microphone");
            return false;
          }
          if (!st.speechPermission) {
            setMissingPermission("speech");
            return false;
          }

          setLiveTranscript("");
          setMicLevel(0);
          await invoke("start_voice_listening", {
            windowLabel,
            language: languageRef.current,
            continuous: true,
            interruptTts: interruptCurrentOutput,
          });
          setIsListening(true);
          isListeningRef.current = true;
          return true;
        }

        // Browser Web Speech API continuous fallback (Windows / Linux)
        const SpeechRecCtor =
          (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
        if (!SpeechRecCtor) {
          setVoiceError("Speech recognition is not supported in this system WebView.");
          return false;
        }

        browserRecRef.current?.abort();
        const rec: BrowserSpeechRecognition = new SpeechRecCtor();
        rec.lang = mapLanguageToBcp47(languageRef.current);
        rec.continuous = true;
        rec.interimResults = true;
        browserAccumTextRef.current = "";
        browserTouchedTtsRef.current = isSpeakingRef.current;
        setLiveTranscript("");

        const commitBrowserUtterance = () => {
          if (browserSilenceTimerRef.current) {
            clearTimeout(browserSilenceTimerRef.current);
            browserSilenceTimerRef.current = null;
          }
          const finalTxt = browserAccumTextRef.current.trim();
          browserAccumTextRef.current = "";
          setLiveTranscript("");
          if (finalTxt) {
            dispatchUserUtterance(finalTxt);
          }
        };

        rec.onresult = (ev: any) => {
          let turnText = "";
          for (let i = ev.resultIndex ?? 0; i < ev.results.length; i++) {
            turnText += ev.results[i][0].transcript;
          }
          const clean = turnText.trim();
          if (!clean) return;

          if (isSpeakingRef.current) {
            browserTouchedTtsRef.current = true;
          }

          let displayClean = clean;
          if (
            isSpeakingRef.current ||
            browserTouchedTtsRef.current ||
            isWithinTtsEchoWindow(850)
          ) {
            const analysis = analyzeTranscriptAgainstEcho(
              clean,
              getAssistantReferencePool(),
              isSpeakingRef.current
            );
            if (analysis.isEcho) {
              return;
            }
            displayClean = analysis.cleanUserText;
            if (analysis.shouldBargeIn && (isSpeakingRef.current || isStreamingRef.current)) {
              performMidSpeechBargeIn(false);
            }
          } else if (isStreamingRef.current) {
            performMidSpeechBargeIn(false);
          }

          browserAccumTextRef.current = displayClean;
          setLiveTranscript(displayClean);

          if (browserSilenceTimerRef.current) {
            clearTimeout(browserSilenceTimerRef.current);
          }
          if (!isSpeakingRef.current || bargeInUnlockedRef.current) {
            browserSilenceTimerRef.current = setTimeout(commitBrowserUtterance, 1000);
          }
        };

        rec.onerror = (ev: any) => {
          if (ev?.error && ev.error !== "no-speech" && ev.error !== "aborted") {
            setVoiceError(`Voice error: ${ev.error}`);
            setIsCallActive(false);
            isCallActiveRef.current = false;
          }
          setIsListening(false);
          isListeningRef.current = false;
        };

        rec.onend = () => {
          setIsListening(false);
          isListeningRef.current = false;
          setMicLevel(0);
          if (browserAccumTextRef.current.trim() && !isSpeakingRef.current) {
            commitBrowserUtterance();
          }
          if (isCallActiveRef.current && !isMutedRef.current) {
            setTimeout(() => {
              if (isCallActiveRef.current && !isMutedRef.current && !isListeningRef.current) {
                void ensureMicRunning(false);
              }
            }, 160);
          }
        };

        browserRecRef.current = rec;
        rec.start();
        setIsListening(true);
        isListeningRef.current = true;
        return true;
      } catch (err) {
        setIsListening(false);
        isListeningRef.current = false;
        setVoiceError(String(err));
        return false;
      } finally {
        listenerStartInFlightRef.current = false;
      }
    },
    [
      checkPermissions,
      dispatchUserUtterance,
      getAssistantReferencePool,
      isWithinTtsEchoWindow,
      performMidSpeechBargeIn,
      stopSpeaking,
      windowLabel,
    ]
  );

  const startCall = useCallback(async () => {
    setVoiceError(null);
    setJustInterrupted(false);
    setIsMuted(false);
    isMutedRef.current = false;

    if (!ttsEnabledRef.current) {
      setTtsEnabled(true);
      ttsEnabledRef.current = true;
      try {
        localStorage.setItem(storageKeyTts, "1");
      } catch {
        // Ignore storage error
      }
    }

    setIsCallActive(true);
    isCallActiveRef.current = true;
    const ok = await ensureMicRunning(true);
    if (!ok) {
      setIsCallActive(false);
      isCallActiveRef.current = false;
    }
  }, [ensureMicRunning, storageKeyTts]);

  const endCall = useCallback(async () => {
    setIsCallActive(false);
    isCallActiveRef.current = false;
    setIsMuted(false);
    isMutedRef.current = false;
    setIsListening(false);
    isListeningRef.current = false;
    setJustInterrupted(false);
    setLiveTranscript("");
    setMicLevel(0);
    activeTurnSuppressedRef.current = true;
    bargeInUnlockedRef.current = false;

    if (browserSilenceTimerRef.current) {
      clearTimeout(browserSilenceTimerRef.current);
      browserSilenceTimerRef.current = null;
    }
    browserAccumTextRef.current = "";
    if (browserRecRef.current) {
      browserRecRef.current.abort();
      browserRecRef.current = null;
    }
    await invoke("cancel_voice_listening").catch(() => {});
    await stopSpeaking(false);
  }, [stopSpeaking]);

  const commitUtteranceNow = useCallback(async () => {
    if (!isListeningRef.current) return;
    if (browserRecRef.current) {
      if (browserSilenceTimerRef.current) {
        clearTimeout(browserSilenceTimerRef.current);
        browserSilenceTimerRef.current = null;
      }
      const txt = browserAccumTextRef.current.trim();
      browserAccumTextRef.current = "";
      setLiveTranscript("");
      if (txt) {
        dispatchUserUtterance(txt);
      }
      return;
    }
    await invoke("stop_voice_listening").catch(() => {});
  }, [dispatchUserUtterance]);

  const toggleMute = useCallback(async () => {
    if (!isCallActiveRef.current) return;
    const nextMuted = !isMutedRef.current;
    setIsMuted(nextMuted);
    isMutedRef.current = nextMuted;

    if (nextMuted) {
      setIsListening(false);
      isListeningRef.current = false;
      setLiveTranscript("");
      setMicLevel(0);
      if (browserRecRef.current) {
        browserRecRef.current.abort();
        browserRecRef.current = null;
      }
      await invoke("cancel_voice_listening").catch(() => {});
    } else {
      await ensureMicRunning(false);
    }
  }, [ensureMicRunning]);

  const toggleListening = useCallback(async () => {
    if (!isCallActiveRef.current) {
      await startCall();
      return;
    }
    if (isMutedRef.current) {
      await toggleMute();
      return;
    }
    if (liveTranscript.trim().length > 0) {
      await commitUtteranceNow();
      return;
    }
    await endCall();
  }, [commitUtteranceNow, endCall, liveTranscript, startCall, toggleMute]);

  const toggleTts = useCallback(() => {
    setTtsEnabled((prev) => {
      const next = !prev;
      ttsEnabledRef.current = next;
      try {
        localStorage.setItem(storageKeyTts, next ? "1" : "0");
      } catch {
        // Ignore storage errors
      }
      if (!next) {
        void stopSpeaking(false);
      }
      return next;
    });
  }, [stopSpeaking, storageKeyTts]);

  const toggleHandsFree = useCallback(async () => {
    if (isCallActiveRef.current) {
      await endCall();
    } else {
      await startCall();
    }
  }, [endCall, startCall]);

  const openPermissionSettings = useCallback(async () => {
    const kind = missingPermission === "speech" ? "speech" : "microphone";
    await invoke("open_voice_permission_settings", { permission: kind }).catch(() => {});
  }, [missingPermission]);

  useEffect(() => {
    let disposed = false;
    const unsubs: Array<() => void> = [];

    void checkPermissions(false);

    async function setupListeners() {
      const unBargeIn = await listen<VoiceBargeInPayload>("voice-barge-in", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        performMidSpeechBargeIn(true);
      });
      if (disposed) return unBargeIn();
      unsubs.push(unBargeIn);

      const unTranscript = await listen<VoiceTranscriptPayload>("voice-transcript", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        const { text, isFinal } = e.payload;

        if (!isFinal) {
          if (isWithinTtsEchoWindow(850) || bargeInUnlockedRef.current) {
            const analysis = analyzeTranscriptAgainstEcho(
              text,
              getAssistantReferencePool(),
              isSpeakingRef.current
            );
            if (analysis.isEcho) {
              return;
            }
            if (analysis.shouldBargeIn && (isSpeakingRef.current || isStreamingRef.current)) {
              performMidSpeechBargeIn(false);
            }
            setLiveTranscript(analysis.cleanUserText);
            return;
          }

          if (isStreamingRef.current && text.trim().length > 0) {
            performMidSpeechBargeIn(false);
          }

          setLiveTranscript(text);
          return;
        }

        setLiveTranscript("");
        const trimmed = text.trim();
        if (trimmed.length > 0) {
          dispatchUserUtterance(trimmed);
        }
      });
      if (disposed) return unTranscript();
      unsubs.push(unTranscript);

      const unLevel = await listen<VoiceLevelPayload>("voice-level", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        setMicLevel(e.payload.level);
      });
      if (disposed) return unLevel();
      unsubs.push(unLevel);

      const unTts = await listen<VoiceTtsStatePayload>("voice-tts-state", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        if (!e.payload.speaking && isSpeakingRef.current) {
          lastTtsEndedAtRef.current = Date.now();
        }
        setIsSpeaking(e.payload.speaking);
        isSpeakingRef.current = e.payload.speaking;
      });
      if (disposed) return unTts();
      unsubs.push(unTts);

      const unErr = await listen<VoiceErrorPayload>("voice-error", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        setIsListening(false);
        isListeningRef.current = false;
        setIsCallActive(false);
        isCallActiveRef.current = false;
        setMicLevel(0);
        setVoiceError(e.payload.message);
      });
      if (disposed) return unErr();
      unsubs.push(unErr);
    }

    void setupListeners();

    return () => {
      disposed = true;
      if (interruptedTimerRef.current) {
        clearTimeout(interruptedTimerRef.current);
      }
      if (browserSilenceTimerRef.current) {
        clearTimeout(browserSilenceTimerRef.current);
      }
      unsubs.forEach((fn) => fn());
    };
  }, [
    checkPermissions,
    dispatchUserUtterance,
    getAssistantReferencePool,
    isWithinTtsEchoWindow,
    performMidSpeechBargeIn,
    windowLabel,
  ]);

  const userActivelyTalking = liveTranscript.trim().length > 0;

  const phase: VoicePhase = !isCallActive
    ? "idle"
    : userActivelyTalking
    ? "listening"
    : isCapturingScreen
    ? "capturing"
    : isStreaming && !hasStreamingText
    ? "thinking"
    : isStreaming && hasStreamingText
    ? "creating"
    : isSpeaking
    ? "speaking"
    : isMuted
    ? "muted"
    : "listening";

  return {
    phase,
    isCallActive,
    handsFree: isCallActive,
    isMuted,
    ttsEnabled,
    isListening,
    isSpeaking,
    justInterrupted,
    micLevel,
    liveTranscript,
    missingPermission,
    permissionDeniedHint,
    voiceError,
    setVoiceError,
    checkPermissions,
    openPermissionSettings,
    startCall,
    endCall,
    cancelListening: endCall,
    commitUtteranceNow,
    toggleListening,
    toggleMute,
    toggleTts,
    toggleHandsFree,
    stopSpeaking,
    prepareTurnForSpeech,
    resetSpeechTurn,
    feedAssistantStream,
    speakMessageOnce,
  };
}
