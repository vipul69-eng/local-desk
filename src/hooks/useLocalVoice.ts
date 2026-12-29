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

const BARGE_IN_CUE_WORDS = new Set([
  "wait",
  "stop",
  "hold",
  "pause",
  "actually",
  "hey",
  "listen",
  "cancel",
  "skip",
  "no",
  "nope",
  "okay",
  "ok",
]);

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

function normalizeWords(raw: string): string[] {
  return raw
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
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

function isSpeakerEcho(heardRaw: string, recentSpokenRaw: string): boolean {
  const heardWords = normalizeWords(heardRaw);
  if (heardWords.length === 0 || !recentSpokenRaw.trim()) return false;

  const heardJoined = heardWords.join(" ");
  const spokenTail = normalizeWords(recentSpokenRaw.slice(-360)).join(" ");
  if (!spokenTail) return false;

  if (heardWords.length >= 2 && heardJoined.length >= 7 && spokenTail.includes(heardJoined)) {
    return true;
  }
  return false;
}

function shouldTriggerMidSpeechBargeIn(partialRaw: string, recentSpokenRaw: string): boolean {
  if (isQuietVoiceCommand(partialRaw)) return true;

  const words = normalizeWords(partialRaw);
  if (words.length === 0) return false;

  if (isSpeakerEcho(partialRaw, recentSpokenRaw)) {
    return false;
  }

  const spokenTailWords = new Set(normalizeWords(recentSpokenRaw.slice(-160)));

  // Fast 1-word barge-in on clear conversational interjections ("wait", "stop", "hold", "actually"...)
  if (words.length === 1) {
    const w = words[0];
    return w.length >= 2 && BARGE_IN_CUE_WORDS.has(w) && !spokenTailWords.has(w);
  }

  // 2+ non-echo words from the user immediately interrupt TTS / generation
  const joined = words.join(" ");
  return joined.length >= 5;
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
  const listenerStartInFlightRef = useRef(false);

  const spokenTurnHistoryRef = useRef("");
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

  const stopSpeaking = useCallback(async () => {
    setIsSpeaking(false);
    isSpeakingRef.current = false;
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    await invoke("stop_speaking").catch(() => {});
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

  const performMidSpeechBargeIn = useCallback(() => {
    activeTurnSuppressedRef.current = true;
    if (isSpeakingRef.current) {
      void stopSpeaking();
    }
    if (isStreamingRef.current) {
      onInterruptRef.current?.();
    }
    flashInterruptedBadge();
  }, [flashInterruptedBadge, stopSpeaking]);

  const enqueueSpeechChunk = useCallback(
    async (rawChunk: string, interrupt: boolean) => {
      const cleaned = cleanSpeechTextClient(rawChunk);
      if (!cleaned) return;

      spokenTurnHistoryRef.current = `${spokenTurnHistoryRef.current} ${cleaned}`
        .trim()
        .slice(-700);

      try {
        const handledNatively = await invoke<boolean>("speak_text", {
          windowLabel,
          text: cleaned,
          language: languageRef.current,
          interrupt,
          rate: 1.04,
        });
        if (handledNatively) {
          setIsSpeaking(true);
          isSpeakingRef.current = true;
          return;
        }
      } catch {
        // Fall through to WebView speechSynthesis
      }

      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        if (interrupt) {
          window.speechSynthesis.cancel();
        }
        const utter = new SpeechSynthesisUtterance(cleaned);
        utter.lang = mapLanguageToBcp47(languageRef.current);
        utter.rate = 1.03;
        utter.onstart = () => {
          setIsSpeaking(true);
          isSpeakingRef.current = true;
        };
        utter.onend = () => {
          if (!window.speechSynthesis.speaking && !window.speechSynthesis.pending) {
            setIsSpeaking(false);
            isSpeakingRef.current = false;
          }
        };
        utter.onerror = () => {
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

  /// Prepare TTS state for a newly submitted prompt so streaming clauses speak immediately.
  const prepareTurnForSpeech = useCallback((assistantMessageId?: string) => {
    spokenCursorRef.current = 0;
    firstClauseInTurnRef.current = true;
    activeTurnSuppressedRef.current = false;
    spokenTurnHistoryRef.current = "";
    activeStreamMsgIdRef.current = assistantMessageId ?? "__next__";
  }, []);

  /// Backwards-compatible alias
  const resetSpeechTurn = useCallback(() => {
    prepareTurnForSpeech("__next__");
  }, [prepareTurnForSpeech]);

  /// Streams completed clauses/sentences into TTS while text is still being generated.
  const feedAssistantStream = useCallback(
    (fullText: string, streamDone: boolean, messageId?: string) => {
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
          // Speak the very first opening clause early on comma/semicolon/dash so there's minimal dead air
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
      spokenTurnHistoryRef.current = "";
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
        void stopSpeaking();
        return;
      }

      if (
        (isSpeakingRef.current || isStreamingRef.current) &&
        isSpeakerEcho(transcript, spokenTurnHistoryRef.current)
      ) {
        return;
      }

      if (isSpeakingRef.current || isStreamingRef.current) {
        performMidSpeechBargeIn();
      }

      prepareTurnForSpeech("__next__");
      void onFinalRef.current(transcript);
    },
    [performMidSpeechBargeIn, prepareTurnForSpeech, stopSpeaking]
  );

  const ensureMicRunning = useCallback(
    async (interruptCurrentOutput: boolean): Promise<boolean> => {
      if (isListeningRef.current || listenerStartInFlightRef.current) return true;
      listenerStartInFlightRef.current = true;

      try {
        setVoiceError(null);

        if (interruptCurrentOutput) {
          await stopSpeaking();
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

          if (
            (isSpeakingRef.current || isStreamingRef.current) &&
            shouldTriggerMidSpeechBargeIn(clean, spokenTurnHistoryRef.current)
          ) {
            performMidSpeechBargeIn();
          }

          browserAccumTextRef.current = clean;
          setLiveTranscript(clean);

          if (browserSilenceTimerRef.current) {
            clearTimeout(browserSilenceTimerRef.current);
          }
          browserSilenceTimerRef.current = setTimeout(commitBrowserUtterance, 1050);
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
          if (browserAccumTextRef.current.trim()) {
            commitBrowserUtterance();
          }
          if (isCallActiveRef.current && !isMutedRef.current) {
            setTimeout(() => {
              if (isCallActiveRef.current && !isMutedRef.current && !isListeningRef.current) {
                void ensureMicRunning(false);
              }
            }, 180);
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
    [checkPermissions, dispatchUserUtterance, performMidSpeechBargeIn, stopSpeaking, windowLabel]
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
    await stopSpeaking();
  }, [stopSpeaking]);

  /// Commits the user's currently spoken partial sentence immediately without ending the live call.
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

  /// Primary Mic button handler: starts Live Voice Chat, commits an in-progress sentence, or ends the call.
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
        void stopSpeaking();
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

  // Subscribe to native Rust voice events for this window
  useEffect(() => {
    let disposed = false;
    const unsubs: Array<() => void> = [];

    void checkPermissions(false);

    async function setupListeners() {
      const unTranscript = await listen<VoiceTranscriptPayload>("voice-transcript", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        const { text, isFinal } = e.payload;

        if (!isFinal) {
          if (
            (isSpeakingRef.current || isStreamingRef.current) &&
            isSpeakerEcho(text, spokenTurnHistoryRef.current)
          ) {
            return;
          }

          if (
            (isSpeakingRef.current || isStreamingRef.current) &&
            shouldTriggerMidSpeechBargeIn(text, spokenTurnHistoryRef.current)
          ) {
            performMidSpeechBargeIn();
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
  }, [checkPermissions, dispatchUserUtterance, performMidSpeechBargeIn, windowLabel]);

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
