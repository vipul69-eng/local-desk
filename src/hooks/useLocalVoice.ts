import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { joinSpokenFileNames, normalizeWhisperTranscript } from "../lib/whisperText";
import type {
  SpeechModelProgress,
  SpeechSetupNeed,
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
  /**
   * A request is being prepared (screen read, local screen command) but no reply streams yet.
   * "Stop", "wait" and ending the call must cancel it too.
   */
  isTurnPending?: boolean;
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

/**
 * After a new turn starts, the previous reply's words still count as the app's own voice for
 * this long. Audio of it that was still playing, or still being transcribed, at the turn change
 * must not come back as something the user said.
 */
const PREVIOUS_TURN_ECHO_MS = 4000;

/** Replies that must never be read aloud again. Ids are small, but the list is still capped. */
const STALE_SPEECH_ID_LIMIT = 200;

const STRICT_STOP_INTERJECTIONS = new Set([
  "wait",
  "stop",
  "pause",
  "hold",
  "hang",
  "cancel",
  "quiet",
  "actually",
  "hey",
]);

const TWO_WORD_BARGE_IN_PHRASES = new Set([
  "hold on",
  "hang on",
  "wait a",
  "one second",
  "one sec",
  "one moment",
  "excuse me",
  "stop speaking",
  "stop talking",
  "be quiet",
  "no wait",
  "wait what",
  "hey stop",
  "hey wait",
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
    .replace(/[*_`~#>|]/g, " ")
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

/** Ends the entire live voice call session. */
function isEndVoiceCallCommand(raw: string): boolean {
  const command = raw
    .trim()
    .toLowerCase()
    .replace(/[.!?…]+$/g, "")
    .replace(/[,\s]+/g, " ");
  return /^(?:(?:please|hey local desk|local desk) )?(?:end call|end voice(?: chat| mode)?|turn (?:the )?voice(?: mode| chat)? off|turn off voice(?: mode| chat)?|disable voice(?: mode| chat)?|exit voice(?: mode| chat)?|no more voice)$/.test(
    command
  );
}

/** Pauses assistant TTS/generation and waits silently for the user's next spoken prompt. */
function isPauseOnlyInterjection(raw: string): boolean {
  const command = raw
    .trim()
    .toLowerCase()
    .replace(/[.!?…]+$/g, "")
    .replace(/[,\s]+/g, " ");
  return /^(?:(?:please|hey|okay|ok) )?(?:wait|wait a (?:sec|second|minute|moment)|hold on|hang on|one (?:sec|second|moment)|just a (?:sec|second|moment)|pause|stop|stop speaking|stop talking|quiet|be quiet)$/.test(
    command
  );
}

/**
 * Seller's semi-global sequence alignment:
 * Returns `rowMin[i]` (for 0 <= i <= pattern.length), the minimum edit distance
 * to align `pattern[0..i-1]` against ANY contiguous span of `refTokens`.
 */
function computeSequentialEchoProfile(
  pattern: string[],
  refTokens: string[],
  allowTrailingPrefixMatch: boolean
): Uint16Array {
  const m = pattern.length;
  const n = refTokens.length;
  const rowMin = new Uint16Array(m + 1);
  if (m === 0) return rowMin;

  if (n === 0) {
    for (let i = 1; i <= m; i++) rowMin[i] = i;
    return rowMin;
  }

  let prev = new Uint16Array(n + 1);
  let curr = new Uint16Array(n + 1);

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    let bestInRow = i;
    const patTok = pattern[i - 1];
    const isLastPartialTok = allowTrailingPrefixMatch && i === m && patTok.length >= 2;

    for (let j = 1; j <= n; j++) {
      const refTok = refTokens[j - 1];
      const matched =
        tokensRoughlyMatch(patTok, refTok) ||
        (isLastPartialTok && refTok.startsWith(patTok));
      const sub = prev[j - 1] + (matched ? 0 : 1);
      const del = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const val = sub < del ? (sub < ins ? sub : ins) : del < ins ? del : ins;
      curr[j] = val;
      if (val < bestInRow) bestInRow = val;
    }

    rowMin[i] = bestInRow;
    const swap = prev;
    prev = curr;
    curr = swap;
  }

  return rowMin;
}

interface EchoAnalysisResult {
  isEcho: boolean;
  shouldBargeIn: boolean;
  cleanUserText: string;
}

/**
 * Separates speaker TTS bleed from genuine user speech using ordered sequence alignment
 * against only the text actually handed to TTS (`spokenReferenceRaw`).
 */
function analyzeTranscriptAgainstEcho(
  heardRaw: string,
  spokenReferenceRaw: string,
  ttsCurrentlyPlaying: boolean,
  isFinal: boolean
): EchoAnalysisResult {
  const trimmed = heardRaw.trim();
  if (!trimmed) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }
  if (isEndVoiceCallCommand(trimmed) || isPauseOnlyInterjection(trimmed)) {
    // Make sure a 1-word "wait"/"stop" wasn't literally spoken by TTS itself
    const quickToks = expandRawWordToTokens(trimmed);
    const { flatTokens: refCheck } = tokenizeWithWordMap(spokenReferenceRaw.slice(-1100));
    if (
      quickToks.length === 1 &&
      ttsCurrentlyPlaying &&
      refCheck.some((rt) => tokensRoughlyMatch(quickToks[0], rt))
    ) {
      return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
    }
    return { isEcho: false, shouldBargeIn: true, cleanUserText: trimmed };
  }

  const { entries, flatTokens: heardTokens, tokenToWordIdx } = tokenizeWithWordMap(trimmed);
  const m = heardTokens.length;
  if (m === 0) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }

  const { flatTokens: refTokens } = tokenizeWithWordMap(spokenReferenceRaw.slice(-1100));
  if (refTokens.length === 0) {
    return {
      isEcho: false,
      shouldBargeIn: isFinal || m >= 2 || STRICT_STOP_INTERJECTIONS.has(heardTokens[0]),
      cleanUserText: trimmed,
    };
  }

  // 1-word transcript handling
  if (m === 1) {
    const word = heardTokens[0];
    const inRef = refTokens.some((rt) => tokensRoughlyMatch(word, rt) || (!isFinal && word.length >= 2 && rt.startsWith(word)));

    if (STRICT_STOP_INTERJECTIONS.has(word) && !inRef) {
      return { isEcho: false, shouldBargeIn: true, cleanUserText: trimmed };
    }
    if (!isFinal && ttsCurrentlyPlaying) {
      // Wait ~150ms for word 2 during active TTS so a single misheard speaker syllable never self-interrupts
      return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
    }
    if (inRef && ttsCurrentlyPlaying) {
      return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
    }
    return { isEcho: false, shouldBargeIn: !ttsCurrentlyPlaying, cleanUserText: trimmed };
  }

  // 1. Whole-utterance sequential alignment check
  const rowMin = computeSequentialEchoProfile(heardTokens, refTokens, !isFinal);
  const maxWholeEchoEdits = Math.floor(m * 0.35);
  if (rowMin[m] <= maxWholeEchoEdits) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }

  // For a 2-word partial while TTS is actively playing out of speakers, if 1 of the 2 words
  // matches TTS, wait ~150ms for word 3 unless it's an explicit 2-word interruption phrase.
  if (!isFinal && ttsCurrentlyPlaying && m === 2 && rowMin[2] <= 1) {
    const twoWordPhrase = `${heardTokens[0]} ${heardTokens[1]}`;
    if (!TWO_WORD_BARGE_IN_PHRASES.has(twoWordPhrase)) {
      return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
    }
  }

  // 2. Prefix-echo + user-tail split: find the longest leading TTS echo prefix ending on a matched token
  let echoPrefixTokens = 0;
  for (let p = 1; p < m; p++) {
    if (rowMin[p] === rowMin[p - 1] && rowMin[p] <= Math.floor(p * 0.30)) {
      echoPrefixTokens = p;
    }
  }

  let stripWordCount = 0;
  const nextTok = heardTokens[echoPrefixTokens] ?? "";
  if (
    echoPrefixTokens >= 2 ||
    (echoPrefixTokens === 1 && STRICT_STOP_INTERJECTIONS.has(nextTok))
  ) {
    const lastEchoWordIdx = tokenToWordIdx[echoPrefixTokens - 1] ?? -1;
    stripWordCount = lastEchoWordIdx + 1;
  }

  const remainingEntries = entries.slice(stripWordCount);
  const cleanUserText = remainingEntries
    .map((e) => e.rawWord)
    .join(" ")
    .trim();
  const remTokens = remainingEntries.flatMap((e) => e.tokens);
  const remLen = remTokens.length;

  if (!cleanUserText || remLen === 0) {
    return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
  }

  // If we stripped a leading TTS echo prefix during a partial transcript while TTS is still playing,
  // don't trigger barge-in on a single trailing syllable (could be TTS mid-word); wait for 2+ user words.
  if (!isFinal && ttsCurrentlyPlaying && stripWordCount > 0) {
    if (remLen === 1) {
      const only = remTokens[0];
      const inRef = refTokens.some((rt) => tokensRoughlyMatch(only, rt) || (only.length >= 2 && rt.startsWith(only)));
      if (!STRICT_STOP_INTERJECTIONS.has(only) || inRef) {
        return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
      }
    } else if (remLen === 2) {
      const twoWord = `${remTokens[0]} ${remTokens[1]}`;
      const remProfile = computeSequentialEchoProfile(remTokens, refTokens, true);
      if (
        remProfile[2] <= 1 &&
        !TWO_WORD_BARGE_IN_PHRASES.has(twoWord) &&
        !STRICT_STOP_INTERJECTIONS.has(remTokens[0])
      ) {
        return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
      }
    }
  }

  // Verify the remaining user tail isn't itself another sequential TTS echo span
  if (remLen >= 2) {
    const remProfile = computeSequentialEchoProfile(remTokens, refTokens, !isFinal);
    if (remProfile[remLen] <= Math.floor(remLen * 0.35)) {
      return { isEcho: true, shouldBargeIn: false, cleanUserText: "" };
    }
  }

  return {
    isEcho: false,
    shouldBargeIn: true,
    cleanUserText,
  };
}

/**
 * Strict check that text is the user talking, not a misheard echo of the assistant's own voice.
 * Needs at least `minTokens` words, and most of them must NOT line up with what TTS just said.
 */
function isConfidentUserSpeech(text: string, spokenReferenceRaw: string, minTokens: number): boolean {
  const { flatTokens } = tokenizeWithWordMap(text);
  const n = flatTokens.length;
  if (n < minTokens) return false;
  const { flatTokens: refTokens } = tokenizeWithWordMap(spokenReferenceRaw.slice(-1100));
  if (refTokens.length === 0) return true;
  const profile = computeSequentialEchoProfile(flatTokens, refTokens, false);
  // At least 60% of the words must differ from any span of the spoken reply.
  if (profile[n] < Math.ceil(n * 0.6)) return false;
  // And individual words should mostly be absent from the reply (echo often gets reordered).
  const inRef = flatTokens.filter((t) => refTokens.some((r) => tokensRoughlyMatch(t, r))).length;
  return inRef / n <= 0.5;
}

/**
 * Raises a window's TTS epoch and returns it. The native side keeps ONE epoch for the whole app
 * (a stop raises it, older speak requests are dropped), but the main window and the quick bar
 * each run this hook. Plain per-window counters drift apart, and the window that lags behind then
 * has all of its speech silently dropped. Tying epochs to the wall clock keeps them comparable:
 * a turn started in either window outranks any earlier stop from the other one. Strictly
 * increasing per window even within one millisecond; integers far below 2^53, so they fit u64.
 */
function bumpTtsEpoch(epochRef: { current: number }): number {
  epochRef.current = Math.max(epochRef.current + 1, Date.now());
  return epochRef.current;
}

export function useLocalVoice({
  windowLabel,
  languageName,
  isStreaming,
  isCapturingScreen = false,
  hasStreamingText = false,
  isTurnPending = false,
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
  // Speech is transcribed by a local Whisper model. These say what is still missing for that
  // (shown only once the user actually tries to talk) and how its one-time download is going.
  const [speechSetup, setSpeechSetup] = useState<SpeechSetupNeed | null>(null);
  const [speechModelProgress, setSpeechModelProgress] = useState<SpeechModelProgress | null>(null);
  const [speechModelBytes, setSpeechModelBytes] = useState(0);
  /** Bumped when voice is switched off, so a start that was waiting on the download gives up. */
  const voiceStartGenRef = useRef(0);

  const statusRef = useRef<VoiceStatus | null>(null);
  const ttsEnabledRef = useRef(ttsEnabled);
  const isCallActiveRef = useRef(isCallActive);
  const isMutedRef = useRef(isMuted);
  const isListeningRef = useRef(isListening);
  const isSpeakingRef = useRef(isSpeaking);
  const isStreamingRef = useRef(isStreaming);
  const isTurnPendingRef = useRef(false);
  const languageRef = useRef(languageName);
  const onFinalRef = useRef(onFinalTranscript);
  const onInterruptRef = useRef(onInterruptStream);

  const browserRecRef = useRef<BrowserSpeechRecognition | null>(null);
  const browserSilenceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const browserAccumTextRef = useRef("");
  const browserTouchedTtsRef = useRef(false);
  const listenerStartInFlightRef = useRef(false);

  const spokenTurnHistoryRef = useRef("");
  // What the previous turn said aloud, kept as an echo reference until `prevSpokenUntilRef`.
  const prevSpokenTextRef = useRef("");
  const prevSpokenUntilRef = useRef(0);
  const lastTtsEndedAtRef = useRef(0);
  const bargeInUnlockedRef = useRef(false);
  const activeTurnSuppressedRef = useRef(false);
  // The reply whose stream is read aloud. Only an id given to prepareTurnForSpeech is ever bound.
  const activeStreamMsgIdRef = useRef<string | null>(null);
  // The reply the current speech turn belongs to. Unlike the binding above it stays set after
  // the whole reply has been handed to TTS, so abandonTurn knows whose audio is playing.
  const turnMsgIdRef = useRef<string | null>(null);
  // The last stop request sent to the native side. New speech waits for it, so a stop that
  // arrives late can never cut off the start of the next reply.
  const pendingStopRef = useRef<Promise<void> | null>(null);
  const spokenCursorRef = useRef(0);
  const firstClauseInTurnRef = useRef(true);
  const interruptedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Bumped on every stop / new turn so in-flight TTS chunks from an interrupted turn are dropped natively.
  // Wall-clock based (see bumpTtsEpoch) because the native epoch is shared by both windows.
  const ttsEpochRef = useRef(Date.now());
  // Assistant messages the user talked over: never resume reading them aloud.
  const staleSpeechMsgIdsRef = useRef<Set<string>>(new Set());
  // Last echo-free text heard while the user was interrupting, plus how many leading
  // words of the raw transcript were TTS echo. Used so the interruption is never lost.
  const lastCleanPartialRef = useRef("");
  const echoPrefixWordsRef = useRef(0);
  // True while the native microphone runs with system echo cancellation, i.e. the assistant's own
  // voice is already removed from the mic signal and the text echo filter is only a second layer.
  const echoCancelledRef = useRef(false);

  ttsEnabledRef.current = ttsEnabled;
  isCallActiveRef.current = isCallActive;
  isMutedRef.current = isMuted;
  isListeningRef.current = isListening;
  isSpeakingRef.current = isSpeaking;
  isStreamingRef.current = isStreaming;
  isTurnPendingRef.current = isTurnPending;
  languageRef.current = languageName;
  onFinalRef.current = onFinalTranscript;
  onInterruptRef.current = onInterruptStream;

  const isWithinTtsEchoWindow = useCallback((msAfterEnd = 1600) => {
    if (isSpeakingRef.current) return true;
    const elapsed = Date.now() - lastTtsEndedAtRef.current;
    return lastTtsEndedAtRef.current > 0 && elapsed < msAfterEnd;
  }, []);

  const stopSpeaking = useCallback(async (forBargeIn = false) => {
    if (isSpeakingRef.current) {
      lastTtsEndedAtRef.current = Date.now();
    }
    bumpTtsEpoch(ttsEpochRef);
    setIsSpeaking(false);
    isSpeakingRef.current = false;
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    // The native stop silences everything queued, whatever its epoch. Speech for the next turn
    // waits for this (see enqueueSpeechChunk) so the stop cannot land after it and cut it off.
    const stopped = invoke("stop_speaking", { forBargeIn, epoch: ttsEpochRef.current }).then(
      () => {},
      () => {}
    );
    pendingStopRef.current = stopped;
    await stopped;
    if (pendingStopRef.current === stopped) {
      pendingStopRef.current = null;
    }
  }, []);

  /**
   * The text the microphone may hear coming back from the speakers: what this turn has said so
   * far, plus, for a few seconds after a turn change, what the previous turn said.
   */
  const echoReference = useCallback((): string => {
    const current = spokenTurnHistoryRef.current;
    const previous = prevSpokenTextRef.current;
    if (!previous || Date.now() >= prevSpokenUntilRef.current) return current;
    return `${previous} ${current}`.trim();
  }, []);

  /** Starts a fresh spoken history for a new turn, keeping the old one briefly as echo reference. */
  const retireSpokenTurn = useCallback(() => {
    const spoken = spokenTurnHistoryRef.current.trim();
    if (spoken) {
      prevSpokenTextRef.current = spoken;
      prevSpokenUntilRef.current = Date.now() + PREVIOUS_TURN_ECHO_MS;
    }
    spokenTurnHistoryRef.current = "";
  }, []);

  /** Remembers that a reply must never be read aloud again. */
  const markSpeechStale = useCallback((messageId: string) => {
    const stale = staleSpeechMsgIdsRef.current;
    stale.delete(messageId);
    stale.add(messageId);
    while (stale.size > STALE_SPEECH_ID_LIMIT) {
      const oldest = stale.values().next().value;
      if (oldest === undefined) break;
      stale.delete(oldest);
    }
  }, []);

  /** Unbinds the reply being read aloud and makes sure it is never picked up again. */
  const dropBoundReply = useCallback(() => {
    const bound = activeStreamMsgIdRef.current;
    if (bound) markSpeechStale(bound);
    activeStreamMsgIdRef.current = null;
  }, [markSpeechStale]);

  /**
   * Forgets what was heard of an utterance that is over (or was never delivered), so an old
   * partial can never be submitted later as if it were part of a new utterance.
   */
  const clearPendingUtterance = useCallback(() => {
    lastCleanPartialRef.current = "";
    echoPrefixWordsRef.current = 0;
    bargeInUnlockedRef.current = false;
  }, []);

  /** Records the echo-free part of a partial transcript heard while the user is talking over TTS. */
  const noteCleanPartial = useCallback((heard: string, clean: string) => {
    const cleanTrim = clean.trim();
    if (!cleanTrim) return;
    lastCleanPartialRef.current = cleanTrim;
    const heardWords = heard.trim().split(/\s+/).filter(Boolean).length;
    const cleanWords = cleanTrim.split(/\s+/).filter(Boolean).length;
    echoPrefixWordsRef.current = Math.max(0, heardWords - cleanWords);
  }, []);

  /**
   * The user started talking right after TTS finished (inside the echo window). Tell the native
   * recognizer this utterance is real speech so it does not discard it as speaker echo.
   */
  const unlockUserUtterance = useCallback(() => {
    if (bargeInUnlockedRef.current) return;
    bargeInUnlockedRef.current = true;
    void stopSpeaking(true);
  }, [stopSpeaking]);

  const flashInterruptedBadge = useCallback((holdMs = 2400) => {
    setJustInterrupted(true);
    if (interruptedTimerRef.current) {
      clearTimeout(interruptedTimerRef.current);
    }
    interruptedTimerRef.current = setTimeout(() => {
      setJustInterrupted(false);
    }, holdMs);
  }, []);

  const performMidSpeechBargeIn = useCallback(() => {
    dropBoundReply();
    activeTurnSuppressedRef.current = true;
    bargeInUnlockedRef.current = true;
    void stopSpeaking(true);
    if (isStreamingRef.current) {
      onInterruptRef.current?.();
    }
    flashInterruptedBadge(2600);
  }, [dropBoundReply, flashInterruptedBadge, stopSpeaking]);

  const enqueueSpeechChunk = useCallback(
    async (rawChunk: string, interrupt: boolean) => {
      if (activeTurnSuppressedRef.current) return;
      const cleaned = cleanSpeechTextClient(rawChunk);
      if (!cleaned) return;
      const chunkEpoch = ttsEpochRef.current;

      bargeInUnlockedRef.current = false;
      browserTouchedTtsRef.current = true;
      spokenTurnHistoryRef.current = `${spokenTurnHistoryRef.current} ${cleaned}`
        .trim()
        .slice(-1100);

      // A stop that is still on its way (a new turn stopping the old reply's audio) must reach
      // the native side before this chunk does, or it would silence this chunk too.
      const pendingStop = pendingStopRef.current;
      if (pendingStop) {
        await pendingStop;
        if (activeTurnSuppressedRef.current || chunkEpoch !== ttsEpochRef.current) return;
      }

      try {
        const handledNatively = await invoke<boolean>("speak_text", {
          windowLabel,
          text: cleaned,
          language: languageRef.current,
          interrupt,
          rate: 1.04,
          epoch: chunkEpoch,
        });
        if (handledNatively) {
          if (!activeTurnSuppressedRef.current && chunkEpoch === ttsEpochRef.current) {
            setIsSpeaking(true);
            isSpeakingRef.current = true;
          }
          return;
        }
      } catch {
        // Fall through to WebView speechSynthesis
      }

      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        if (activeTurnSuppressedRef.current || chunkEpoch !== ttsEpochRef.current) return;
        if (interrupt) {
          window.speechSynthesis.cancel();
        }
        const utter = new SpeechSynthesisUtterance(cleaned);
        utter.lang = mapLanguageToBcp47(languageRef.current);
        utter.rate = 1.03;
        utter.volume = 0.85;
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

  /**
   * Starts a new speech turn. Only `messageId` (when given) may be read aloud in it; any reply
   * bound before is dropped for good. Never binds "whatever reply comes next": that used to
   * latch onto the previous answer and read it out instead of the new one.
   */
  const beginSpeechTurn = useCallback(
    (messageId: string | null) => {
      const previous = activeStreamMsgIdRef.current;
      if (previous && previous !== messageId) markSpeechStale(previous);
      // The previous reply may still be playing: all of it is queued once its stream ends.
      // Stop it now, or it talks over the new turn and the microphone takes it for the user.
      if (isSpeakingRef.current) {
        void stopSpeaking(false);
      }
      retireSpokenTurn();
      bumpTtsEpoch(ttsEpochRef);
      spokenCursorRef.current = 0;
      firstClauseInTurnRef.current = true;
      activeTurnSuppressedRef.current = false;
      bargeInUnlockedRef.current = false;
      activeStreamMsgIdRef.current = messageId;
      turnMsgIdRef.current = messageId;
    },
    [markSpeechStale, retireSpokenTurn, stopSpeaking]
  );

  /** Binds speech to the reply with this id: it is read aloud as it streams in. */
  const prepareTurnForSpeech = useCallback(
    (messageId: string) => {
      beginSpeechTurn(messageId || null);
    },
    [beginSpeechTurn]
  );

  /** Starts a new turn with no reply bound yet; nothing is read until prepareTurnForSpeech. */
  const resetSpeechTurn = useCallback(() => {
    beginSpeechTurn(null);
  }, [beginSpeechTurn]);

  /**
   * The user gave up on this reply (Stop, a cancelled request, a new turn that replaces it):
   * it is never read aloud again, and whatever of it is still playing stops.
   *
   * A reply from an earlier turn only gets marked: its audio already stopped when the newer
   * turn began, and the newer turn must keep speaking.
   */
  const abandonTurn = useCallback(
    (messageId?: string, opts?: { forBargeIn?: boolean }) => {
      if (messageId) markSpeechStale(messageId);
      const turnId = turnMsgIdRef.current;
      if (messageId && turnId !== null && turnId !== messageId) return;

      dropBoundReply();
      activeTurnSuppressedRef.current = true;
      // A plain stop unless the caller is handling a barge-in. If audio was still playing (this
      // window's or the other window's on the shared voice), a plain stop re-locks the recognizer
      // and flushes the speaker tail, so those last words are never taken as the user's.
      void stopSpeaking(opts?.forBargeIn === true);
    },
    [dropBoundReply, markSpeechStale, stopSpeaking]
  );

  const feedAssistantStream = useCallback(
    (fullText: string, streamDone: boolean, messageId?: string) => {
      // Only the reply this turn was explicitly bound to is ever read aloud.
      if (!messageId || activeStreamMsgIdRef.current !== messageId) {
        return;
      }
      if (staleSpeechMsgIdsRef.current.has(messageId)) {
        activeStreamMsgIdRef.current = null;
        return;
      }
      if ((!ttsEnabledRef.current && !isCallActiveRef.current) || activeTurnSuppressedRef.current) {
        if (streamDone) {
          // This reply finished while speech was off or silenced. Turning speech on later must
          // not read it out as if it were new.
          dropBoundReply();
        }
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
              dropBoundReply();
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
          // Fully handed to TTS: never read this reply again on a later turn.
          dropBoundReply();
        }
        break;
      }

      // The reply ended exactly on a sentence boundary, so the loop above consumed everything
      // without reaching the tail branch. Close the turn the same way.
      if (streamDone && spokenCursorRef.current >= fullText.length && activeStreamMsgIdRef.current) {
        dropBoundReply();
      }
    },
    [dropBoundReply, enqueueSpeechChunk]
  );

  const speakMessageOnce = useCallback(
    async (fullText: string) => {
      bumpTtsEpoch(ttsEpochRef);
      activeTurnSuppressedRef.current = false;
      bargeInUnlockedRef.current = false;
      retireSpokenTurn();
      await enqueueSpeechChunk(fullText, true);
    },
    [enqueueSpeechChunk, retireSpokenTurn]
  );

  const checkPermissions = useCallback(
    async (prompt = false): Promise<VoiceStatus | null> => {
      try {
        const st = await invoke<VoiceStatus>("check_voice_status", {
          prompt,
          language: languageRef.current,
        });
        statusRef.current = st;
        const usesWhisper = st.sttEngine === "whisper";
        if (usesWhisper) {
          setSpeechModelBytes(st.whisperModelBytes ?? 0);
          if (st.whisperEngineAvailable && st.whisperModelReady) {
            setSpeechSetup(null);
          }
        }
        if (st.nativeSttSupported) {
          if (!st.micPermission) {
            setMissingPermission("microphone");
            setPermissionDeniedHint(st.micStatus === "denied");
          } else if (!usesWhisper && !st.speechPermission) {
            // Whisper runs locally and never uses the system's Speech Recognition service,
            // so that permission is only needed for the system recognizer.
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
    (rawTranscript: string, recordedDuringTts = false) => {
      const transcript = rawTranscript.trim();
      if (!transcript) return;

      let finalUserText = transcript;
      const userInterrupted = bargeInUnlockedRef.current;
      const heardCleanPartial = lastCleanPartialRef.current;
      const echoPrefixWords = echoPrefixWordsRef.current;
      lastCleanPartialRef.current = "";
      echoPrefixWordsRef.current = 0;
      // Taken before this utterance starts a new turn, which retires the current spoken text.
      const spokenReference = echoReference();

      const overlappedTts =
        userInterrupted ||
        recordedDuringTts ||
        browserTouchedTtsRef.current ||
        isWithinTtsEchoWindow(1650);

      if (overlappedTts) {
        const analysis = analyzeTranscriptAgainstEcho(
          transcript,
          spokenReference,
          isSpeakingRef.current,
          true
        );
        if (analysis.isEcho || !analysis.cleanUserText) {
          // The user already interrupted with real words (seen in partials). Don't throw their
          // sentence away just because the final transcript still carries TTS echo.
          const tailAfterEcho = transcript
            .split(/\s+/)
            .slice(echoPrefixWords)
            .join(" ")
            .trim();
          const candidate = userInterrupted && heardCleanPartial
            ? tailAfterEcho || heardCleanPartial
            : "";
          const recovered =
            candidate && isConfidentUserSpeech(candidate, spokenReference, 2)
              ? candidate
              : "";
          if (!recovered) {
            bargeInUnlockedRef.current = false;
            browserTouchedTtsRef.current = false;
            return;
          }
          finalUserText = recovered;
        } else {
          finalUserText = analysis.cleanUserText;
        }
      }

      // Whisper hands over everything it recorded, including audio from while the assistant
      // was speaking. Unless the user was already known to be interrupting, such audio only
      // counts when it is clearly not the assistant's own words coming back: a stop/end
      // command, or words the assistant did not say (one is enough with echo cancellation on,
      // three without it).
      if (
        recordedDuringTts &&
        !userInterrupted &&
        !isEndVoiceCallCommand(finalUserText) &&
        !isPauseOnlyInterjection(finalUserText) &&
        !isConfidentUserSpeech(
          finalUserText,
          spokenReference,
          echoCancelledRef.current ? 1 : 3
        )
      ) {
        bargeInUnlockedRef.current = false;
        browserTouchedTtsRef.current = false;
        return;
      }

      if (isEndVoiceCallCommand(finalUserText)) {
        clearPendingUtterance();
        setIsCallActive(false);
        isCallActiveRef.current = false;
        setIsMuted(false);
        isMutedRef.current = false;
        setIsListening(false);
        isListeningRef.current = false;
        setLiveTranscript("");
        setMicLevel(0);
        if (isStreamingRef.current || isTurnPendingRef.current) {
          onInterruptRef.current?.();
        }
        browserRecRef.current?.abort();
        browserRecRef.current = null;
        void invoke("cancel_voice_listening").catch(() => {});
        void stopSpeaking(false);
        return;
      }

      bargeInUnlockedRef.current = false;
      browserTouchedTtsRef.current = false;

      // If the user only said "wait", "hold on", "pause", or "stop", keep the assistant paused
      // and wait quietly in Listening mode for their next prompt instead of sending "hold on" to the LLM.
      if (isPauseOnlyInterjection(finalUserText)) {
        // The paused reply never resumes, not even when speech is switched off and on again.
        dropBoundReply();
        activeTurnSuppressedRef.current = true;
        if (isSpeakingRef.current) {
          void stopSpeaking(false);
        }
        if (isStreamingRef.current || isTurnPendingRef.current) {
          onInterruptRef.current?.();
        }
        setLiveTranscript("");
        flashInterruptedBadge(3500);
        return;
      }

      if (isSpeakingRef.current || isStreamingRef.current) {
        performMidSpeechBargeIn();
      }

      // A new turn with nothing bound: the caller binds its own reply with prepareTurnForSpeech.
      beginSpeechTurn(null);
      void onFinalRef.current(joinSpokenFileNames(finalUserText));
    },
    [
      beginSpeechTurn,
      clearPendingUtterance,
      dropBoundReply,
      echoReference,
      flashInterruptedBadge,
      isWithinTtsEchoWindow,
      performMidSpeechBargeIn,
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
          // The reply being generated is cut off below, so it must not start being read out
          // once voice is on. Unbound before the await, which lets the page feed it in.
          if (isStreamingRef.current) {
            dropBoundReply();
          }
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
          if (st.sttEngine === "whisper") {
            // No fallback to the system recognizer: say what is missing instead.
            if (!st.whisperEngineAvailable) {
              setSpeechSetup("engine-missing");
              return false;
            }
            if (!st.whisperModelReady) {
              // First use: fetch the speech model now (checked against a pinned checksum by the
              // backend), then carry on starting voice. Progress and a Cancel button are shown.
              const startGen = voiceStartGenRef.current;
              setSpeechSetup(null);
              setSpeechModelProgress({
                downloaded: 0,
                total: st.whisperModelBytes ?? 0,
                status: "downloading",
              });
              try {
                await invoke("download_speech_model", { language: languageRef.current });
              } catch (err) {
                const message = String(err);
                if (!/cancel/i.test(message)) {
                  setSpeechSetup("model-missing");
                  setVoiceError(message);
                }
                return false;
              } finally {
                setSpeechModelProgress(null);
              }
              // Voice was switched off while the model downloaded.
              if (voiceStartGenRef.current !== startGen) return false;
            }
            setSpeechSetup(null);
          } else if (!st.speechPermission) {
            setMissingPermission("speech");
            return false;
          }

          setLiveTranscript("");
          setMicLevel(0);
          const echoCancelled = await invoke<boolean>("start_voice_listening", {
            windowLabel,
            language: languageRef.current,
            continuous: true,
            interruptTts: interruptCurrentOutput,
          });
          echoCancelledRef.current = echoCancelled === true;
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
          } else {
            clearPendingUtterance();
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
            isWithinTtsEchoWindow(1600)
          ) {
            const analysis = analyzeTranscriptAgainstEcho(
              clean,
              echoReference(),
              isSpeakingRef.current,
              false
            );
            if (analysis.isEcho) {
              return;
            }
            displayClean = analysis.cleanUserText;
            if (analysis.shouldBargeIn) {
              if (isSpeakingRef.current || isStreamingRef.current) {
                performMidSpeechBargeIn();
              } else {
                bargeInUnlockedRef.current = true;
              }
            }
            if (bargeInUnlockedRef.current) {
              noteCleanPartial(clean, displayClean);
            }
          } else if (isStreamingRef.current) {
            const toks = expandRawWordToTokens(clean);
            if (toks.length >= 2 || STRICT_STOP_INTERJECTIONS.has(toks[0] ?? "")) {
              performMidSpeechBargeIn();
              noteCleanPartial(clean, clean);
            }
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
      clearPendingUtterance,
      dispatchUserUtterance,
      dropBoundReply,
      echoReference,
      isWithinTtsEchoWindow,
      noteCleanPartial,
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

    // A reply that finished while voice was off stays silent: starting a call must not read
    // out the previous answer as if it were new. (A reply still streaming is handled by
    // ensureMicRunning, which cuts it off.)
    if (!isStreamingRef.current) {
      dropBoundReply();
    }

    setIsCallActive(true);
    isCallActiveRef.current = true;
    const ok = await ensureMicRunning(true);
    if (!ok) {
      setIsCallActive(false);
      isCallActiveRef.current = false;
    }
  }, [dropBoundReply, ensureMicRunning]);

  const endCall = useCallback(async () => {
    voiceStartGenRef.current += 1;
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
    clearPendingUtterance();
    echoCancelledRef.current = false;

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
  }, [clearPendingUtterance, stopSpeaking]);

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
      } else {
        clearPendingUtterance();
      }
      return;
    }
    await invoke("stop_voice_listening").catch(() => {});
  }, [clearPendingUtterance, dispatchUserUtterance]);

  const toggleMute = useCallback(async () => {
    if (!isCallActiveRef.current) return;
    const nextMuted = !isMutedRef.current;
    setIsMuted(nextMuted);
    isMutedRef.current = nextMuted;
    // Whatever was half-heard before muting (or before unmuting) is not part of what comes next.
    clearPendingUtterance();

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
  }, [clearPendingUtterance, ensureMicRunning]);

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
      } else if (!isStreamingRef.current) {
        // Turning Read aloud on reads the next reply, never the one already on screen.
        dropBoundReply();
      }
      return next;
    });
  }, [dropBoundReply, stopSpeaking, storageKeyTts]);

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

  /**
   * Downloads the Whisper speech model (once, about 190 MB). The backend checks the file
   * against a pinned checksum before it is used. Resolves to `true` when voice is ready.
   */
  const downloadSpeechModel = useCallback(async (): Promise<boolean> => {
    setVoiceError(null);
    setSpeechModelProgress({
      downloaded: 0,
      total: statusRef.current?.whisperModelBytes ?? 0,
      status: "downloading",
    });
    try {
      await invoke("download_speech_model", { language: languageRef.current });
      setSpeechModelProgress(null);
      setSpeechSetup(null);
      await checkPermissions(false);
      return true;
    } catch (err) {
      setSpeechModelProgress(null);
      const message = String(err);
      if (!/cancel/i.test(message)) {
        setVoiceError(message);
      }
      return false;
    }
  }, [checkPermissions]);

  const cancelSpeechModelDownload = useCallback(async () => {
    await invoke("cancel_speech_model_download").catch(() => {});
  }, []);

  const dismissSpeechSetup = useCallback(() => {
    setSpeechSetup(null);
  }, []);

  useEffect(() => {
    let disposed = false;
    const unsubs: Array<() => void> = [];

    void checkPermissions(false);

    async function setupListeners() {
      const unTranscript = await listen<VoiceTranscriptPayload>("voice-transcript", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        const { isFinal } = e.payload;
        let text = e.payload.text;
        // Whisper only: this audio was recorded while the assistant was speaking and the user
        // had not yet been recognised as interrupting, so it may be the assistant's own voice.
        let recordedDuringTts = false;

        if (e.payload.engine === "whisper") {
          // Drop what Whisper invents on silence or noise ("[BLANK_AUDIO]", "Thanks for watching").
          text = normalizeWhisperTranscript(text, e.payload.voicedMs ?? 0);
          recordedDuringTts = e.payload.duringTts === true && e.payload.userUnlocked !== true;
          if (!text) {
            if (isFinal) {
              // The utterance ended with nothing usable in it. Forget its partials, or the next
              // utterance could fall back to them and send the user's old words again.
              setLiveTranscript("");
              clearPendingUtterance();
            }
            return;
          }
        }

        if (!isFinal) {
          if (isWithinTtsEchoWindow(1600) || bargeInUnlockedRef.current || recordedDuringTts) {
            const spokenReference = echoReference();
            const analysis = analyzeTranscriptAgainstEcho(
              text,
              spokenReference,
              isSpeakingRef.current,
              false
            );
            if (analysis.isEcho) {
              return;
            }
            if (analysis.shouldBargeIn) {
              if (isSpeakingRef.current || isStreamingRef.current) {
                performMidSpeechBargeIn();
              } else if (
                isConfidentUserSpeech(
                  analysis.cleanUserText,
                  spokenReference,
                  echoCancelledRef.current ? 1 : 3
                )
              ) {
                // TTS just ended and the user is clearly already talking: keep this utterance.
                // With echo cancellation on, one word the assistant did not say is enough. Without
                // it we need three, and weaker evidence is discarded natively as speaker bleed.
                unlockUserUtterance();
              }
            }
            if (bargeInUnlockedRef.current) {
              noteCleanPartial(text, analysis.cleanUserText);
            }
            setLiveTranscript(analysis.cleanUserText);
            return;
          }

          // Stream is generating before TTS starts: interrupt on 2+ words or an explicit stop word
          if (isStreamingRef.current) {
            const { flatTokens } = tokenizeWithWordMap(text);
            if (flatTokens.length >= 2 || STRICT_STOP_INTERJECTIONS.has(flatTokens[0] ?? "")) {
              performMidSpeechBargeIn();
              noteCleanPartial(text, text);
            }
          }

          setLiveTranscript(text);
          return;
        }

        setLiveTranscript("");
        const trimmed = text.trim();
        if (trimmed.length > 0) {
          dispatchUserUtterance(trimmed, recordedDuringTts);
        } else {
          clearPendingUtterance();
        }
      });
      if (disposed) return unTranscript();
      unsubs.push(unTranscript);

      const unModel = await listen<SpeechModelProgress>("speech-model-progress", (e) => {
        if (disposed) return;
        // Only a window that is showing the download follows it.
        setSpeechModelProgress((prev) => (prev ? e.payload : prev));
      });
      if (disposed) return unModel();
      unsubs.push(unModel);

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
    clearPendingUtterance,
    dispatchUserUtterance,
    echoReference,
    isWithinTtsEchoWindow,
    noteCleanPartial,
    performMidSpeechBargeIn,
    unlockUserUtterance,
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
    speechSetup,
    speechModelProgress,
    speechModelBytes,
    downloadSpeechModel,
    cancelSpeechModelDownload,
    dismissSpeechSetup,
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
    abandonTurn,
    feedAssistantStream,
    speakMessageOnce,
  };
}
