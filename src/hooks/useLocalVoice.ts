import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  VoiceErrorPayload,
  VoiceLevelPayload,
  VoiceStatus,
  VoiceTranscriptPayload,
  VoiceTtsStatePayload,
} from "../types";

interface UseLocalVoiceOptions {
  windowLabel: "main" | "quick-bar";
  languageName: string;
  isStreaming: boolean;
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

function isQuietVoiceCommand(raw: string): boolean {
  const command = raw
    .trim()
    .toLowerCase()
    .replace(/[.!?…]+$/g, "")
    .replace(/[,\s]+/g, " ");
  return /^(?:(?:please|hey local desk|local desk) )?(?:quiet|be quiet|stop speaking|stop talking|turn (?:the )?voice(?: mode)? off|turn off voice(?: mode)?|disable voice(?: mode)?|no more voice)$/.test(
    command,
  );
}

function isAssistantSpeechEcho(transcript: string, assistantText: string): boolean {
  const normalize = (text: string) => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  const heard = normalize(transcript);
  const spoken = normalize(assistantText);
  return heard.length >= 14 && heard.split(" ").length >= 3 && spoken.includes(heard);
}

export function useLocalVoice({
  windowLabel,
  languageName,
  isStreaming,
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
  const [handsFree, setHandsFree] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [liveTranscript, setLiveTranscript] = useState("");
  const [missingPermission, setMissingPermission] = useState<"microphone" | "speech" | null>(null);
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const statusRef = useRef<VoiceStatus | null>(null);
  const ttsEnabledRef = useRef(ttsEnabled);
  const handsFreeRef = useRef(handsFree);
  const isListeningRef = useRef(isListening);
  const isSpeakingRef = useRef(isSpeaking);
  const isStreamingRef = useRef(isStreaming);
  const languageRef = useRef(languageName);
  const onFinalRef = useRef(onFinalTranscript);
  const onInterruptRef = useRef(onInterruptStream);

  const browserRecRef = useRef<BrowserSpeechRecognition | null>(null);
  const browserLatestTextRef = useRef("");
  const listenerStartInFlightRef = useRef(false);
  const handsFreeRetryBlockedRef = useRef(false);
  const assistantSpeechTextRef = useRef("");
  const spokenCursorRef = useRef(0);
  const firstSentenceInTurnRef = useRef(true);

  ttsEnabledRef.current = ttsEnabled;
  handsFreeRef.current = handsFree;
  isListeningRef.current = isListening;
  isSpeakingRef.current = isSpeaking;
  isStreamingRef.current = isStreaming;
  languageRef.current = languageName;
  onFinalRef.current = onFinalTranscript;
  onInterruptRef.current = onInterruptStream;

  const stopSpeaking = useCallback(async () => {
    setIsSpeaking(false);
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    await invoke("stop_speaking").catch(() => {});
  }, []);

  const enqueueSpeechChunk = useCallback(
    async (rawChunk: string, interrupt: boolean) => {
      const cleaned = cleanSpeechTextClient(rawChunk);
      if (!cleaned) return;

      try {
        const handledNatively = await invoke<boolean>("speak_text", {
          windowLabel,
          text: cleaned,
          language: languageRef.current,
          interrupt,
          rate: 1.0,
        });
        if (handledNatively) {
          setIsSpeaking(true);
          return;
        }
      } catch {
        // Fall through to WebView speechSynthesis below
      }

      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        if (interrupt) {
          window.speechSynthesis.cancel();
        }
        const utter = new SpeechSynthesisUtterance(cleaned);
        utter.lang = mapLanguageToBcp47(languageRef.current);
        utter.rate = 1.0;
        utter.onstart = () => setIsSpeaking(true);
        utter.onend = () => {
          if (!window.speechSynthesis.speaking && !window.speechSynthesis.pending) {
            setIsSpeaking(false);
          }
        };
        utter.onerror = () => setIsSpeaking(false);
        setIsSpeaking(true);
        window.speechSynthesis.speak(utter);
      }
    },
    [windowLabel]
  );

  /// Reset per-turn sentence cursor right before a new assistant stream starts.
  const resetSpeechTurn = useCallback(() => {
    spokenCursorRef.current = 0;
    firstSentenceInTurnRef.current = true;
  }, []);

  /// Feed the assistant's growing `content` string during streaming; speaks completed sentences immediately.
  const feedAssistantStream = useCallback(
    (fullText: string, streamDone: boolean) => {
      assistantSpeechTextRef.current = cleanSpeechTextClient(fullText);
      if (!ttsEnabledRef.current) return;

      // Avoid speaking mid-code-fence; wait until fence closes or stream finishes
      let cursor = spokenCursorRef.current;
      if (cursor > fullText.length) {
        cursor = 0;
        spokenCursorRef.current = 0;
      }

      while (cursor < fullText.length) {
        const slice = fullText.slice(cursor);

        // If an unclosed code fence starts in `slice`, speak anything before it, then wait
        const fenceIdx = slice.indexOf("```");
        if (fenceIdx === 0) {
          const closeFence = slice.indexOf("```", 3);
          if (closeFence === -1) {
            if (streamDone) {
              spokenCursorRef.current = fullText.length;
            }
            return;
          }
          const shouldInterrupt = firstSentenceInTurnRef.current;
          firstSentenceInTurnRef.current = false;
          void enqueueSpeechChunk("See the code snippet in chat.", shouldInterrupt);
          cursor += closeFence + 6;
          spokenCursorRef.current = cursor;
          continue;
        }

        const searchable = fenceIdx > 0 ? slice.slice(0, fenceIdx) : slice;
        let splitAt = -1;

        for (let i = 18; i < searchable.length; i++) {
          const ch = searchable[i];
          const next = searchable[i + 1];
          if (
            ch === "\n" ||
            ((ch === "." || ch === "?" || ch === "!" || ch === ":") &&
              (next === " " || next === "\n"))
          ) {
            splitAt = i + 1;
            break;
          }
        }

        if (splitAt !== -1) {
          const sentence = searchable.slice(0, splitAt);
          const shouldInterrupt = firstSentenceInTurnRef.current;
          firstSentenceInTurnRef.current = false;
          void enqueueSpeechChunk(sentence, shouldInterrupt);
          cursor += splitAt;
          spokenCursorRef.current = cursor;
          continue;
        }

        if (fenceIdx > 0) {
          const beforeFence = slice.slice(0, fenceIdx);
          if (beforeFence.trim().length > 0) {
            const shouldInterrupt = firstSentenceInTurnRef.current;
            firstSentenceInTurnRef.current = false;
            void enqueueSpeechChunk(beforeFence, shouldInterrupt);
          }
          cursor += fenceIdx;
          spokenCursorRef.current = cursor;
          continue;
        }

        if (streamDone) {
          const tail = fullText.slice(cursor);
          if (tail.trim().length > 0) {
            const shouldInterrupt = firstSentenceInTurnRef.current;
            firstSentenceInTurnRef.current = false;
            void enqueueSpeechChunk(tail, shouldInterrupt);
          }
          spokenCursorRef.current = fullText.length;
        }
        break;
      }
    },
    [enqueueSpeechChunk]
  );

  const speakMessageOnce = useCallback(
    async (fullText: string) => {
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
          } else if (!st.speechPermission) {
            setMissingPermission("speech");
          } else {
            setMissingPermission(null);
          }
        } else {
          setMissingPermission(null);
        }
        return st;
      } catch (err) {
        setVoiceError(String(err));
        return null;
      }
    },
    []
  );

  function handleFinalTranscript(rawTranscript: string) {
    const transcript = rawTranscript.trim();
    if (!transcript) return;

    if (isQuietVoiceCommand(transcript)) {
      setHandsFree(false);
      handsFreeRef.current = false;
      handsFreeRetryBlockedRef.current = false;
      setTtsEnabled(false);
      ttsEnabledRef.current = false;
      try {
        localStorage.setItem(storageKeyTts, "0");
      } catch {
        // Voice mode is still disabled for this session when storage is unavailable.
      }
      if (isStreamingRef.current) {
        onInterruptRef.current?.();
      }
      setIsListening(false);
      setLiveTranscript("");
      setMicLevel(0);
      browserLatestTextRef.current = "";
      browserRecRef.current?.abort();
      browserRecRef.current = null;
      void invoke("cancel_voice_listening").catch(() => {});
      void stopSpeaking();
      return;
    }

    if (
      handsFreeRef.current &&
      isAssistantSpeechEcho(transcript, assistantSpeechTextRef.current)
    ) {
      return;
    }

    if (handsFreeRef.current && (isStreamingRef.current || isSpeakingRef.current)) {
      if (isStreamingRef.current) {
        onInterruptRef.current?.();
      }
      void stopSpeaking();
    }
    void onFinalRef.current(transcript);
  }

  const startListening = useCallback(
    async (autoEnableTts = true, interruptActive = true, handsFreeOnly = false) => {
      if (isListeningRef.current || listenerStartInFlightRef.current) return;
      listenerStartInFlightRef.current = true;

      try {
        setVoiceError(null);

        if (interruptActive) {
          await stopSpeaking();
          if (isStreamingRef.current && onInterruptRef.current) {
            onInterruptRef.current();
          }
        }

        if (autoEnableTts && !ttsEnabledRef.current) {
          setTtsEnabled(true);
          ttsEnabledRef.current = true;
          try {
            localStorage.setItem(storageKeyTts, "1");
          } catch {
            // Ignore localStorage error
          }
        }

        const st = await checkPermissions(!handsFreeOnly || autoEnableTts);
        if (!st || (handsFreeOnly && !handsFreeRef.current)) {
          if (handsFreeOnly && handsFreeRef.current) {
            handsFreeRetryBlockedRef.current = true;
          }
          return;
        }

        if (st.nativeSttSupported) {
          if (!st.micPermission) {
            setMissingPermission("microphone");
            if (handsFreeOnly) handsFreeRetryBlockedRef.current = true;
            return;
          }
          if (!st.speechPermission) {
            setMissingPermission("speech");
            if (handsFreeOnly) handsFreeRetryBlockedRef.current = true;
            return;
          }

          setLiveTranscript("");
          setMicLevel(0);
          try {
            await invoke("start_voice_listening", {
              windowLabel,
              language: languageRef.current,
              autoStopOnSilence: true,
            });
            if (handsFreeOnly && !handsFreeRef.current) {
              await invoke("cancel_voice_listening");
              return;
            }
            setIsListening(true);
          } catch (err) {
            setIsListening(false);
            setVoiceError(String(err));
            if (handsFreeOnly) handsFreeRetryBlockedRef.current = true;
          }
          return;
        }

        // Browser Web Speech API fallback (Windows WebView2 / Linux)
        const SpeechRecCtor =
          (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
        if (!SpeechRecCtor) {
          setVoiceError("Speech recognition is not supported in this system WebView.");
          if (handsFreeOnly) handsFreeRetryBlockedRef.current = true;
          return;
        }

        try {
          browserRecRef.current?.abort();
          const rec: BrowserSpeechRecognition = new SpeechRecCtor();
          rec.lang = mapLanguageToBcp47(languageRef.current);
          rec.continuous = false;
          rec.interimResults = true;
          browserLatestTextRef.current = "";
          setLiveTranscript("");

          rec.onresult = (ev: any) => {
            let combined = "";
            for (let i = 0; i < ev.results.length; i++) {
              combined += ev.results[i][0].transcript;
            }
            const clean = combined.trim();
            browserLatestTextRef.current = clean;
            setLiveTranscript(clean);
          };
          rec.onerror = (ev: any) => {
            if (ev?.error && ev.error !== "no-speech" && ev.error !== "aborted") {
              setVoiceError(`Voice error: ${ev.error}`);
              if (handsFreeOnly) handsFreeRetryBlockedRef.current = true;
            }
            setIsListening(false);
          };
          rec.onend = () => {
            setIsListening(false);
            setMicLevel(0);
            const finalTxt = browserLatestTextRef.current.trim();
            browserLatestTextRef.current = "";
            setLiveTranscript("");
            if (finalTxt) {
              handleFinalTranscript(finalTxt);
            }
          };

          if (handsFreeOnly && !handsFreeRef.current) return;
          browserRecRef.current = rec;
          rec.start();
          setIsListening(true);
        } catch (err) {
          setIsListening(false);
          setVoiceError(String(err));
          if (handsFreeOnly) handsFreeRetryBlockedRef.current = true;
        }
      } finally {
        listenerStartInFlightRef.current = false;
      }
    },
    [checkPermissions, stopSpeaking, storageKeyTts, windowLabel]
  );

  const stopListening = useCallback(async () => {
    if (!isListeningRef.current) return;
    if (browserRecRef.current) {
      browserRecRef.current.stop();
      return;
    }
    await invoke("stop_voice_listening").catch(() => {});
  }, []);

  const cancelListening = useCallback(async () => {
    setHandsFree(false);
    handsFreeRef.current = false;
    setIsListening(false);
    setLiveTranscript("");
    setMicLevel(0);
    browserLatestTextRef.current = "";
    if (browserRecRef.current) {
      browserRecRef.current.abort();
      browserRecRef.current = null;
    }
    await invoke("cancel_voice_listening").catch(() => {});
  }, []);

  const toggleListening = useCallback(async () => {
    if (isListeningRef.current) {
      await stopListening();
    } else {
      await startListening(true);
    }
  }, [startListening, stopListening]);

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
    const next = !handsFreeRef.current;
    setHandsFree(next);
    handsFreeRef.current = next;
    if (next) {
      handsFreeRetryBlockedRef.current = false;
      if (!ttsEnabledRef.current) {
        setTtsEnabled(true);
        ttsEnabledRef.current = true;
        try {
          localStorage.setItem(storageKeyTts, "1");
        } catch {
          // Ignore storage errors
        }
      }
      await startListening(true, false, true);
    } else {
      if (isListeningRef.current) {
        await cancelListening();
      }
    }
  }, [cancelListening, startListening, storageKeyTts]);

  const openPermissionSettings = useCallback(async () => {
    const kind = missingPermission === "speech" ? "speech" : "microphone";
    await invoke("open_voice_permission_settings", { permission: kind }).catch(() => {});
  }, [missingPermission]);

  // Subscribe to Rust voice events scoped to `windowLabel`
  useEffect(() => {
    let disposed = false;
    const unsubs: Array<() => void> = [];

    void checkPermissions(false);

    async function setupListeners() {
      const unTranscript = await listen<VoiceTranscriptPayload>("voice-transcript", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        const { text, isFinal } = e.payload;
        if (!isFinal) {
          setLiveTranscript(text);
          return;
        }

        setIsListening(false);
        setMicLevel(0);
        setLiveTranscript("");
        const trimmed = text.trim();
        if (trimmed.length > 0) {
          handleFinalTranscript(trimmed);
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
      });
      if (disposed) return unTts();
      unsubs.push(unTts);

      const unErr = await listen<VoiceErrorPayload>("voice-error", (e) => {
        if (disposed || e.payload.windowLabel !== windowLabel) return;
        setIsListening(false);
        setMicLevel(0);
        setVoiceError(e.payload.message);
        if (handsFreeRef.current) handsFreeRetryBlockedRef.current = true;
      });
      if (disposed) return unErr();
      unsubs.push(unErr);
    }

    void setupListeners();

    return () => {
      disposed = true;
      unsubs.forEach((fn) => fn());
    };
  }, [checkPermissions, windowLabel]);

  // Keep the hands-free mic available during replies so a new transcript can interrupt them.
  useEffect(() => {
    if (handsFree && !isListening && !handsFreeRetryBlockedRef.current) {
      const timer = setTimeout(() => {
        if (handsFreeRef.current && !isListeningRef.current) {
          void startListening(false, false, true);
        }
      }, 450);
      return () => clearTimeout(timer);
    }
  }, [handsFree, isListening, startListening]);

  return {
    ttsEnabled,
    handsFree,
    isListening,
    isSpeaking,
    micLevel,
    liveTranscript,
    missingPermission,
    voiceError,
    setVoiceError,
    checkPermissions,
    openPermissionSettings,
    startListening,
    stopListening,
    cancelListening,
    toggleListening,
    toggleTts,
    toggleHandsFree,
    stopSpeaking,
    resetSpeechTurn,
    feedAssistantStream,
    speakMessageOnce,
  };
}
