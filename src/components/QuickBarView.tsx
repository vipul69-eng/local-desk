import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  currentMonitor,
  getCurrentWindow,
  LogicalSize,
  PhysicalPosition,
  type Monitor,
} from "@tauri-apps/api/window";
import {
  useLocalVoice,
  type VoiceInterruptInfo,
} from "../hooks/useLocalVoice";
import { LANGUAGE_OPTIONS } from "../hooks/useLocalAi";
import { buildHistoryForApi, isVoiceContinuation } from "../lib/chatHistory";
import { stripErrorCode } from "../lib/errorCodes";
import type {
  ChatStreamPayload,
  QuickBarShownPayload,
  ScreenCapturePayload,
  ScreenPermissions,
  ScreenTurnContext,
  StoredChatThread,
  ToolActivityPayload,
  UiChatMessage,
  AssistantConfig,
  ChatFilesLocatedPayload,
  TerminalConfirmationPayload,
  TerminalConfirmationResolvedPayload,
  TerminalExecutionResult,
} from "../types";
import { LocatedFilesBar, TerminalConfirmationCard } from "./ActionCards";
import {formatSafeToolBadgeLabel} from '../lib/toolHygiene';
import { TypingDots } from "./ActivitySteps";
import { QuickBarIcon } from "./QuickBarIcon";
import { MarkdownMessage } from "./MarkdownMessage";
import { SpeechSetupBanner } from "./SpeechSetupBanner";
import { VoiceLiveBar } from "./VoiceLiveBar";

const QUICK_WIDTH = 640;
const VOICE_PANEL_WIDTH = 360;
const VOICE_PANEL_HEIGHT = 260;
const VOICE_OPTIONS_WIDTH = 640;
const VOICE_WAVE_BARS = [0.28, 0.48, 0.72, 0.95, 0.68, 0.42, 0.82, 0.54, 0.32];
const SEE_SCREEN_STORAGE_KEY = "local_desk_quickbar_see_screen";

function readInitialSeeScreen(): boolean {
  try {
    return localStorage.getItem(SEE_SCREEN_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

/** The language name for a saved language code; English when the code is unknown. */
function languageNameFor(code: string | undefined): string {
  const upper = (code ?? "").toUpperCase();
  return (LANGUAGE_OPTIONS.find((opt) => opt.code === upper) ?? LANGUAGE_OPTIONS[0]).name;
}

function stripBase64DataUrls(text: string): string {
  return text.replace(/data:image\/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+/g, "").trim();
}

function formatScreenDisplayLabel(cap: ScreenCapturePayload, maxTitleChars = 40): string {
  const app = cap.frontmostApp?.trim() || "Desktop";
  const title = cap.windowTitle?.trim();
  if (!title || title.toLowerCase() === app.toLowerCase()) {
    return app;
  }
  const clipped =
    title.length > maxTitleChars ? `${title.slice(0, maxTitleChars).trimEnd()}…` : title;
  return `${app} — ${clipped}`;
}

/** The app part of a label made by formatScreenDisplayLabel ("Mail — Re: invoice" -> "Mail"). */
function appNameOnly(label: string): string {
  return label.split(" — ")[0].trim() || label;
}

async function resizeImageToDataUrl(file: File, maxDim = 1280): Promise<string | null> {
  try {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
    const w = Math.max(1, Math.round(bitmap.width * scale));
    const h = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      bitmap.close();
      return null;
    }
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(bitmap, 0, 0, w, h);
    bitmap.close();
    return canvas.toDataURL("image/jpeg", 0.85);
  } catch {
    return null;
  }
}

function isDismissOrStop(text: string): boolean {
  const s = text
    .toLowerCase()
    .replace(/[.!?…,]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return /^(?:(?:please|ok|okay|hey|no) )?(?:stop|wait|hold on|hang on|pause|cancel|forget it|never ?mind)(?: (?:it|that|this|please))?$/.test(
    s
  );
}

/**
 * Leaves out assistant placeholders that never got any text or steps. `keepId` is the reply
 * still being written, which must stay even while it is empty.
 */
function dropEmptyReplies(list: UiChatMessage[], keepId: string | null): UiChatMessage[] {
  return list.filter(
    (m) =>
      m.id === keepId ||
      m.content.trim().length > 0 ||
      (m.images?.length ?? 0) > 0 ||
      (m.role === "assistant" &&
        ((m.toolSteps?.length ?? 0) > 0 ||
          Boolean(m.terminalConfirmation) ||
          (m.locatedFiles?.length ?? 0) > 0))
  );
}

function lastAssistantOf(list: UiChatMessage[]): UiChatMessage | undefined {
  for (let i = list.length - 1; i >= 0; i -= 1) {
    if (list[i].role === "assistant") return list[i];
  }
  return undefined;
}

/**
 * A request that ended in an error. A reply that already said something stays, marked as cut
 * off, so the next request tells the model it was never finished and it is not read aloud as
 * if it were whole (same as the main window). An empty reply is taken out unless it did
 * something, and the question is marked as never answered.
 */
function markRequestFailed(list: UiChatMessage[], assistantId: string): UiChatMessage[] {
  const idx = list.findIndex((m) => m.id === assistantId && m.role === "assistant");
  if (idx < 0) return list;
  if (list[idx].content.trim().length > 0) {
    const cut = list.slice();
    cut[idx] = { ...list[idx], interrupted: true };
    return cut;
  }
  const next = list.slice();
  if (
    (next[idx].toolSteps?.length ?? 0) === 0 &&
    !next[idx].terminalConfirmation &&
    (next[idx].locatedFiles?.length ?? 0) === 0
  ) {
    next.splice(idx, 1);
  }
  // The question sits right before its reply: nothing else is added while a request is active.
  const userIdx = idx - 1;
  if (userIdx >= 0 && next[userIdx].role === "user") {
    next[userIdx] = { ...next[userIdx], failed: true };
  }
  return next;
}

/** A request that is still being prepared (the screen is being captured), not yet sent. */
interface PreparingTurn {
  turn: number;
  text: string;
  fromVoice: boolean;
  createdAt: number;
}

type InterruptSpeech =
  /** Stop the cut-off reply's audio and never read the rest of it. */
  | "abandon"
  /** The same, for a spoken interruption: the microphone keeps the user's words. */
  | "barge-in"
  /** The voice hook already silenced it (it is the one asking to interrupt). */
  | "silenced";

export function QuickBarView() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<UiChatMessage[]>([]);
  const [pendingImages, setPendingImages] = useState<{ id: string; dataUrl: string }[]>([]);
  const [allowOnline, setAllowOnline] = useState(false);
  const [seeScreen, setSeeScreen] = useState<boolean>(readInitialSeeScreen);
  const [screenCapture, setScreenCapture] = useState<ScreenCapturePayload | null>(null);
  const [screenDismissed, setScreenDismissed] = useState(false);
  const [isCapturingScreen, setIsCapturingScreen] = useState(false);
  const [permissionMissing, setPermissionMissing] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  /** A request is being prepared (local screen command, screen capture) and not sent yet. */
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [showFullChat, setShowFullChat] = useState(false);
  const [copied, setCopied] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [persistedUserName, setPersistedUserName] = useState<string | null>(null);
  /** The reply language chosen in the main window (e.g. "Hindi"). */
  const [languageName, setLanguageName] = useState(LANGUAGE_OPTIONS[0].name);

  const threadIdRef = useRef<string>(crypto.randomUUID());
  const createdAtRef = useRef<number>(Date.now());
  const activeReqRef = useRef<string | null>(null);
  const messagesRef = useRef<UiChatMessage[]>([]);
  const pendingImagesRef = useRef(pendingImages);
  const pinnedRef = useRef(false);
  const streamingRef = useRef(false);
  const seeScreenRef = useRef(seeScreen);
  const screenCaptureRef = useRef<ScreenCapturePayload | null>(screenCapture);
  const screenDismissedRef = useRef(screenDismissed);
  const isCapturingScreenRef = useRef(isCapturingScreen);
  const lastCaptureAtRef = useRef<number>(0);
  const permissionMissingRef = useRef(permissionMissing);
  const allowOnlineRef = useRef(allowOnline);
  const persistedUserNameRef = useRef<string | null>(null);
  const languageNameRef = useRef(languageName);
  const settingsLoadedRef = useRef<Promise<void> | null>(null);
  const ttsEnabledLatestRef = useRef(false);
  const prepareSpeechRef = useRef<(msgId: string) => void>(() => {});
  /** voice.abandonTurn, reachable from callbacks that are created before the voice hook. */
  const abandonTurnRef = useRef<(messageId?: string, opts?: { forBargeIn?: boolean }) => void>(
    () => {}
  );
  const voiceEndCallRef = useRef<() => Promise<void>>(async () => {});
  const openingSettingsRef = useRef(false);
  /** The turn showing "looking at your screen", so an older one cannot take it down. */
  const capturingTurnRef = useRef<number | null>(null);
  /**
   * Bumped by every new turn and by every stop. Anything a turn was waiting for (a screen
   * capture) is dropped when it comes back to a different number.
   */
  const turnSeqRef = useRef(0);
  const submittingRef = useRef(false);
  const preparingRef = useRef<PreparingTurn | null>(null);
  /** The pending "hide the bar if the user has not come back" timer. */
  const blurHideTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const voicePanelOriginalPositionRef = useRef<PhysicalPosition | null>(null);
  const voicePanelMonitorRef = useRef<Monitor | null>(null);
  const voicePanelPositionGenerationRef = useRef(0);
  /** Spoken fragments from before See screen was switched are never joined with later words. */
  const seeScreenChangedAtRef = useRef(0);

  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  pendingImagesRef.current = pendingImages;
  pinnedRef.current = pinned;
  streamingRef.current = isStreaming;
  seeScreenRef.current = seeScreen;
  screenCaptureRef.current = screenCapture;
  screenDismissedRef.current = screenDismissed;
  isCapturingScreenRef.current = isCapturingScreen;
  permissionMissingRef.current = permissionMissing;
  allowOnlineRef.current = allowOnline;
  persistedUserNameRef.current = persistedUserName;
  languageNameRef.current = languageName;

  const applyFreshCapture = useCallback((captured: ScreenCapturePayload) => {
    screenCaptureRef.current = captured;
    lastCaptureAtRef.current = captured.capturedAtMs || Date.now();
    screenDismissedRef.current = false;
    setScreenDismissed(false);
    setScreenCapture(captured);
  }, []);

  /**
   * Every change to the conversation goes through here, so `messagesRef` is always the list
   * that was last set. (A ref written inside a setState updater can lag behind and later
   * overwrite newer messages.)
   */
  const updateMessages = useCallback((fn: (prev: UiChatMessage[]) => UiChatMessage[]) => {
    const next = fn(messagesRef.current);
    messagesRef.current = next;
    setMessages(next);
  }, []);

  const setSubmitting = useCallback((value: boolean) => {
    submittingRef.current = value;
    setIsSubmitting(value);
  }, []);

  /** Shows "looking at your screen" for this turn. */
  const startCaptureIndicator = useCallback((turn: number) => {
    capturingTurnRef.current = turn;
    setIsCapturingScreen(true);
    isCapturingScreenRef.current = true;
  }, []);

  /** Takes the indicator down, unless a newer turn has put up its own since. */
  const stopCaptureIndicator = useCallback((turn: number) => {
    if (capturingTurnRef.current !== turn) return;
    capturingTurnRef.current = null;
    setIsCapturingScreen(false);
    isCapturingScreenRef.current = false;
  }, []);

  /**
   * Ends the turn in progress: the reply being written, or the request still being prepared.
   * Only this window's own request is stopped; a reply in the main window carries on.
   */
  const interruptActiveStream = useCallback(
    (opts: { speech?: InterruptSpeech } = {}) => {
      // Anything the turn was still waiting for (a screen capture) is dropped when it comes back.
      turnSeqRef.current += 1;
      const preparing = preparingRef.current;
      preparingRef.current = null;
      const wasSubmitting = submittingRef.current;
      if (wasSubmitting) setSubmitting(false);
      // A request still being prepared has not been added to the conversation yet, and the
      // input was already cleared. Its words stay as what the user said (the backend stubs the
      // missing reply), the same as a superseded spoken request. (Words that sounded like the
      // app's own voice never get this far.) No duplicate is possible: preparingRef is cleared
      // in the same step that adds the question when the request is sent.
      if (wasSubmitting && preparing && preparing.text) {
        updateMessages((prev) => [
          ...dropEmptyReplies(prev, activeReqRef.current),
          {
            id: crypto.randomUUID(),
            role: "user",
            content: preparing.text,
            fromVoice: preparing.fromVoice,
            createdAt: preparing.createdAt,
          },
        ]);
      }
      const cancelledId = activeReqRef.current;
      activeReqRef.current = null;
      streamingRef.current = false;
      setIsStreaming(false);
      if (!cancelledId) return;

      void invoke("stop_chat_stream", { requestId: cancelledId }).catch(() => {});
      const speech = opts.speech ?? "abandon";
      if (speech !== "silenced") {
        // The rest of a reply the user cut off must never be read aloud.
        abandonTurnRef.current(cancelledId, { forBargeIn: speech === "barge-in" });
      }

      // What was already written stays, marked as cut off, so the next request tells the model
      // it was interrupted. An empty reply goes; the question stays and is sent as unanswered.
      updateMessages((prev) =>
        prev.flatMap((m) => {
          if (m.id !== cancelledId || m.role !== "assistant") return [m];
          if (
            m.content.trim().length === 0 &&
            (m.toolSteps?.length ?? 0) === 0 &&
            !m.terminalConfirmation &&
            (m.locatedFiles?.length ?? 0) === 0
          ) {
            return [];
          }
          return [{ ...m, interrupted: true }];
        })
      );
    },
    [setSubmitting, updateMessages]
  );

  const submitPrompt = useCallback(
    async (rawPrompt: string, fromVoice: boolean) => {
      let text = rawPrompt.trim();
      const arrivedAt = Date.now();

      if (!fromVoice) {
        // One typed turn at a time: Enter and the send button do nothing while a request is
        // being prepared or answered.
        if (streamingRef.current || submittingRef.current) return;
      }

      const wantsScreen = () =>
        seeScreenRef.current &&
        !permissionMissingRef.current &&
        (fromVoice || !screenDismissedRef.current);
      if (!text && pendingImagesRef.current.length === 0 && !wantsScreen()) return;

      if (fromVoice) {
        if (streamingRef.current) {
          // Talking over a reply that is being written cuts it off.
          interruptActiveStream({ speech: "barge-in" });
        } else if (submittingRef.current) {
          // An earlier request is still being prepared (its screen is being read). The newer
          // words win, and the earlier ones stay in the conversation as what the user said.
          const superseded = preparingRef.current;
          preparingRef.current = null;
          turnSeqRef.current += 1;
          if (superseded && superseded.text) {
            updateMessages((prev) => [
              ...dropEmptyReplies(prev, activeReqRef.current),
              {
                id: crypto.randomUUID(),
                role: "user",
                content: superseded.text,
                fromVoice: superseded.fromVoice,
                createdAt: superseded.createdAt,
              },
            ]);
          }
        }

        // The user was still talking: the earlier fragment got no reply yet, so both are one
        // request. Never joined with an image, across a See screen switch, or with "no" /
        // "stop". (Words that sounded like the app's own voice never get this far.)
        const prev = messagesRef.current[messagesRef.current.length - 1];
        if (
          prev &&
          text &&
          !isDismissOrStop(text) &&
          isVoiceContinuation(prev, true, arrivedAt) &&
          !prev.localAction &&
          (prev.images?.length ?? 0) === 0 &&
          (prev.createdAt ?? 0) >= seeScreenChangedAtRef.current
        ) {
          text = `${prev.content} ${text}`.trim();
          updateMessages((list) => list.filter((m) => m.id !== prev.id));
        }
      }

      const turn = ++turnSeqRef.current;
      setSubmitting(true);
      preparingRef.current = {
        turn,
        text,
        fromVoice,
        createdAt: arrivedAt,
      };
      setInput("");
      // An error from an earlier request does not belong under this one, even while it is
      // still being prepared or if it ends early.
      setErrorText(null);
      if (blurHideTimerRef.current) {
        clearTimeout(blurHideTimerRef.current);
        blurHideTimerRef.current = null;
      }
      if (!fromVoice) {
        // A typed request: the previous reply stops talking. (Spoken ones already cut it off.)
        abandonTurnRef.current(lastAssistantOf(messagesRef.current)?.id);
      }

      try {
        // Capture a fresh screen for explanation when See screen is enabled.
        const wantsLiveScreen =
          seeScreenRef.current &&
          !permissionMissingRef.current &&
          (fromVoice || !screenDismissedRef.current);

        let activeScreen = wantsLiveScreen ? screenCaptureRef.current : null;
        let captureFailed = false;

        // Always grab a fresh screen + high-res OCR snapshot on spoken turns and any turn >450ms
        // after initial hotkey capture, so navigating tabs in Safari or switching apps is reflected immediately.
        if (wantsLiveScreen) {
          const ageMs = activeScreen ? Date.now() - activeScreen.capturedAtMs : Infinity;
          if (fromVoice || !activeScreen || ageMs > 450) {
            startCaptureIndicator(turn);
            try {
              const fresh = await invoke<ScreenCapturePayload>("capture_active_screen", {
                includeOcr: true,
              });
              // See screen may have been switched off while this capture was running.
              if (turn === turnSeqRef.current && seeScreenRef.current) {
                activeScreen = fresh;
                applyFreshCapture(fresh);
              }
            } catch (err) {
              // Never fall back to the older capture: it would be sent as "the screen now".
              activeScreen = null;
              setScreenCapture(null);
              screenCaptureRef.current = null;
              if (String(err).toLowerCase().includes("permission")) {
                setPermissionMissing(true);
                permissionMissingRef.current = true;
              } else {
                captureFailed = true;
              }
            } finally {
              stopCaptureIndicator(turn);
            }
          }
        }
        // The saved settings (web search, language, name) are read when the bar opens; a
        // request made before that finished waits for them.
        await settingsLoadedRef.current;
        // Stopped, or a newer request came in, while the screen was being captured.
        if (turn !== turnSeqRef.current) return;
        // See screen switched off during the capture: the screen is not sent.
        if (!seeScreenRef.current) activeScreen = null;

        const imgsSnapshot = pendingImagesRef.current;
        if (!text && imgsSnapshot.length === 0 && !activeScreen) {
          return;
        }

        setErrorText(
          captureFailed ? "Couldn't see your screen this time, so the answer doesn't use it." : null
        ); = Boolean(activeScreen);
        const promptText =
          text ||
          (isScreenTurn
            ? "Explain what is currently on my screen."
            : "Analyze the attached image(s).");

        // Pasted images go along with the screenshot, never instead of it or dropped.
        const pastedImages = imgsSnapshot.map((img) => img.dataUrl);
        const currentTurnImages =
          isScreenTurn && activeScreen
            ? [activeScreen.imageDataUrl, ...pastedImages]
            : pastedImages;

        const screenContext: ScreenTurnContext | null =
          isScreenTurn && activeScreen
            ? {
                frontmostApp: activeScreen.frontmostApp,
                windowTitle: activeScreen.windowTitle ?? null,
                ocrText: activeScreen.ocrText ?? null,
                capturedAtMs: activeScreen.capturedAtMs,
              }
            : null;

        const screenBadgeLabel =
          isScreenTurn && activeScreen ? formatScreenDisplayLabel(activeScreen, 44) : undefined;

        const userMsg: UiChatMessage = {
          id: crypto.randomUUID(),
          role: "user",
          content: promptText,
          images: pastedImages.length > 0 ? pastedImages : undefined,
          screenApp: screenBadgeLabel,
          fromVoice,
          createdAt: arrivedAt,
        };
        const assistantId = crypto.randomUUID();
        const assistantPlaceholder: UiChatMessage = {
          id: assistantId,
          role: "assistant",
          content: "",
          toolSteps: [],
        };

        // The conversation so far, in order.
        const prior = dropEmptyReplies(messagesRef.current, null);
        const historyForApi = buildHistoryForApi(
          prior,
          { content: promptText, images: currentTurnImages },
          { isScreenTurn }
        );

        setPendingImages([]);
        pendingImagesRef.current = [];
        prepareSpeechRef.current(assistantId);
        activeReqRef.current = assistantId;
        streamingRef.current = true;
        setIsStreaming(true);
        preparingRef.current = null;
        setSubmitting(false);
        updateMessages(() => [...prior, userMsg, assistantPlaceholder]);

        let storedUserName: string | null = null;
        try {
          storedUserName = localStorage.getItem("local_desk_local_user");
        } catch {
          storedUserName = null;
        }

        try {
          await invoke("send_chat_stream", {
            requestId: assistantId,
            threadId: threadIdRef.current,
            messages: historyForApi,
            allowOnlineTools: allowOnlineRef.current,
            responseStyle: "quick",
            language: languageNameRef.current,
            userName: persistedUserNameRef.current || storedUserName || null,
            screenContext,
            voiceMode: fromVoice || ttsEnabledLatestRef.current,
          });
        } catch (err) {
          // Only the request on screen reports its error. One the user already stopped or
          // replaced must not show up under a newer turn.
          if (activeReqRef.current === assistantId) {
            activeReqRef.current = null;
            streamingRef.current = false;
            setIsStreaming(false);
            setErrorText(String(err));
            updateMessages((prev) => markRequestFailed(prev, assistantId));
          }
        }
      } finally {
        if (preparingRef.current?.turn === turn) preparingRef.current = null;
        if (turn === turnSeqRef.current && submittingRef.current) setSubmitting(false);
      }
    },
    [
      applyFreshCapture,
      interruptActiveStream,
      setSubmitting,
      startCaptureIndicator,
      stopCaptureIndicator,
      updateMessages,
    ]
  );

  const lastMsg = messages.length > 0 ? messages[messages.length - 1] : null;
  const hasStreamingText = Boolean(
    isStreaming && lastMsg?.role === "assistant" && lastMsg.content.length > 0
  );
  const rawToolLabel =
    isStreaming && lastMsg?.role === "assistant"
      ? lastMsg.toolSteps?.find((s) => s.status === "running")?.label ?? null
      : null;
  const activeToolLabel = rawToolLabel ? formatSafeToolBadgeLabel(rawToolLabel) : null;
  const activeVoiceConfirmation =
      [...messages]
        .reverse()
        .find(
          (m) =>
            m.terminalConfirmation &&
            (m.terminalConfirmation.status === "pending" ||
              m.terminalConfirmation.status === "running")
        )?.terminalConfirmation ?? null;
  

  const voice = useLocalVoice({
    windowLabel: "quick-bar",
    languageName,
    isStreaming,
    isCapturingScreen,
    hasStreamingText,
    isTurnPending: isSubmitting,
    onFinalTranscript: (transcript: string) => {
      void submitPrompt(transcript, true);
    },
    // The voice hook asks for this when the user talks over a reply, says "stop" or "wait", or
    // ends the call; it has already silenced its own speech. Those cut the request off at once.
    // A spoken request it accepted ("utterance") comes to submitPrompt right after this.
    onInterruptStream: (info?: VoiceInterruptInfo) => {
      if (info?.kind === "utterance") return;
      interruptActiveStream({ speech: "silenced" });
    },
  });

  ttsEnabledLatestRef.current = voice.ttsEnabled || voice.isCallActive;
  prepareSpeechRef.current = voice.prepareTurnForSpeech;
  abandonTurnRef.current = voice.abandonTurn;
  voiceEndCallRef.current = voice.endCall;

  /** This window has a voice call, its microphone, or its own speech running. */
  const voiceActiveRef = useRef(false);
  voiceActiveRef.current = voice.isCallActive || voice.isListening || voice.isSpeaking;

  /**
   * Ends whatever the bar is doing: the reply being written or the request being prepared,
   * and this window's voice. Used whenever the bar is closed, hidden or reset.
   */
  const endTurn = useCallback((): Promise<void> => {
    if (streamingRef.current || submittingRef.current) interruptActiveStream();
    // cancel_voice_listening and stop_speaking act on the app-wide microphone and voice. End
    // them only when this window has a call or is speaking, or hiding the bar would cut off the
    // main window's call or read-aloud. (Rust's hide paths already stop this window's own voice.)
    if (!voiceActiveRef.current) return Promise.resolve();
    return voiceEndCallRef.current();
  }, [interruptActiveStream]);
  const endTurnRef = useRef(endTurn);
  endTurnRef.current = endTurn;

  /** Stop / Cancel: ends the turn and silences the reply that was being read aloud. */
  const handleStop = () => {
    const activeId = activeReqRef.current;
    const lastAssistantId = lastAssistantOf(messagesRef.current)?.id;
    interruptActiveStream();
    // While a request was only being prepared, the previous reply may still be talking.
    if (!activeId || lastAssistantId !== activeId) abandonTurnRef.current(lastAssistantId);
  };

  const refreshScreenCapture = useCallback(
    async (promptPermission = false) => {
      if (isCapturingScreenRef.current) return;
      setIsCapturingScreen(true);
      isCapturingScreenRef.current = true;
      setErrorText(null);
      try {
        const perms = await invoke<ScreenPermissions>("check_screen_permissions", {
          prompt: promptPermission,
        });
        if (!perms.screenRecording) {
          setPermissionMissing(true);
          permissionMissingRef.current = true;
          setScreenCapture(null);
          screenCaptureRef.current = null;
          return;
        }

        setPermissionMissing(false);
        permissionMissingRef.current = false;
        const captured = await invoke<ScreenCapturePayload>("capture_active_screen", {
          includeOcr: true,
        });
        applyFreshCapture(captured);
      } catch (err) {
        const msg = String(err);
        if (msg.toLowerCase().includes("permission")) {
          setPermissionMissing(true);
          permissionMissingRef.current = true;
          setScreenCapture(null);
          screenCaptureRef.current = null;
        } else {
          setErrorText(msg);
        }
      } finally {
        // A request that started reading the screen meanwhile takes its own indicator down.
        if (capturingTurnRef.current === null) {
          setIsCapturingScreen(false);
          isCapturingScreenRef.current = false;
        }
      }
    },
    [applyFreshCapture]
  );

  async function handleApproveConfirm(confirmationId: string) {
    const targetThreadId = threadIdRef.current;
    updateMessages((prev) =>
      prev.map((m) =>
        m.terminalConfirmation?.confirmationId === confirmationId
          ? {
              ...m,
              terminalConfirmation: {
                ...m.terminalConfirmation,
                status: "running" as const,
                error: null,
              },
            }
          : m
      )
    );
  
    try {
      const res = await invoke<TerminalExecutionResult>("approve_terminal_command", {
        threadId: targetThreadId,
        confirmationId,
      });
      if (threadIdRef.current !== targetThreadId) return;
  
      const ok = !res.friendlyError;
  
      const noteMsg: UiChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: ok
          ? `Done: ${res.command}`
          : res.friendlyError ?? "That action didn't work.",
        localAction: true,
        createdAt: Date.now(),
      };
  
      updateMessages((prev) => [
        ...prev.map((m) =>
          m.terminalConfirmation?.confirmationId === confirmationId
            ? {
                ...m,
                terminalConfirmation: {
                  ...m.terminalConfirmation,
                  status: ok ? ("approved" as const) : ("failed" as const),
                  exitCode: res.exitCode,
                  output: ok ? res.output : null,
                  error: ok ? null : res.friendlyError ?? null,
                },
              }
            : m
        ),
        noteMsg,
      ]);
    } catch (err) {
      if (threadIdRef.current !== targetThreadId) return;
      const errText = String(err);
      const isExpired = errText.toLowerCase().includes("expired");
      updateMessages((prev) =>
        prev.map((m) =>
          m.terminalConfirmation?.confirmationId === confirmationId
            ? {
                ...m,
                terminalConfirmation: {
                  ...m.terminalConfirmation,
                  status: isExpired ? ("expired" as const) : ("failed" as const),
                  error: errText,
                },
              }
            : m
        )
      );
      setErrorText(errText);
    }
  }
  
  async function handleCancelConfirm(confirmationId: string) {
    const targetThreadId = threadIdRef.current;
    const cancelledCmd =
      messagesRef.current.find(
        (m) => m.terminalConfirmation?.confirmationId === confirmationId
      )?.terminalConfirmation?.command ?? "";
  
    await invoke("cancel_terminal_command", {
      threadId: targetThreadId,
      confirmationId,
    }).catch(() => {});
    if (threadIdRef.current !== targetThreadId) return;
  
    updateMessages((prev) => [
      ...prev.map((m) =>
        m.terminalConfirmation?.confirmationId === confirmationId
          ? {
              ...m, 
              terminalConfirmation: {
                ...m.terminalConfirmation,
                status: "cancelled" as const,
              },
            }
          : m
      ),
      {
        id: crypto.randomUUID(),
        role: "assistant",
        content: cancelledCmd
          ? `Cancelled action \`${cancelledCmd}\`.`
          : "Cancelled action.",
        localAction: true,
        createdAt: Date.now(),
      },
    ]);
  }

  useEffect(() => {
    document.documentElement.classList.add("quickbar-transparent");
    document.body.classList.add("quickbar-transparent");

    invoke("set_quick_bar_see_screen", { enabled: seeScreenRef.current }).catch(() => {});
    settingsLoadedRef.current = invoke<AssistantConfig>("get_assistant_config")
      .then((cfg) => {
        // The refs too: a request waiting on this reads them before the next render.
        allowOnlineRef.current = cfg.allowOnlineTools;
        persistedUserNameRef.current = cfg.userName ?? null;
        languageNameRef.current = languageNameFor(cfg.languageCode);
        setAllowOnline(cfg.allowOnlineTools);
        setPersistedUserName(cfg.userName ?? null);
        setLanguageName(languageNameFor(cfg.languageCode));
      })
      .catch(() => {});

    const onStorage = (e: StorageEvent) => {
      if (e.key === "local_desk_theme") {
        document.documentElement.dataset.theme = e.newValue === "dark" ? "dark" : "light";
      }
    };
    window.addEventListener("storage", onStorage);

    return () => {
      window.removeEventListener("storage", onStorage);
      document.documentElement.classList.remove("quickbar-transparent");
      document.body.classList.remove("quickbar-transparent");
    };
  }, []);

  // Auto-size the OS window for the compact bar, voice flow, screen strip, or chat pane.
  useEffect(() => {
    const hasConversation = messages.length > 0 || Boolean(errorText) || Boolean(voice.voiceError);
    const hasImages = pendingImages.length > 0;
    const showScreenPermBanner = seeScreen && permissionMissing;
    const showVoicePermBanner = Boolean(voice.missingPermission);
    const showSpeechSetupBanner = Boolean(voice.speechSetup || voice.speechModelProgress);
    const showScreenBar = seeScreen && !permissionMissing;
    const showVoiceLiveBar = voice.phase !== "idle";

    let targetWidth = QUICK_WIDTH;
    let targetHeight = 124;
    if (voice.isCallActive) {
      targetWidth = optionsOpen
        ? VOICE_OPTIONS_WIDTH
        : activeVoiceConfirmation
          ? 440
          : VOICE_PANEL_WIDTH;
      targetHeight = activeVoiceConfirmation ? VOICE_PANEL_HEIGHT + 185 : VOICE_PANEL_HEIGHT;
    } else {
      if (optionsOpen) targetHeight += 320;
      if (hasConversation) {
        targetHeight = showVoiceLiveBar ? 545 : 510;
      } else {
        if (showScreenPermBanner) targetHeight += 72;
        if (showVoicePermBanner) targetHeight += 74;
        if (showSpeechSetupBanner) targetHeight += 88;
        if (showScreenBar) targetHeight += 52;
        if (showVoiceLiveBar) targetHeight += 56;
        if (hasImages) targetHeight += 64;
      }
    }

    getCurrentWindow()
      .setSize(new LogicalSize(targetWidth, targetHeight))
      .catch((error) => console.error("Could not resize Quick View", error));
  }, [
    messages.length,
    optionsOpen,
    pendingImages.length,
    errorText,
    seeScreen,
    permissionMissing,
    screenCapture,
    screenDismissed,
    isCapturingScreen,
    voice.missingPermission,
    voice.speechSetup,
    voice.speechModelProgress,
    voice.phase,
    voice.isCallActive,
    voice.voiceError,
  ]);

  useEffect(() => {
    const generation = ++voicePanelPositionGenerationRef.current;
    const window = getCurrentWindow();

    if (!voice.isCallActive) {
      const originalPosition = voicePanelOriginalPositionRef.current;
      voicePanelOriginalPositionRef.current = null;
      voicePanelMonitorRef.current = null;
      if (originalPosition) {
        void window
          .setPosition(originalPosition)
          .catch((error) => console.error("Could not restore Quick View position", error));
      }
      return;
    }

    void (async () => {
      try {
        if (!voicePanelOriginalPositionRef.current || !voicePanelMonitorRef.current) {
          const [originalPosition, monitor] = await Promise.all([
            window.outerPosition(),
            currentMonitor(),
          ]);
          if (generation !== voicePanelPositionGenerationRef.current) return;
          voicePanelOriginalPositionRef.current ??= originalPosition;
          voicePanelMonitorRef.current ??= monitor;
        }

        const monitor = voicePanelMonitorRef.current;
        if (!monitor) return;

        const scale = monitor.scaleFactor;
        const edge = Math.round(12 * scale);
        const panelWidth = Math.round(
          (optionsOpen ? VOICE_OPTIONS_WIDTH : VOICE_PANEL_WIDTH) * scale
        );
        const x = Math.max(
          monitor.workArea.position.x + edge,
          monitor.workArea.position.x + monitor.workArea.size.width - panelWidth - edge
        );
        const panelHeight = Math.round(VOICE_PANEL_HEIGHT * scale);
        const y = Math.max(
          monitor.workArea.position.y + edge,
          monitor.workArea.position.y + monitor.workArea.size.height - panelHeight - edge
        );
        await window.setPosition(new PhysicalPosition(x, y));
      } catch (error) {
        console.error("Could not position compact voice panel", error);
      }
    })();
  }, [optionsOpen, voice.isCallActive]);

  useEffect(() => {
    if (messages.length > 0) {
      scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, showFullChat]);

  // Stream completed clauses into TTS during active turns. A reply the user cut off is never
  // read any further.
  useEffect(() => {
    if ((!voice.ttsEnabled && !voice.isCallActive) || messages.length === 0) return;
    const last = messages[messages.length - 1];
    if (last.role === "assistant" && last.content && !last.interrupted) {
      voice.feedAssistantStream(last.content, !isStreaming, last.id);
    }
  }, [messages, isStreaming, voice.ttsEnabled, voice.isCallActive, voice.feedAssistantStream]);

  useEffect(() => {
    let disposed = false;
    let focusRefreshTimer: ReturnType<typeof setTimeout> | null = null;
    const unsubs: Array<() => void> = [];

    // Keep Quick Bar open while Live Voice Chat is active so you can navigate other apps!
    // And while a request is being prepared or answered.
    const mayAutoHide = () =>
      !pinnedRef.current &&
      !streamingRef.current &&
      !submittingRef.current &&
      !voiceActiveRef.current &&
      !openingSettingsRef.current;

    // Hides the bar a little later if the user has not come back to it. Only for the turn that
    // asked for it, and only once that turn is done: when a newer turn starts, the bar stays.
    const scheduleDeferredHide = (delayMs: number) => {
      const turnAtSchedule = turnSeqRef.current;
      if (blurHideTimerRef.current) clearTimeout(blurHideTimerRef.current);
      const fire = () => {
        blurHideTimerRef.current = null;
        if (disposed || turnSeqRef.current !== turnAtSchedule) return;
        if (streamingRef.current || submittingRef.current) {
          // That turn is still going; look again once it has had time to finish.
          blurHideTimerRef.current = setTimeout(fire, 1500);
          return;
        }
        if (!document.hasFocus() && mayAutoHide()) {
          void invoke("hide_quick_bar");
        }
      };
      blurHideTimerRef.current = setTimeout(fire, delayMs);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        void endTurnRef.current();
        void invoke("hide_quick_bar");
      }
    };
    window.addEventListener("keydown", onKeyDown);

    async function wireEvents() {
      const unShown = await listen<QuickBarShownPayload | null>("quick-bar-shown", (e) => {
        if (disposed) return;
        const payload = e.payload;

        if (seeScreenRef.current && payload) {
          if (payload.permissionMissing) {
            setPermissionMissing(true);
            permissionMissingRef.current = true;
            setScreenCapture(null);
            screenCaptureRef.current = null;
          } else if (payload.capture) {
            setPermissionMissing(false);
            permissionMissingRef.current = false;
            applyFreshCapture(payload.capture);
            setErrorText(null);
          } else if (payload.error) {
            setErrorText(payload.error);
          } else {
            void refreshScreenCapture(false);
          }
        }

        setTimeout(() => inputRef.current?.focus(), 30);
      });
      if (disposed) return unShown();
      unsubs.push(unShown);
      const unCfg = await listen<AssistantConfig>("assistant-config-updated", (e) => {
     if (disposed) return;
     setAllowOnline(e.payload.allowOnlineTools);
     setPersistedUserName(e.payload.userName ?? null);
     setLanguageName(languageNameFor(e.payload.languageCode));
   });
   if (disposed) return unCfg();
   unsubs.push(unCfg);

  const unFiles = await listen<ChatFilesLocatedPayload>("chat-files-located", (e) => {
    if (disposed || e.payload.threadId !== threadIdRef.current) return;
    updateMessages((prev) =>
      prev.map((m) =>
        m.id === e.payload.requestId
          ? {
              ...m,
              locatedFiles: [
                ...(m.locatedFiles ?? []).filter(
                  (old) => !e.payload.files.some((inc) => inc.path === old.path)
                ),
                ...e.payload.files,
              ].slice(-6),
            }
          : m
      )
    );
  });
   if (disposed) return unFiles();
   unsubs.push(unFiles);

const unConfirmReq = await listen<TerminalConfirmationPayload>(
        "terminal-confirmation-requested",
        (e) => {
          if (disposed || e.payload.threadId !== threadIdRef.current) return;
          const p = e.payload;
          updateMessages((prev) =>
            prev.map((m) => {
              if (m.id === p.requestId) {
                return {
                  ...m,
                  terminalConfirmation: {
                    confirmationId: p.confirmationId,
                    threadId: p.threadId,
                    command: p.command,
                    workingDir: p.workingDir,
                    displayWorkingDir: p.displayWorkingDir,
                    reason: p.reason,
                    expiresAtMs: p.expiresAtMs,
                    status: "pending" as const,
                  },
                };
              }
              if (m.terminalConfirmation?.status === "pending") {
                return {
                  ...m,
                  terminalConfirmation: { ...m.terminalConfirmation, status: "superseded" as const },
                };
              }
              return m;
            })
          );
        }
      );
      if (disposed) return unConfirmReq();
      unsubs.push(unConfirmReq);

      const unConfirmRes = await listen<TerminalConfirmationResolvedPayload>(
        "terminal-confirmation-resolved",
        (e) => {
          if (disposed || e.payload.threadId !== threadIdRef.current) return;
          const p = e.payload;
          updateMessages((prev) =>
            prev.map((m) =>
              m.terminalConfirmation?.confirmationId === p.confirmationId
                ? {
                    ...m,
                    terminalConfirmation: {
                      ...m.terminalConfirmation,
                      status: p.status,
                      exitCode: p.exitCode ?? m.terminalConfirmation.exitCode,
                      output: p.output ?? m.terminalConfirmation.output,
                      error: p.error ?? m.terminalConfirmation.error,
                    },
                  }
                : m
            )
          );
        }
      );
      if (disposed) return unConfirmRes();
      unsubs.push(unConfirmRes);

      // The bar was hidden (hotkey, Esc, closed, or handed over to the main window). Rust has
      // already stopped this window's requests.
      const unHidden = await listen<null>("quick-bar-hidden", () => {
        if (disposed) return;
        void endTurnRef.current();
      });
      if (disposed) return unHidden();
      unsubs.push(unHidden);

      const unFocus = await getCurrentWindow().onFocusChanged(({ payload: focused }) => {
        if (disposed) return;
        if (focused) {
          if (seeScreenRef.current && permissionMissingRef.current) {
            void refreshScreenCapture(false);
          } else if (
            seeScreenRef.current &&
            !permissionMissingRef.current &&
            !screenDismissedRef.current &&
            !streamingRef.current
          ) {
            // Refresh the preview pill when clicking back into a pinned / voice-active Quick Bar
            // after navigating to another Safari tab or application.
            if (focusRefreshTimer) clearTimeout(focusRefreshTimer);
            focusRefreshTimer = setTimeout(() => {
              if (
                !disposed &&
                seeScreenRef.current &&
                !permissionMissingRef.current &&
                !screenDismissedRef.current &&
                !streamingRef.current &&
                !isCapturingScreenRef.current &&
                Date.now() - lastCaptureAtRef.current > 1200
              ) {
                void refreshScreenCapture(false);
              }
            }, 180);
          }
          void voice.checkPermissions(false);
          return;
        }
        if (!focused && mayAutoHide()) {
          void invoke("hide_quick_bar");
        }
      });
      if (disposed) return unFocus();
      unsubs.push(unFocus);

      const unTool = await listen<ToolActivityPayload>("chat-tool-activity", (e) => {
        if (disposed) return;
        const { request_id, step_id, label, status } = e.payload;
        const isActive = activeReqRef.current === request_id;
        // A late result only completes an activity step already shown in the reply.
        if (!isActive && (status !== "done" || label === "Stopped")) return;

        updateMessages((prev) =>
          prev.map((m) => {
            if (m.id !== request_id) return m;
            const steps = m.toolSteps ?? [];
            const exists = steps.some((s) => s.stepId === step_id);
            // A late result only completes a step the reply already shows; it never adds one.
            if (!isActive && !exists) return m;
            const updated = exists
              ? steps.map((s) => (s.stepId === step_id ? { stepId: step_id, label, status } : s))
              : [...steps, { stepId: step_id, label, status }];
            return { ...m, toolSteps: updated };
          })
        );
      });
      if (disposed) return unTool();
      unsubs.push(unTool);

      const unStream = await listen<ChatStreamPayload>("chat-stream", (e) => {
        if (disposed) return;
        const { request_id, delta, done, error } = e.payload;
        if (activeReqRef.current !== request_id) return;

        if (delta) {
          updateMessages((prev) =>
            prev.map((m) => (m.id === request_id ? { ...m, content: m.content + delta } : m))
          );
        }
        if (error) setErrorText(error);
        if (done) {
          activeReqRef.current = null;
          streamingRef.current = false;
          setIsStreaming(false);
          // A request that ended in an error with nothing said: the question stays unanswered.
          if (error) updateMessages((prev) => markRequestFailed(prev, request_id));
          scheduleDeferredHide(1500);
        }
      });
      if (disposed) return unStream();
      unsubs.push(unStream);
    }

    void wireEvents();
    return () => {
      disposed = true;
      if (focusRefreshTimer) clearTimeout(focusRefreshTimer);
      if (blurHideTimerRef.current) {
        clearTimeout(blurHideTimerRef.current);
        blurHideTimerRef.current = null;
      }
      window.removeEventListener("keydown", onKeyDown);
      unsubs.forEach((fn) => fn());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [applyFreshCapture, refreshScreenCapture, updateMessages]);

  async function handleToggleSeeScreen() {
    const next = !seeScreen;
    setSeeScreen(next);
    seeScreenRef.current = next;
    seeScreenChangedAtRef.current = Date.now();
    screenDismissedRef.current = false;
    setScreenDismissed(false);

    try {
      localStorage.setItem(SEE_SCREEN_STORAGE_KEY, next ? "1" : "0");
    } catch {
      // Ignore storage write errors
    }
    void invoke("set_quick_bar_see_screen", { enabled: next }).catch(() => {});

    if (!next) {
      setScreenCapture(null);
      screenCaptureRef.current = null;
      setPermissionMissing(false);
      permissionMissingRef.current = false;
      return;
    }

    await refreshScreenCapture(true);
    inputRef.current?.focus();
  }

  async function handleOpenScreenPermissionSettings() {
    openingSettingsRef.current = true;
    try {
      await invoke<ScreenPermissions>("check_screen_permissions", { prompt: true }).catch(
        () => {}
      );
      await invoke("open_screen_permission_settings", {
        permission: "screen_recording",
      });
    } catch (err) {
      setErrorText(String(err));
    } finally {
      setTimeout(() => {
        openingSettingsRef.current = false;
      }, 600);
    }
  }

  async function handleOpenVoicePermissionSettings() {
    openingSettingsRef.current = true;
    try {
      await voice.openPermissionSettings();
    } finally {
      setTimeout(() => {
        openingSettingsRef.current = false;
      }, 600);
    }
  }

  async function handleDownloadSpeechModel() {
    const ready = await voice.downloadSpeechModel();
    // The user was starting voice chat when the download was offered; carry on with that.
    if (ready) await voice.startCall();
  }

  async function handlePaste(e: React.ClipboardEvent<HTMLTextAreaElement>) {
    const items = Array.from(e.clipboardData?.items ?? []);
    const imgItems = items.filter((it) => it.type.startsWith("image/"));
    if (imgItems.length === 0) return;

    e.preventDefault();
    for (const item of imgItems) {
      const file = item.getAsFile();
      if (!file) continue;
      const dataUrl = await resizeImageToDataUrl(file);
      if (dataUrl) {
        setPendingImages((prev) => [...prev.slice(-2), { id: crypto.randomUUID(), dataUrl }]);
      }
    }
  }

  async function handleOpenInFullWindow() {
    // Stop first, so the saved thread holds the reply as far as it got (marked as cut off) and
    // nothing goes on acting from a bar that is about to hide.
    await endTurn();

    // A reply that only acted ("Clicked Export", no words) is kept: the main window tells the
    // model about those steps, so it still knows what was done.
    const nonEmpty = messagesRef.current.filter(
      (m) =>
        m.content.trim().length > 0 ||
        (m.role === "assistant" &&
          ((m.toolSteps?.length ?? 0) > 0 ||
            Boolean(m.terminalConfirmation) ||
            (m.locatedFiles?.length ?? 0) > 0))
    );
    if (nonEmpty.length === 0) {
      await invoke("open_main_window", { threadId: null });
      return;
    }

    const threadId = threadIdRef.current;
    const firstUser = nonEmpty.find((m) => m.role === "user")?.content ?? "Quick Chat";
    const title = stripBase64DataUrls(firstUser).slice(0, 48) || "Quick Chat";

    // The flags travel too: the main window must keep turns the app answered itself out of the
    // model's words, and must know which replies were cut off or never came.
    const diskSafeMessages: UiChatMessage[] = nonEmpty.map((m) => ({
      id: m.id,
      role: m.role,
      content: stripBase64DataUrls(m.content),
      ...(m.attachments && m.attachments.length > 0 ? { attachments: m.attachments } : {}),
      ...(m.toolSteps && m.toolSteps.length > 0 ? { toolSteps: m.toolSteps } : {}),
      ...(m.localAction ? { localAction: true } : {}),
      // Only the app's name goes to disk. The badge also carries the window title, which can
      // name a customer, file or record that was on screen; that stays in this session only.
      ...(m.screenApp ? { screenApp: appNameOnly(m.screenApp) } : {}),
      ...(m.interrupted ? { interrupted: true } : {}),
      ...(m.failed ? { failed: true } : {}),
      ...(m.locatedFiles && m.locatedFiles.length > 0 ? { locatedFiles: m.locatedFiles } : {}),
      ...(m.terminalConfirmation ? { terminalConfirmation: m.terminalConfirmation } : {}),
    }));

    const payload: StoredChatThread = {
      id: threadId,
      title,
      createdAt: createdAtRef.current,
      updatedAt: Date.now(),
      messages: diskSafeMessages,
    };

    try {
      // A new conversation: it must not exist on disk yet (revision 0).
      await invoke("save_chat_thread", { thread: payload, expectedRevision: 0 });
    } catch (err) {
      // The main window could only open a conversation that was never saved. Keep it here, so
      // nothing is lost, and let the user try again.
      setErrorText(
        `Couldn't move this conversation to the full window, so it stays here. ${stripErrorCode(
          String(err)
        )}`
      );
      return;
    }

    threadIdRef.current = crypto.randomUUID();
    createdAtRef.current = Date.now();
    updateMessages(() => []);
    setShowFullChat(false);
    setPendingImages([]);
    setInput("");
    setErrorText(null);

    await invoke("open_main_window", { threadId });
  }

  function handleClear() {
    void endTurn();
    threadIdRef.current = crypto.randomUUID();
    createdAtRef.current = Date.now();
    updateMessages(() => []);
    setPendingImages([]);
    setErrorText(null);
    voice.setVoiceError(null);
    inputRef.current?.focus();
  }

  const activeScreenReady =
    seeScreen && !permissionMissing && !screenDismissed && Boolean(screenCapture);
  // Enter and the send button follow the same rule. A background screen refresh does not
  // block sending; the request takes its own fresh capture anyway.
  const canSend =
    !isStreaming &&
    !isSubmitting &&
    (input.trim().length > 0 || pendingImages.length > 0 || activeScreenReady);

  const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant" && m.content);
  const latestUserIndex = messages.reduce(
    (latestIndex, message, index) => (message.role === "user" ? index : latestIndex),
    -1
  );
  const visibleMessages = showFullChat ? messages : messages.slice(Math.max(0, latestUserIndex));

  const pillDisplayLabel = screenCapture ? formatScreenDisplayLabel(screenCapture, 36) : "";
  const pillTooltip = screenCapture
    ? screenCapture.windowTitle
      ? `${screenCapture.frontmostApp} — ${screenCapture.windowTitle}`
      : screenCapture.frontmostApp
    : "";
  const voiceScreenReady = seeScreen && !permissionMissing && Boolean(screenCapture);
  const voiceScreenStatus = permissionMissing
    ? "No access"
    : isCapturingScreen
      ? "Updating…"
      : seeScreen
        ? "Waiting…"
        : "Screen off";
  const micIntensity = Number.isFinite(voice.micLevel)
    ? Math.min(1, Math.max(0, voice.micLevel))
    : 0;
  const voiceModeLabel =
    voice.phase === "listening"
      ? voice.justInterrupted
        ? "Your turn"
        : "Listening"
      : voice.phase === "muted"
        ? "Microphone paused"
        : voice.phase === "capturing"
          ? "Checking screen"
          : voice.phase === "thinking"
            ? activeToolLabel || "Thinking"
            : voice.phase === "creating"
              ? "Preparing a reply"
              : "Speaking";

  return (
    <div
      className={`quickbar-shell${voice.isCallActive ? " quickbar-shell-voice" : ""}${
        voice.isCallActive && optionsOpen ? " quickbar-shell-voice-options-open" : ""
      }`}
    >
      <div className="quickbar-card" ref={cardRef}>
        {/* Draggable Header Strip */}
        <div className="quickbar-header" data-tauri-drag-region>
          <div className="quickbar-brand" data-tauri-drag-region>
            <span className="quickbar-dot" />
            <span>Local Desk</span>
          </div>

          <div className="quickbar-actions">
            <div className="quickbar-options">
              <button
                type="button"
                className={`quickbar-text-btn quickbar-options-trigger ${
                  optionsOpen ? "active" : ""
                }`}
                onClick={() => setOptionsOpen((open) => !open)}
                aria-expanded={optionsOpen}
                aria-controls="quickbar-options-panel"
              >
                <span>Options</span>
                <QuickBarIcon
                  name="chevronDown"
                  size={12}
                  className="quickbar-options-chevron"
                />
              </button>
              {optionsOpen && (
                <div
                  className="quickbar-options-panel"
                  id="quickbar-options-panel"
                  aria-label="Quickbar options"
                >
                  <div className="quickbar-options-heading">Quick settings</div>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => void handleToggleSeeScreen()}
                    aria-pressed={seeScreen}
                  >
                    <QuickBarIcon name="screen" size={15} />
                    <span>See screen</span>
                    <span className="quickbar-option-status">{seeScreen ? "On" : "Off"}</span>
                  </button>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => {
                      setOptionsOpen(false);
                      void voice.toggleHandsFree();
                    }}
                    aria-pressed={voice.isCallActive}
                  >
                    <QuickBarIcon name="mic" size={15} />
                    <span>Live voice chat</span>
                    <span className="quickbar-option-status">
                      {voice.isCallActive ? "On" : "Off"}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => {
                      if (voice.isSpeaking) {
                        if (streamingRef.current) {
                          // A plain stop would pick up again at the reply's next sentence.
                          voice.abandonTurn(lastAssistantOf(messagesRef.current)?.id);
                        } else {
                          void voice.stopSpeaking();
                        }
                      } else {
                        voice.toggleTts();
                      }
                    }}
                    aria-pressed={voice.ttsEnabled}
                  >
                    <QuickBarIcon
                      name={voice.ttsEnabled ? "speaker" : "speakerOff"}
                      size={15}
                    />
                    <span>Read replies aloud</span>
                    <span className="quickbar-option-status">
                      {voice.ttsEnabled ? "On" : "Off"}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => {
                      const next = !allowOnlineRef.current;
                      allowOnlineRef.current = next;
                      setAllowOnline(next);
                      void invoke("update_assistant_preferences", {
                        patch: { allowOnlineTools: next },
                      }).catch(() => {
                        // Not saved: show the setting as it really is.
                        void invoke<AssistantConfig>("get_assistant_config")
                          .then((cfg) => cfg.allowOnlineTools)
                          .catch(() => !next)
                          .then((saved) => {
                            allowOnlineRef.current = saved;
                            setAllowOnline(saved);
                            setErrorText(
                              `Couldn't save the web search setting, so it's still ${saved ? "on" : "off"}. Please try again.`
                            );
                          });
                      });
                    }}
                    aria-pressed={allowOnline}
                  >
                    <QuickBarIcon name="globe" size={15} />
                    <span>Web search</span>
                    <span className="quickbar-option-status">{allowOnline ? "On" : "Off"}</span>
                  </button>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => setPinned((value) => !value)}
                    aria-pressed={pinned}
                  >
                    <QuickBarIcon name="pin" size={15} />
                    <span>Keep open</span>
                    <span className="quickbar-option-status">{pinned ? "On" : "Off"}</span>
                  </button>
                </div>
              )}
            </div>

            {messages.length > 0 && (
              <button
                type="button"
                className="quickbar-text-btn quickbar-header-btn"
                onClick={handleClear}
                title="Start a new chat"
              >
                New
              </button>
            )}

            <button
              type="button"
              className="quickbar-icon-btn quickbar-header-icon"
              onClick={() => void handleOpenInFullWindow()}
              title="Continue in full Local Desk window"
              aria-label="Continue in full Local Desk window"
            >
              <QuickBarIcon name="open" size={13} />
            </button>

            <button
              type="button"
              className="quickbar-icon-btn quickbar-header-icon"
              onClick={() => {
                void endTurn();
                void invoke("hide_quick_bar");
              }}
              title="Hide (Esc)"
              aria-label="Hide quick bar"
            >
              <QuickBarIcon name="close" />
            </button>
          </div>
        </div>

        {/* Inline OS Screen Recording Permission Banner */}
        {seeScreen && permissionMissing && (
          <div className="quickbar-permission-banner" role="region" aria-label="Screen permission">
            <div className="quickbar-permission-copy">
              <strong>Screen Recording access needed</strong>
              <span>Allow Local Desk in System Settings to read your active display locally.</span>
            </div>
            <div className="quickbar-permission-actions">
              <button
                type="button"
                className="quickbar-perm-primary"
                onClick={() => void handleOpenScreenPermissionSettings()}
              >
                Open System Settings
              </button>
              <button
                type="button"
                className="quickbar-text-btn"
                onClick={() => void refreshScreenCapture(false)}
              >
                Retry
              </button>
            </div>
          </div>
        )}

        {/* Inline Microphone / Speech Recognition Permission Banner */}
        {voice.missingPermission && (
          <div className="quickbar-permission-banner" role="region" aria-label="Voice permission">
            <div className="quickbar-permission-copy">
              <strong>
                {voice.missingPermission === "microphone"
                  ? "Microphone access needed"
                  : "Speech Recognition access needed"}
              </strong>
              <span>
                {voice.permissionDeniedHint && voice.missingPermission === "speech"
                  ? "Enable in System Settings (run tauri dev from Terminal.app if VS Code suppressed the prompt)."
                  : "Enable access in System Settings for live voice chat & screen guidance."}
              </span>
            </div>
            <div className="quickbar-permission-actions">
              <button
                type="button"
                className="quickbar-perm-primary"
                onClick={() => void handleOpenVoicePermissionSettings()}
              >
                Open System Settings
              </button>
              <button
                type="button"
                className="quickbar-text-btn"
                onClick={() => void voice.checkPermissions(true)}
              >
                Retry
              </button>
            </div>
          </div>
        )}

        {/* Local speech recognition (Whisper) still needs its model, or was left out of this build */}
        <SpeechSetupBanner
          need={voice.speechSetup}
          progress={voice.speechModelProgress}
          modelBytes={voice.speechModelBytes}
          onDownload={() => void handleDownloadSpeechModel()}
          onCancelDownload={() => void voice.cancelSpeechModelDownload()}
          onDismiss={voice.dismissSpeechSetup}
        />

        {/* Compact Removable Screen Preview Pill (shows App + Active Safari/Window Tab Title) */}
        {!voice.isCallActive && seeScreen && !permissionMissing && (
          <div className="quickbar-screen-row">
            {isCapturingScreen ? (
              <div className="quickbar-screen-pill">
                <QuickBarIcon name="loading" size={13} className="quickbar-icon-spin" />
                <span className="quickbar-screen-app">Refreshing active screen & OCR...</span>
              </div>
            ) : screenCapture && !screenDismissed ? (
              <div className="quickbar-screen-pill">
                <img
                  src={screenCapture.imageDataUrl}
                  alt={`Active screen: ${pillTooltip}`}
                  className="quickbar-screen-thumb"
                />
                <span className="quickbar-screen-app" title={pillTooltip}>
                  Screen · <strong>{pillDisplayLabel}</strong>
                </span>
                {screenCapture.ocrText && <span className="quickbar-screen-ocr-tag">OCR</span>}
                <button
                  type="button"
                  className="quickbar-screen-pill-btn"
                  onClick={() => void refreshScreenCapture(false)}
                  title="Refresh screen capture"
                  aria-label="Refresh screen capture"
                >
                  <QuickBarIcon name="refresh" size={12} />
                </button>
                <button
                  type="button"
                  className="quickbar-screen-pill-btn"
                  onClick={() => {
                    setScreenCapture(null);
                    screenCaptureRef.current = null;
                    setScreenDismissed(true);
                    screenDismissedRef.current = true;
                  }}
                  title="Detach screen from next typed message"
                  aria-label="Remove screen capture"
                >
                  <QuickBarIcon name="close" size={12} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="quickbar-screen-recapture"
                onClick={() => {
                  setScreenDismissed(false);
                  screenDismissedRef.current = false;
                  void refreshScreenCapture(false);
                }}
              >
                <QuickBarIcon name="refresh" size={12} />
                <span>Capture active screen</span>
              </button>
            )}
          </div>
        )}

        {voice.isCallActive ? (
          <section
            className={`quickbar-voice-flow quickbar-voice-flow-compact quickbar-voice-flow-${voice.phase}`}
            aria-label="Live voice conversation"
          >
            <div
              className={`quickbar-voice-screen${
                voiceScreenReady ? " quickbar-voice-screen-sharing" : ""
              }`}
              title={voiceScreenReady ? pillTooltip : voiceScreenStatus}
              aria-label={
                voiceScreenReady
                  ? `Agent is seeing ${pillTooltip}`
                  : voiceScreenStatus
              }
            >
              {voiceScreenReady && screenCapture ? (
                <img
                  src={screenCapture.imageDataUrl}
                  alt=""
                  className="quickbar-voice-screen-thumb"
                />
              ) : (
                <span className="quickbar-voice-screen-icon" aria-hidden="true">
                  <QuickBarIcon
                    name={isCapturingScreen ? "loading" : "screen"}
                    size={15}
                    className={isCapturingScreen ? "quickbar-icon-spin" : undefined}
                  />
                </span>
              )}
              <span className="quickbar-voice-screen-copy">
                {voiceScreenReady && <span className="quickbar-voice-screen-dot" />}
                <strong>
                  {voiceScreenReady && screenCapture
                    ? screenCapture.frontmostApp
                    : voiceScreenStatus}
                </strong>
              </span>
            </div>
            <div
              className={`quickbar-voice-waveform quickbar-voice-waveform-${voice.phase}`}
              aria-hidden="true"
            >
              {VOICE_WAVE_BARS.map((amplitude, index) => (
                <span
                  className="quickbar-voice-wave-bar"
                  key={index}
                  style={{
                    height: `${voice.phase === "listening"
                      ? 4 + amplitude * micIntensity * 24
                      : 7 + amplitude * 13}px`,
                    animationDelay: `${index * 65}ms`,
                  }}
                />
              ))}
            </div>
            <div className="quickbar-voice-state" role="status" aria-live="polite">
              {voiceModeLabel}
            </div>
            {voice.phase === "listening" && voice.liveTranscript.trim() && (
              <p className="quickbar-voice-transcript">{voice.liveTranscript}</p>
            )}
            {activeVoiceConfirmation && (
              <TerminalConfirmationCard
                compact
                confirmation={activeVoiceConfirmation}
                onApprove={handleApproveConfirm}
                onCancel={handleCancelConfirm}
              />
            )}
            <div className="quickbar-voice-controls">
              <button
                type="button"
                className="quickbar-voice-control"
                onClick={() => void voice.toggleMute()}
                aria-label={voice.phase === "muted" ? "Resume microphone" : "Mute microphone"}
              >
                <QuickBarIcon name="mic" size={14} />
                <span>{voice.phase === "muted" ? "Resume" : "Mute"}</span>
              </button>
              <button
                type="button"
                className="quickbar-voice-control is-end"
                onClick={() => void voice.endCall()}
                aria-label="End live voice chat"
              >
                <QuickBarIcon name="close" size={14} />
                <span>End</span>
              </button>
            </div>
          </section>
        ) : (
          <VoiceLiveBar
            compact
            phase={voice.phase}
            micLevel={voice.micLevel}
            liveTranscript={voice.liveTranscript}
            justInterrupted={voice.justInterrupted}
            activeToolLabel={activeToolLabel}
            onSendNow={() => void voice.commitUtteranceNow()}
            onQuietSpeech={() => {
              voice.abandonTurn(lastAssistantOf(messagesRef.current)?.id);
              if (streamingRef.current) interruptActiveStream({ speech: "silenced" });
            }}
            onToggleMute={() => void voice.toggleMute()}
            onEndCall={() => void voice.endCall()}
          />
        )}

        {/* Pasted Clipboard Screenshot Previews */}
        {!voice.isCallActive && pendingImages.length > 0 && (
          <div className="quickbar-images">
            {pendingImages.map((img) => (
              <div key={img.id} className="quickbar-thumb">
                <img src={img.dataUrl} alt="Pasted screenshot" />
                <button
                  type="button"
                  aria-label="Remove pasted screenshot"
                  onClick={() =>
                    setPendingImages((prev) => prev.filter((item) => item.id !== img.id))
                  }
                >
                  <QuickBarIcon name="close" size={11} />
                </button>
              </div>
            ))}
          </div>
        )}

        {/* Quick Prompt Row with Live Voice Mic + Send */}
        {!voice.isCallActive && (
          <div className="quickbar-input-row">
            <textarea
              ref={inputRef}
              rows={1}
              className="quickbar-input"
              placeholder={
                activeScreenReady && screenCapture
                  ? `Ask about ${screenCapture.frontmostApp} or how to use it`
                  : "Ask Local Desk, tap the mic for live voice, or paste a screenshot..."
              }
              value={input}
              autoFocus
              onChange={(e) => setInput(e.target.value)}
              onPaste={(e) => void handlePaste(e)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (canSend) void submitPrompt(input, false);
                }
              }}
            />

            <button
              type="button"
              className="voice-mic-btn"
              onClick={() => void voice.toggleListening()}
              title="Start live two-way voice chat"
              aria-label="Start live voice chat"
            >
              <QuickBarIcon name="mic" size={15} />
            </button>

            {isStreaming || isSubmitting ? (
              <button
                type="button"
                className="quickbar-send-btn"
                onClick={handleStop}
                title={isStreaming ? "Stop" : "Cancel"}
                aria-label={isStreaming ? "Stop response" : "Cancel request"}
              >
                <QuickBarIcon name="stop" size={12} />
              </button>
            ) : (
              <button
                type="button"
                className="quickbar-send-btn"
                disabled={!canSend}
                onClick={() => void submitPrompt(input, false)}
                title="Send (Enter)"
                aria-label="Send message"
              >
                <QuickBarIcon name="send" size={15} />
              </button>
            )}
          </div>
        )}

        {/* Expandable Response Pane */}
        {!voice.isCallActive && (messages.length > 0 || errorText || voice.voiceError) && (
          <div className="quickbar-body">
            {(errorText || voice.voiceError) && (
              <div className="quickbar-error">
                {stripErrorCode(errorText || voice.voiceError || "")}
              </div>
            )}

            {messages.length > 1 && (
              <button
                type="button"
                className="quickbar-text-btn quickbar-history-toggle"
                onClick={() => setShowFullChat((showing) => !showing)}
                aria-expanded={showFullChat}
              >
                {showFullChat ? "Show latest chat" : `Show full chat (${messages.length} messages)`}
              </button>
            )}

            {visibleMessages.map((m, idx) => {
              const isLast = idx === visibleMessages.length - 1;
              return (
                <div
                  key={m.id}
                  className={`quickbar-msg quickbar-msg-${m.role}${
                    isStreaming && isLast && m.role === "assistant" ? " is-streaming" : ""
                  }`}
                >
                  {m.screenApp && (
                    <div className="quickbar-msg-screen-tag">
                      <QuickBarIcon name="screen" size={12} />
                      <span>Screen · {m.screenApp}</span>
                    </div>
                  )}

                  {m.images && m.images.length > 0 && (
                    <div className="quickbar-msg-imgs">
                      {m.images.map((src, i) => (
                        <img key={i} src={src} alt="Attached" />
                      ))}
                    </div>
                  )}

              {m.role === "assistant" && m.toolSteps && m.toolSteps.length > 0 && (
                <div className="quickbar-tools" data-tts-ignore="true">
                  {m.toolSteps.map((s) => (
                    <span key={s.stepId} className="quickbar-tool-pill">
                      {s.status === "done" ? (
                        <QuickBarIcon name="check" size={13} />
                      ) : (
                        <QuickBarIcon name="loading" size={13} className="quickbar-icon-spin" />
                      )}
                      <span>{formatSafeToolBadgeLabel(s.label)}</span>
                    </span>
                  ))}
                </div>
              )}

              {m.role === "user" ? (
                <div className="quickbar-user-bubble">{m.content}</div>
              ) : (
                <>
                  {m.content ? (
                    <div className="quickbar-assistant-body">
                      <MarkdownMessage content={m.content} />
                    </div>
                  ) : isStreaming &&
                    isLast &&
                    !m.terminalConfirmation &&
                    !m.toolSteps?.some((s) => s.status !== "done") ? (
                    <div className="quickbar-thinking">
                      <TypingDots />
                    </div>
                  ) : null}
              
                  {m.terminalConfirmation && (
                    <TerminalConfirmationCard
                      compact
                      confirmation={m.terminalConfirmation}
                      onApprove={handleApproveConfirm}
                      onCancel={handleCancelConfirm}
                    />
                  )}
              
                  {m.locatedFiles && m.locatedFiles.length > 0 && (
                    <LocatedFilesBar compact files={m.locatedFiles} />
                  )}
                </>
              )}

                  {m.role === "assistant" && m.interrupted && (
                    <div className="reply-stopped-note">Stopped</div>
                  )}
                </div>
              );
            })}
            <div ref={scrollEndRef} />
          </div>
        )}

        {/* Footer Action Strip once a reply finishes */}
        {!voice.isCallActive && lastAssistant && !isStreaming && (
          <div className="quickbar-footer">
            <button
              type="button"
              className="quickbar-text-btn quickbar-with-icon"
              onClick={() => {
                if (voice.isSpeaking) {
                  void voice.stopSpeaking();
                } else {
                  void voice.speakMessageOnce(lastAssistant.content);
                }
              }}
            >
              <QuickBarIcon name={voice.isSpeaking ? "stop" : "speaker"} size={13} />
              <span>{voice.isSpeaking ? "Stop audio" : "Read aloud"}</span>
            </button>
            <button
              type="button"
              className="quickbar-text-btn quickbar-with-icon"
              onClick={() => {
                void navigator.clipboard.writeText(lastAssistant.content);
                setCopied(true);
                setTimeout(() => setCopied(false), 1400);
              }}
            >
              {copied ? (
                <>
                  <QuickBarIcon name="check" size={13} />
                  <span>Copied</span>
                </>
              ) : (
                "Copy reply"
              )}
            </button>
            <button
              type="button"
              className="quickbar-text-btn quickbar-with-icon"
              onClick={() => void handleOpenInFullWindow()}
              aria-label="Continue in full Local Desk window"
            >
              <span>Continue in Full Window</span>
              <QuickBarIcon name="open" size={13} />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
