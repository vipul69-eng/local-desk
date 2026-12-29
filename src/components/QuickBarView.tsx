import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow, LogicalSize } from "@tauri-apps/api/window";
import { useLocalVoice } from "../hooks/useLocalVoice";
import { useScreenActions } from "../hooks/useScreenActions";
import { isLikelyEchoOf, parseScreenIntent, screenReplies } from "../lib/screenActions";
import type {
  ChatStreamPayload,
  QuickBarShownPayload,
  ScreenAgentAction,
  ScreenAgentStep,
  ScreenCapturePayload,
  ScreenPermissions,
  ScreenTurnContext,
  StoredChatThread,
  ToolActivityPayload,
  UiChatMessage,
} from "../types";
import { ActivitySteps, TypingDots } from "./ActivitySteps";
import { MarkdownMessage } from "./MarkdownMessage";
import { SpeechSetupBanner } from "./SpeechSetupBanner";
import { VoiceLiveBar } from "./VoiceLiveBar";

const QUICK_WIDTH = 640;
const SEE_SCREEN_STORAGE_KEY = "local_desk_quickbar_see_screen";

type QuickBarIconName =
  | "screen"
  | "mic"
  | "speaker"
  | "speakerOff"
  | "refresh"
  | "globe"
  | "pin"
  | "open"
  | "close"
  | "send"
  | "stop"
  | "check"
  | "loading"
  | "chevronDown";

function QuickBarIcon({
  name,
  size = 16,
  className,
}: {
  name: QuickBarIconName;
  size?: number;
  className?: string;
}) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {name === "screen" && (
        <>
          <rect x="2.5" y="3.75" width="19" height="13.5" rx="2.2" />
          <path d="M8.5 20.25h7M12 17.25v3" />
          <path d="M8.2 10.5s1.6-2.4 3.8-2.4 3.8 2.4 3.8 2.4-1.6 2.4-3.8 2.4-3.8-2.4-3.8-2.4Z" />
          <circle cx="12" cy="10.5" r="1.1" fill="currentColor" />
        </>
      )}
      {name === "mic" && (
        <>
          <rect x="9" y="3" width="6" height="11" rx="3" />
          <path d="M5 11a7 7 0 0 0 14 0" />
          <path d="M12 18v3M8.5 21h7" />
        </>
      )}
      {name === "speaker" && (
        <>
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
          <path d="M15.5 8.5a5 5 0 0 1 0 7" />
          <path d="M18.8 5.8a9 9 0 0 1 0 12.4" />
        </>
      )}
      {name === "speakerOff" && (
        <>
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
          <path d="m22 9-6 6M16 9l6 6" />
        </>
      )}
      {name === "refresh" && (
        <>
          <path d="M20 11a8 8 0 1 0 2 5.3" />
          <path d="M20 4v7h-7" />
        </>
      )}
      {name === "globe" && (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M3 12h18" />
          <path d="M12 3a14.5 14.5 0 0 1 0 18 14.5 14.5 0 0 1 0-18" />
        </>
      )}
      {name === "pin" && (
        <>
          <path d="m16 3 5 5-4 1-4 4-1 4-5-5 4-1 4-4 1-4Z" />
          <path d="m2 22 7-7" />
        </>
      )}
      {name === "open" && (
        <>
          <path d="M14 3h7v7M10 14 21 3" />
          <path d="M19 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h6" />
        </>
      )}
      {name === "close" && <path d="m18 6-12 12M6 6l12 12" />}
      {name === "send" && (
        <>
          <path d="M12 19V5" />
          <path d="m6 11 6-6 6 6" />
        </>
      )}
      {name === "stop" && <rect x="7" y="7" width="10" height="10" rx="1.5" />}
      {name === "check" && <path d="m5 12 4 4L19 6" />}
      {name === "loading" && (
        <>
          <circle cx="12" cy="12" r="9" opacity="0.25" />
          <path d="M21 12a9 9 0 0 0-9-9" />
        </>
      )}
      {name === "chevronDown" && <path d="m6 9 6 6 6-6" />}
    </svg>
  );
}

function readInitialSeeScreen(): boolean {
  try {
    return localStorage.getItem(SEE_SCREEN_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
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

export function QuickBarView() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<UiChatMessage[]>([]);
  const [pendingImages, setPendingImages] = useState<{ id: string; dataUrl: string }[]>([]);
  const [allowOnline, setAllowOnline] = useState(true);
  const [seeScreen, setSeeScreen] = useState<boolean>(readInitialSeeScreen);
  const [screenCapture, setScreenCapture] = useState<ScreenCapturePayload | null>(null);
  const [screenDismissed, setScreenDismissed] = useState(false);
  const [isCapturingScreen, setIsCapturingScreen] = useState(false);
  const [permissionMissing, setPermissionMissing] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [showFullChat, setShowFullChat] = useState(false);
  const [copied, setCopied] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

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
  const ttsEnabledLatestRef = useRef(false);
  const prepareSpeechRef = useRef<(msgId?: string) => void>(() => {});
  const openingSettingsRef = useRef(false);
  /** A click can move focus to the other app; keep the bar (and its reply) visible until then. */
  const keepOpenUntilRef = useRef(0);
  /** The reply currently streaming answers a question about the screen. */
  const screenTurnReqRef = useRef<string | null>(null);
  /** The assistant pointed at or pressed something on screen while writing this reply. */
  const agentActedReqRef = useRef<string | null>(null);
  /** The assistant changed something on screen (click, typing, key, scroll, app) in this reply. */
  const agentClickedReqRef = useRef<string | null>(null);
  /** Whether the app is talking right now, and until when its echo could still arrive. */
  const appSpeakingRef = useRef(false);
  const appSpeechEchoUntilRef = useRef(0);

  const {
    handleUtterance: handleScreenUtterance,
    guideFromAssistantReply,
    applyAgentAction,
    clear: clearScreenActions,
  } = useScreenActions();
  const guideFromReplyRef = useRef(guideFromAssistantReply);
  guideFromReplyRef.current = guideFromAssistantReply;
  const applyAgentActionRef = useRef(applyAgentAction);
  applyAgentActionRef.current = applyAgentAction;
  const clearScreenActionsRef = useRef(clearScreenActions);
  clearScreenActionsRef.current = clearScreenActions;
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

  const applyFreshCapture = useCallback((captured: ScreenCapturePayload) => {
    screenCaptureRef.current = captured;
    lastCaptureAtRef.current = captured.capturedAtMs || Date.now();
    screenDismissedRef.current = false;
    setScreenDismissed(false);
    setScreenCapture(captured);
  }, []);

  const interruptActiveStream = useCallback(() => {
    const cancelledId = activeReqRef.current;
    activeReqRef.current = null;
    streamingRef.current = false;
    setIsStreaming(false);
    void invoke("stop_chat_stream").catch(() => {});

    if (cancelledId) {
      setMessages((prev) => {
        const cleaned = prev.filter(
          (m) => !(m.id === cancelledId && m.role === "assistant" && m.content.trim().length === 0)
        );
        messagesRef.current = cleaned;
        return cleaned;
      });
    }
  }, []);

  /** Adds a turn the app answered itself (a screen command), and reads the answer aloud. */
  const appendLocalExchange = useCallback((userText: string, replyText: string) => {
    const assistantId = crypto.randomUUID();
    prepareSpeechRef.current(assistantId);

    const prior = messagesRef.current.filter(
      (m) => m.content.trim().length > 0 || (m.images && m.images.length > 0)
    );
    const next: UiChatMessage[] = [
      ...prior,
      { id: crypto.randomUUID(), role: "user", content: userText, localAction: true },
      { id: assistantId, role: "assistant", content: replyText, localAction: true },
    ];
    messagesRef.current = next;
    setMessages(next);
    setErrorText(null);
  }, []);

  const submitPrompt = useCallback(
    async (rawPrompt: string, fromVoice: boolean) => {
      const trimmed = rawPrompt.trim();

      if (streamingRef.current) {
        if (!fromVoice) return;
        interruptActiveStream();
      }

      // What the app itself was saying aloud just now, if this came in through the microphone.
      // Words that match it are probably the app's own voice, and must not press anything.
      const appJustSpoke = appSpeakingRef.current || Date.now() < appSpeechEchoUntilRef.current;
      const recentlySpokenByApp =
        fromVoice && appJustSpoke
          ? [...messagesRef.current].reverse().find((m) => m.role === "assistant")?.content
          : undefined;

      // Follow-ups about what is already outlined ("click it", "yes", "the other one") and the
      // plainest requests ("click Export" with exactly one Export on screen) are carried out
      // right here, without waiting for the model. Everything else falls through to the
      // assistant below, which works out from the user's words what to click, type, scroll
      // or open.
      if (trimmed && pendingImagesRef.current.length === 0) {
        if (
          seeScreenRef.current &&
          !permissionMissingRef.current &&
          (fromVoice || !screenDismissedRef.current)
        ) {
          let handledLocally = false;
          if (parseScreenIntent(trimmed) !== null) {
            // Show "looking at your screen" while the screen is read, same as a normal capture.
            keepOpenUntilRef.current = Number.POSITIVE_INFINITY;
            setIsCapturingScreen(true);
            isCapturingScreenRef.current = true;
            try {
              const outcome = await handleScreenUtterance(trimmed, { recentlySpokenByApp });
              handledLocally = outcome.handled;
              if (outcome.handled) {
                setInput("");
                if (outcome.reply) appendLocalExchange(trimmed, outcome.reply);
              }
            } catch {
              handledLocally = false;
            } finally {
              keepOpenUntilRef.current = handledLocally ? Date.now() + 1500 : 0;
              setIsCapturingScreen(false);
              isCapturingScreenRef.current = false;
            }
          }
          if (handledLocally) return;
        } else if (!seeScreenRef.current) {
          const intent = parseScreenIntent(trimmed);
          const wantsClick =
            intent !== null &&
            (intent.kind === "click" || intent.kind === "click-pending") &&
            intent.saidClick;
          if (wantsClick) {
            setInput("");
            appendLocalExchange(trimmed, screenReplies.needsSeeScreen());
            return;
          }
        }
      }

      const wantsLiveScreen =
        seeScreenRef.current &&
        !permissionMissingRef.current &&
        (fromVoice || !screenDismissedRef.current);

      let activeScreen = wantsLiveScreen ? screenCaptureRef.current : null;

      // Always grab a fresh screen + high-res OCR snapshot on spoken turns and any turn >450ms
      // after initial hotkey capture, so navigating tabs in Safari or switching apps is reflected immediately.
      if (wantsLiveScreen) {
        const ageMs = activeScreen ? Date.now() - activeScreen.capturedAtMs : Infinity;
        if (fromVoice || !activeScreen || ageMs > 450) {
          setIsCapturingScreen(true);
          isCapturingScreenRef.current = true;
          try {
            const fresh = await invoke<ScreenCapturePayload>("capture_active_screen", {
              includeOcr: true,
            });
            activeScreen = fresh;
            applyFreshCapture(fresh);
          } catch (err) {
            const msg = String(err);
            if (msg.toLowerCase().includes("permission")) {
              setPermissionMissing(true);
              permissionMissingRef.current = true;
              activeScreen = null;
              setScreenCapture(null);
              screenCaptureRef.current = null;
            }
          } finally {
            setIsCapturingScreen(false);
            isCapturingScreenRef.current = false;
          }
        }
      }

      const imgsSnapshot = pendingImagesRef.current;
      if (!trimmed && imgsSnapshot.length === 0 && !activeScreen) {
        return;
      }

      setErrorText(null);

      const isScreenTurn = Boolean(activeScreen);
      const promptText =
        trimmed ||
        (isScreenTurn
          ? "Explain what is currently on my screen."
          : "Analyze the attached image(s).");

      const currentTurnImages =
        isScreenTurn && activeScreen
          ? [activeScreen.imageDataUrl]
          : imgsSnapshot.map((img) => img.dataUrl);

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
        images: !isScreenTurn && currentTurnImages.length > 0 ? currentTurnImages : undefined,
        screenApp: screenBadgeLabel,
      };
      const assistantId = crypto.randomUUID();
      const assistantPlaceholder: UiChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        toolSteps: [],
      };

      prepareSpeechRef.current(assistantId);
      screenTurnReqRef.current = isScreenTurn ? assistantId : null;
      agentActedReqRef.current = null;
      agentClickedReqRef.current = null;

      // In a turn about the screen the assistant gets tools to operate it: click, type, press
      // keys, scroll, switch apps.
      // Not when the "request" sounds like the app's own voice picked up by the microphone.
      const soundsLikeAppEcho = recentlySpokenByApp
        ? isLikelyEchoOf(trimmed, recentlySpokenByApp)
        : false;
      const allowScreenActions = isScreenTurn && !soundsLikeAppEcho;

      const prior = messagesRef.current
        .filter((m) => m.content.trim().length > 0 || (m.images && m.images.length > 0))
        .map((m) => (isScreenTurn ? { ...m, images: undefined } : m));

      const historyForApi = [
        // Turns the app answered itself are not the model's words; keeping them out stops the
        // model from imitating them ("Done, … is clicked") instead of using its click tool.
        ...prior.filter((m) => !m.localAction).map(({ role, content, images, screenApp }) => ({
          role,
          content:
            isScreenTurn && role === "user" && screenApp
              ? `[Earlier screen: ${screenApp}] ${content}`
              : content,
          images: isScreenTurn ? [] : images ?? [],
        })),
        {
          role: "user" as const,
          content: promptText,
          images: currentTurnImages,
        },
      ];

      setInput("");
      setPendingImages([]);
      activeReqRef.current = assistantId;
      streamingRef.current = true;
      const nextMsgs = [...prior, userMsg, assistantPlaceholder];
      messagesRef.current = nextMsgs;
      setMessages(nextMsgs);
      setIsStreaming(true);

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
          language: "English",
          userName: storedUserName || null,
          screenContext,
          voiceMode: fromVoice || ttsEnabledLatestRef.current,
          allowScreenActions,
        });
      } catch (err) {
        if (activeReqRef.current === assistantId) {
          activeReqRef.current = null;
          streamingRef.current = false;
          setIsStreaming(false);
        }
        setErrorText(String(err));
      }
    },
    [appendLocalExchange, applyFreshCapture, handleScreenUtterance, interruptActiveStream]
  );

  const lastMsg = messages.length > 0 ? messages[messages.length - 1] : null;
  const hasStreamingText = Boolean(
    isStreaming && lastMsg?.role === "assistant" && lastMsg.content.length > 0
  );
  const activeToolLabel =
    isStreaming && lastMsg?.role === "assistant"
      ? lastMsg.toolSteps?.find((s) => s.status === "running")?.label ?? null
      : null;

  const voice = useLocalVoice({
    windowLabel: "quick-bar",
    languageName: "English",
    isStreaming,
    isCapturingScreen,
    hasStreamingText,
    onFinalTranscript: (transcript) => {
      void submitPrompt(transcript, true);
    },
    onInterruptStream: interruptActiveStream,
  });

  ttsEnabledLatestRef.current = voice.ttsEnabled || voice.isCallActive;
  prepareSpeechRef.current = voice.prepareTurnForSpeech;

  const voiceActiveRef = useRef(false);
  voiceActiveRef.current = voice.isCallActive || voice.isListening || voice.isSpeaking;

  // Remember when the app last spoke: for a few seconds afterwards the microphone may still
  // deliver its echo, and that must never be taken as a command to click.
  if (voice.isSpeaking) {
    appSpeakingRef.current = true;
  } else if (appSpeakingRef.current) {
    appSpeakingRef.current = false;
    appSpeechEchoUntilRef.current = Date.now() + 4000;
  }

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
        setIsCapturingScreen(false);
        isCapturingScreenRef.current = false;
      }
    },
    [applyFreshCapture]
  );

  useEffect(() => {
    document.documentElement.classList.add("quickbar-transparent");
    document.body.classList.add("quickbar-transparent");

    invoke("set_quick_bar_see_screen", { enabled: seeScreenRef.current }).catch(() => {});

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

    let targetHeight = 124;
    if (voice.isCallActive) {
      targetHeight = 545;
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
      .setSize(new LogicalSize(QUICK_WIDTH, targetHeight))
      .catch(() => {});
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
    if (messages.length > 0) {
      scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, showFullChat]);

  // Stream completed clauses into TTS during active turns
  useEffect(() => {
    if ((!voice.ttsEnabled && !voice.isCallActive) || messages.length === 0) return;
    const last = messages[messages.length - 1];
    if (last.role === "assistant" && last.content) {
      voice.feedAssistantStream(last.content, !isStreaming, last.id);
    }
  }, [messages, isStreaming, voice.ttsEnabled, voice.isCallActive, voice.feedAssistantStream]);

  useEffect(() => {
    let disposed = false;
    let focusRefreshTimer: ReturnType<typeof setTimeout> | null = null;
    let blurHideTimer: ReturnType<typeof setTimeout> | null = null;
    const unsubs: Array<() => void> = [];

    // Keep Quick Bar open while Live Voice Chat is active so you can navigate other apps!
    const mayAutoHide = () =>
      !pinnedRef.current &&
      !streamingRef.current &&
      !voiceActiveRef.current &&
      !openingSettingsRef.current;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        clearScreenActionsRef.current();
        void voice.endCall();
        if (streamingRef.current) {
          void invoke("stop_chat_stream");
        }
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
        if (Date.now() < keepOpenUntilRef.current) {
          // Focus left because the app just clicked something for the user. Leave the reply up
          // for a moment, then tidy away if they have not come back to the bar.
          if (blurHideTimer) clearTimeout(blurHideTimer);
          blurHideTimer = setTimeout(() => {
            blurHideTimer = null;
            if (!disposed && !document.hasFocus() && mayAutoHide()) {
              clearScreenActionsRef.current();
              void invoke("hide_quick_bar");
            }
          }, 4500);
          return;
        }

        if (!focused && mayAutoHide()) {
          clearScreenActionsRef.current();
          void invoke("hide_quick_bar");
        }
      });
      if (disposed) return unFocus();
      unsubs.push(unFocus);

      const unTool = await listen<ToolActivityPayload>("chat-tool-activity", (e) => {
        if (disposed) return;
        const { request_id, step_id, label, status } = e.payload;
        if (activeReqRef.current !== request_id) return;

        setMessages((prev) => {
          const next = prev.map((m) => {
            if (m.id !== request_id) return m;
            const steps = m.toolSteps ?? [];
            const exists = steps.some((s) => s.stepId === step_id);
            const updated = exists
              ? steps.map((s) => (s.stepId === step_id ? { stepId: step_id, label, status } : s))
              : [...steps, { stepId: step_id, label, status }];
            return { ...m, toolSteps: updated };
          });
          messagesRef.current = next;
          return next;
        });
      });
      if (disposed) return unTool();
      unsubs.push(unTool);

      // The assistant pointed at or pressed something on screen with its tools.
      const unAgent = await listen<ScreenAgentAction>("screen-agent-action", (e) => {
        if (disposed) return;
        const action = e.payload;
        if (activeReqRef.current !== action.requestId || !seeScreenRef.current) {
          // It belongs to a reply the user has since stopped. Take down the outline that was
          // put up for the click; there is nothing to show for it any more.
          if (action.kind === "clicked" || action.kind === "failed") {
            void invoke("clear_overlay").catch(() => {});
          }
          return;
        }
        agentActedReqRef.current = action.requestId;
        if (action.kind === "clicked") agentClickedReqRef.current = action.requestId;
        void applyAgentActionRef.current(action);
      });
      if (disposed) return unAgent();
      unsubs.push(unAgent);

      // The assistant typed, pressed a key, scrolled or opened an app.
      const unStep = await listen<ScreenAgentStep>("screen-agent-step", (e) => {
        if (disposed) return;
        const step = e.payload;
        if (activeReqRef.current !== step.requestId) return;
        agentActedReqRef.current = step.requestId;
        if (step.kind === "confirm") {
          // It is asking about a key press. An older outline must not turn the user's "yes"
          // into a click on something else; the answer goes back to the assistant.
          clearScreenActionsRef.current();
        } else {
          agentClickedReqRef.current = step.requestId;
        }
      });
      if (disposed) return unStep();
      unsubs.push(unStep);

      const unStream = await listen<ChatStreamPayload>("chat-stream", (e) => {
        if (disposed) return;
        const { request_id, delta, done, error } = e.payload;
        if (activeReqRef.current !== request_id) return;

        if (delta) {
          setMessages((prev) => {
            const next = prev.map((m) =>
              m.id === request_id ? { ...m, content: m.content + delta } : m
            );
            messagesRef.current = next;
            return next;
          });
        }
        if (error) setErrorText(error);
        if (done) {
          activeReqRef.current = null;
          streamingRef.current = false;
          setIsStreaming(false);

          const wasScreenTurn = screenTurnReqRef.current === request_id;
          if (wasScreenTurn) screenTurnReqRef.current = null;
          const agentActed = agentActedReqRef.current === request_id;
          if (agentActed) agentActedReqRef.current = null;
          const agentClicked = agentClickedReqRef.current === request_id;
          if (agentClicked) agentClickedReqRef.current = null;

          if (agentClicked) {
            // The click may have moved focus to the other app, which normally hides the bar.
            // Leave the reply up for a while, then tidy away if the user has not come back.
            if (blurHideTimer) clearTimeout(blurHideTimer);
            blurHideTimer = setTimeout(() => {
              blurHideTimer = null;
              if (!disposed && !document.hasFocus() && mayAutoHide()) {
                clearScreenActionsRef.current();
                void invoke("hide_quick_bar");
              }
            }, 8000);
          }

          // The assistant explained something on screen in words only: point at the first
          // control it named, if that control is really there. This only highlights; it never
          // clicks. Skipped when the assistant already pointed at or pressed something itself.
          if (!error && wasScreenTurn && !agentActed && seeScreenRef.current) {
            setTimeout(() => {
              if (disposed || streamingRef.current || !seeScreenRef.current) return;
              const reply = messagesRef.current.find((m) => m.id === request_id)?.content ?? "";
              if (reply.trim()) void guideFromReplyRef.current(reply);
            }, 80);
          }
        }
      });
      if (disposed) return unStream();
      unsubs.push(unStream);
    }

    void wireEvents();
    return () => {
      disposed = true;
      if (focusRefreshTimer) clearTimeout(focusRefreshTimer);
      if (blurHideTimer) clearTimeout(blurHideTimer);
      window.removeEventListener("keydown", onKeyDown);
      unsubs.forEach((fn) => fn());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [applyFreshCapture, refreshScreenCapture]);

  async function handleToggleSeeScreen() {
    const next = !seeScreen;
    setSeeScreen(next);
    seeScreenRef.current = next;
    screenDismissedRef.current = false;
    setScreenDismissed(false);

    try {
      localStorage.setItem(SEE_SCREEN_STORAGE_KEY, next ? "1" : "0");
    } catch {
      // Ignore storage write errors
    }
    void invoke("set_quick_bar_see_screen", { enabled: next }).catch(() => {});

    if (!next) {
      clearScreenActions();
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
    clearScreenActions();
    await voice.endCall();

    const nonEmpty = messagesRef.current.filter((m) => m.content.trim().length > 0);
    if (nonEmpty.length === 0) {
      await invoke("open_main_window", { threadId: null });
      return;
    }

    const threadId = threadIdRef.current;
    const firstUser = nonEmpty.find((m) => m.role === "user")?.content ?? "Quick Chat";
    const title = stripBase64DataUrls(firstUser).slice(0, 48) || "Quick Chat";

    const diskSafeMessages: UiChatMessage[] = nonEmpty.map((m) => ({
      id: m.id,
      role: m.role,
      content: stripBase64DataUrls(m.content),
      ...(m.attachments && m.attachments.length > 0 ? { attachments: m.attachments } : {}),
      ...(m.toolSteps && m.toolSteps.length > 0 ? { toolSteps: m.toolSteps } : {}),
    }));

    const payload: StoredChatThread = {
      id: threadId,
      title,
      createdAt: createdAtRef.current,
      updatedAt: Date.now(),
      messages: diskSafeMessages,
    };

    try {
      await invoke("save_chat_thread", { thread: payload });
    } catch {
      // Proceed to main window even if save fails
    }

    threadIdRef.current = crypto.randomUUID();
    createdAtRef.current = Date.now();
    messagesRef.current = [];
    setMessages([]);
    setShowFullChat(false);
    setPendingImages([]);
    setInput("");
    setErrorText(null);

    await invoke("open_main_window", { threadId });
  }

  function handleClear() {
    clearScreenActions();
    void voice.endCall();
    if (isStreaming) {
      interruptActiveStream();
    }
    threadIdRef.current = crypto.randomUUID();
    createdAtRef.current = Date.now();
    messagesRef.current = [];
    setMessages([]);
    setPendingImages([]);
    setErrorText(null);
    voice.setVoiceError(null);
    inputRef.current?.focus();
  }

  const activeScreenReady =
    seeScreen && !permissionMissing && !screenDismissed && Boolean(screenCapture);
  const canSend =
    !isStreaming &&
    !isCapturingScreen &&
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
    <div className="quickbar-shell">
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
                        void voice.stopSpeaking();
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
                    onClick={() => setAllowOnline((value) => !value)}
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
                clearScreenActions();
                void voice.endCall();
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
        {!voice.isCallActive && seeScreen && permissionMissing && (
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
            className={`quickbar-voice-flow quickbar-voice-flow-${voice.phase}`}
            aria-label="Live voice conversation"
          >
            <div className="quickbar-voice-orb-stage" aria-hidden="true">
              <div
                className="quickbar-voice-orb"
                style={
                  voice.phase === "listening"
                    ? { transform: `scale(${(1 + micIntensity * 0.16).toFixed(3)})` }
                    : undefined
                }
              />
            </div>
            <div className="quickbar-voice-state" role="status" aria-live="polite">
              {voiceModeLabel}
            </div>
            {voice.phase === "listening" && voice.liveTranscript.trim() && (
              <p className="quickbar-voice-transcript">{voice.liveTranscript}</p>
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
              void voice.stopSpeaking();
              if (isStreaming) interruptActiveStream();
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
                  ? `Ask about ${screenCapture.frontmostApp}, or tell me what to do there`
                  : "Ask Local Desk, tap the mic for live voice, or paste a screenshot..."
              }
              value={input}
              autoFocus
              onChange={(e) => setInput(e.target.value)}
              onPaste={(e) => void handlePaste(e)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void submitPrompt(input, false);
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

            {isStreaming ? (
              <button
                type="button"
                className="quickbar-send-btn"
                onClick={() => {
                  void voice.stopSpeaking();
                  interruptActiveStream();
                }}
                title="Stop"
                aria-label="Stop response"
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
              <div className="quickbar-error">{errorText || voice.voiceError}</div>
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
                    <ActivitySteps steps={m.toolSteps} active={isStreaming && isLast} />
                  )}

                  {m.role === "user" ? (
                    <div className="quickbar-user-bubble">{m.content}</div>
                  ) : m.content ? (
                    <div className="quickbar-assistant-body">
                      <MarkdownMessage content={m.content} />
                    </div>
                  ) : isStreaming && isLast && !m.toolSteps?.some((s) => s.status !== "done") ? (
                    <div className="quickbar-thinking">
                      <TypingDots />
                    </div>
                  ) : null}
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
