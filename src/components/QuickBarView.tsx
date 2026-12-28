import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow, LogicalSize } from "@tauri-apps/api/window";
import type {
  ChatStreamPayload,
  QuickBarShownPayload,
  ScreenCapturePayload,
  ScreenPermissions,
  ScreenTurnContext,
  StoredChatThread,
  ToolActivityPayload,
  UiChatMessage,
} from "../types";
import { MarkdownMessage } from "./MarkdownMessage";

const QUICK_WIDTH = 640;
const SEE_SCREEN_STORAGE_KEY = "local_desk_quickbar_see_screen";
const SCREEN_CAPTURE_REFRESH_INTERVAL_MS = 3000;

type QuickBarIconName =
  | "screen"
  | "refresh"
  | "attach"
  | "globe"
  | "pin"
  | "open"
  | "close"
  | "send"
  | "stop"
  | "check"
  | "loading";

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
      {name === "refresh" && (
        <>
          <path d="M20 11a8 8 0 1 0 2 5.3" />
          <path d="M20 4v7h-7" />
        </>
      )}
      {name === "attach" && (
        <path d="M21.44 11.05l-8.49 8.49a5.5 5.5 0 0 1-7.78-7.78l9.19-9.19a3.5 3.5 0 0 1 4.95 4.95l-9.2 9.19a1.5 1.5 0 0 1-2.12-2.12l8.49-8.48" />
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
  const [isCapturingScreen, setIsCapturingScreen] = useState(false);
  const [permissionMissing, setPermissionMissing] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [showFullChat, setShowFullChat] = useState(false);
  const [copied, setCopied] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  const threadIdRef = useRef<string>(crypto.randomUUID());
  const createdAtRef = useRef<number>(Date.now());
  const activeReqRef = useRef<string | null>(null);
  const messagesRef = useRef<UiChatMessage[]>([]);
  const pinnedRef = useRef(false);
  const streamingRef = useRef(false);
  const seeScreenRef = useRef(seeScreen);
  const permissionMissingRef = useRef(permissionMissing);
  const openingSettingsRef = useRef(false);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const screenCaptureInFlightRef = useRef(false);
  const screenCaptureRef = useRef(screenCapture);

  pinnedRef.current = pinned;
  streamingRef.current = isStreaming;
  seeScreenRef.current = seeScreen;
  permissionMissingRef.current = permissionMissing;
  screenCaptureRef.current = screenCapture;

  const refreshScreenCapture = useCallback(async (
    promptPermission = false,
    background = false,
  ) => {
    if (screenCaptureInFlightRef.current) return;
    screenCaptureInFlightRef.current = true;
    const showLoading = !background || !screenCaptureRef.current;
    if (showLoading) setIsCapturingScreen(true);
    setErrorText(null);
    try {
      const perms = await invoke<ScreenPermissions>("check_screen_permissions", {
        prompt: promptPermission,
      });
      if (!perms.screenRecording) {
        setPermissionMissing(true);
        setScreenCapture(null);
        return;
      }

      setPermissionMissing(false);
      const captured = await invoke<ScreenCapturePayload>("capture_active_screen", {
        includeOcr: true,
      });
      setScreenCapture(captured);
    } catch (err) {
      const msg = String(err);
      if (msg.toLowerCase().includes("permission")) {
        setPermissionMissing(true);
        setScreenCapture(null);
      } else {
        setErrorText(msg);
      }
    } finally {
      screenCaptureInFlightRef.current = false;
      if (showLoading) setIsCapturingScreen(false);
    }
  }, []);

  useEffect(() => {
    if (!seeScreen || permissionMissing) return;

    const intervalId = window.setInterval(() => {
      if (!streamingRef.current) {
        void refreshScreenCapture(false, true);
      }
    }, SCREEN_CAPTURE_REFRESH_INTERVAL_MS);

    return () => window.clearInterval(intervalId);
  }, [seeScreen, permissionMissing, refreshScreenCapture]);

  // Transparent window class, theme sync, and initial See Screen sync with Rust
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

  // Auto-size the OS window to fit compact bar, screen preview pill, permission banner, or chat body
  useEffect(() => {
    const hasConversation = messages.length > 0 || Boolean(errorText);
    const hasImages = pendingImages.length > 0;
    const showPermBanner = seeScreen && permissionMissing;
    const showScreenBar = seeScreen && !permissionMissing;

    let targetHeight = 170;
    if (hasConversation) {
      targetHeight = 500;
    } else {
      if (showPermBanner) targetHeight += 72;
      if (showScreenBar) targetHeight += 52;
      if (hasImages) targetHeight += 64;
    }

    getCurrentWindow()
      .setSize(new LogicalSize(QUICK_WIDTH, targetHeight))
      .catch(() => {});
  }, [
    messages.length,
    pendingImages.length,
    errorText,
    seeScreen,
    permissionMissing,
    screenCapture,
    isCapturingScreen,
  ]);

  useEffect(() => {
    if (messages.length > 0) {
      scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages]);

  // Focus input & load pre-open screen capture on hotkey show; auto-hide on Esc or eligible blur
  useEffect(() => {
    let disposed = false;
    const unsubs: Array<() => void> = [];

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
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
            setScreenCapture(null);
          } else if (payload.capture) {
            setPermissionMissing(false);
            setScreenCapture(payload.capture);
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
          // If the user just returned from System Settings while See Screen is enabled, re-check permission
          if (seeScreenRef.current && permissionMissingRef.current) {
            void refreshScreenCapture(false);
          }
          return;
        }
        if (seeScreenRef.current) {
          window.setTimeout(() => {
            if (!disposed && seeScreenRef.current) {
              void refreshScreenCapture(false, true);
            }
          }, 250);
        }
        if (
          !focused &&
          !pinnedRef.current &&
          !seeScreenRef.current &&
          !streamingRef.current &&
          !openingSettingsRef.current
        ) {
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
          setIsStreaming(false);
        }
      });
      if (disposed) return unStream();
      unsubs.push(unStream);
    }

    void wireEvents();
    return () => {
      disposed = true;
      window.removeEventListener("keydown", onKeyDown);
      unsubs.forEach((fn) => fn());
    };
  }, [refreshScreenCapture]);

  async function handleToggleSeeScreen() {
    const next = !seeScreen;
    setSeeScreen(next);
    seeScreenRef.current = next;

    try {
      localStorage.setItem(SEE_SCREEN_STORAGE_KEY, next ? "1" : "0");
    } catch {
      // Ignore storage write errors
    }
    void invoke("set_quick_bar_see_screen", { enabled: next }).catch(() => {});

    if (!next) {
      setScreenCapture(null);
      setPermissionMissing(false);
      return;
    }

    await refreshScreenCapture(true);
    inputRef.current?.focus();
  }

  async function handleOpenPermissionSettings() {
    openingSettingsRef.current = true;
    try {
      // Trigger one OS registration check so Local Desk appears in macOS Screen Recording settings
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

  async function addPendingImages(files: File[]) {
    const newImages: { id: string; dataUrl: string }[] = [];
    for (const file of files) {
      const dataUrl = await resizeImageToDataUrl(file);
      if (dataUrl) {
        newImages.push({ id: crypto.randomUUID(), dataUrl });
      }
    }
    if (newImages.length > 0) {
      setPendingImages((prev) => [...prev, ...newImages].slice(-3));
    }
  }

  async function handleImageSelect(e: React.ChangeEvent<HTMLInputElement>) {
    const files = Array.from(e.currentTarget.files ?? []);
    e.currentTarget.value = "";
    await addPendingImages(files);
  }

  async function handlePaste(e: React.ClipboardEvent<HTMLTextAreaElement>) {
    const items = Array.from(e.clipboardData?.items ?? []);
    const imgFiles = items
      .filter((item) => item.type.startsWith("image/"))
      .map((item) => item.getAsFile())
      .filter((file): file is File => file !== null);
    if (imgFiles.length === 0) return;

    e.preventDefault();
    await addPendingImages(imgFiles);
  }

  async function handleSend() {
    const trimmed = input.trim();
    const activeScreen = seeScreen && !permissionMissing ? screenCapture : null;

    if (
      (!trimmed && pendingImages.length === 0 && !activeScreen) ||
      isStreaming ||
      isCapturingScreen
    ) {
      return;
    }

    setErrorText(null);

    const isScreenTurn = Boolean(activeScreen);
    const promptText =
      trimmed ||
      (isScreenTurn
        ? "Explain what is currently on my screen."
        : "Analyze the attached image(s).");

    // 1-screenshot sliding window: only send the latest screen JPEG on the current turn,
    // and strip any prior-turn images from both UI memory and API history.
    const currentTurnImages = isScreenTurn && activeScreen
      ? [activeScreen.imageDataUrl]
      : pendingImages.map((img) => img.dataUrl);

    const screenContext: ScreenTurnContext | null =
      isScreenTurn && activeScreen
        ? {
            frontmostApp: activeScreen.frontmostApp,
            ocrText: activeScreen.ocrText ?? null,
          }
        : null;

    const userMsg: UiChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: promptText,
      images: !isScreenTurn && currentTurnImages.length > 0 ? currentTurnImages : undefined,
      screenApp: isScreenTurn && activeScreen ? activeScreen.frontmostApp : undefined,
    };
    const assistantId = crypto.randomUUID();
    const assistantPlaceholder: UiChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      toolSteps: [],
    };

    const prior = messagesRef.current
      .filter((m) => m.content.trim().length > 0 || (m.images && m.images.length > 0))
      .map((m) => (isScreenTurn ? { ...m, images: undefined } : m));

    const historyForApi = [
      ...prior.map(({ role, content, images }) => ({
        role,
        content,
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
    setShowFullChat(false);
    activeReqRef.current = assistantId;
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
        allowOnlineTools: allowOnline,
        responseStyle: "quick",
        language: "English",
        userName: storedUserName || null,
        screenContext,
      });
    } catch (err) {
      activeReqRef.current = null;
      setIsStreaming(false);
      setErrorText(String(err));
    }
  }

  async function handleOpenInFullWindow() {
    const nonEmpty = messagesRef.current.filter((m) => m.content.trim().length > 0);
    if (nonEmpty.length === 0) {
      await invoke("open_main_window", { threadId: null });
      return;
    }

    const threadId = threadIdRef.current;
    const firstUser = nonEmpty.find((m) => m.role === "user")?.content ?? "Quick Chat";
    const title = stripBase64DataUrls(firstUser).slice(0, 48) || "Quick Chat";

    // Explicitly pick non-image fields so screen capture Base64 strings never touch disk JSON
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
    if (isStreaming) {
      activeReqRef.current = null;
      void invoke("stop_chat_stream");
      setIsStreaming(false);
    }
    threadIdRef.current = crypto.randomUUID();
    createdAtRef.current = Date.now();
    messagesRef.current = [];
    setMessages([]);
    setShowFullChat(false);
    setPendingImages([]);
    setErrorText(null);
    inputRef.current?.focus();
  }

  const activeScreenReady = seeScreen && !permissionMissing && Boolean(screenCapture);
  const canSend =
    !isStreaming &&
    !isCapturingScreen &&
    (input.trim().length > 0 || pendingImages.length > 0 || activeScreenReady);

  const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant" && m.content);
  const visibleMessages = showFullChat ? messages : messages.slice(-2);

  return (
    <div className="quickbar-shell">
      <div className="quickbar-card" ref={cardRef}>
        {/* Draggable Header Strip */}
        <div className="quickbar-header" data-tauri-drag-region>
          <div className="quickbar-brand" data-tauri-drag-region>
            <span className="quickbar-dot"></span>
            <span>Local Desk</span>
          </div>

          <div className="quickbar-actions">
            <button
              type="button"
              className={`quickbar-icon-btn ${pinned ? "active" : ""}`}
              onClick={() => setPinned((v) => !v)}
              title={pinned ? "Pinned (stays open on blur)" : "Pin floating bar"}
              aria-label={pinned ? "Unpin quick bar" : "Pin quick bar"}
              aria-pressed={pinned}
            >
              <QuickBarIcon name="pin" />
            </button>

            {messages.length > 0 && (
              <button
                type="button"
                className="quickbar-text-btn"
                onClick={handleClear}
                title="Start a fresh quick prompt"
              >
                New
              </button>
            )}

            <button
              type="button"
              className="quickbar-text-btn quickbar-with-icon"
              onClick={() => void handleOpenInFullWindow()}
              title="Continue in full Local Desk window"
              aria-label="Continue in full Local Desk window"
            >
              <QuickBarIcon name="open" size={13} />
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
                onClick={() => void handleOpenPermissionSettings()}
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

        {/* Compact Removable Screen Preview Pill */}
        {seeScreen && !permissionMissing && (
          <div className="quickbar-screen-row">
            {isCapturingScreen && !screenCapture ? (
              <div className="quickbar-screen-pill">
                <QuickBarIcon name="loading" size={13} className="quickbar-icon-spin" />
                <span className="quickbar-screen-app">Capturing active screen...</span>
              </div>
            ) : screenCapture ? (
              <div className="quickbar-screen-pill">
                <img
                  src={screenCapture.imageDataUrl}
                  alt={`Active screen: ${screenCapture.frontmostApp}`}
                  className="quickbar-screen-thumb"
                />
                <span className="quickbar-screen-app" title={screenCapture.frontmostApp}>
                  Screen · <strong>{screenCapture.frontmostApp}</strong>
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
                  onClick={() => setScreenCapture(null)}
                  title="Remove screen capture from this prompt"
                  aria-label="Remove screen capture"
                >
                  <QuickBarIcon name="close" size={12} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="quickbar-screen-recapture"
                onClick={() => void refreshScreenCapture(false)}
              >
                <QuickBarIcon name="refresh" size={12} />
                <span>Capture active screen</span>
              </button>
            )}
          </div>
        )}

        {/* Pasted Clipboard Screenshot Previews */}
        {pendingImages.length > 0 && (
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

        {/* Quick Prompt Row */}
        <div className="quickbar-composer">
          <textarea
            ref={inputRef}
            rows={1}
            className="composer-input quickbar-composer-input"
            placeholder={
              activeScreenReady && screenCapture
                ? `Ask about ${screenCapture.frontmostApp} on your screen (Esc to close)...`
                : "Ask Local Desk anything or paste a screenshot (Esc to close)..."
            }
            value={input}
            autoFocus
            onChange={(e) => setInput(e.target.value)}
            onPaste={(e) => void handlePaste(e)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void handleSend();
              }
            }}
          />

          <div className="composer-toolbar">
            <div className="composer-tools-left">
              <button
                type="button"
                className={`circle-outline-btn quickbar-composer-toggle ${
                  seeScreen ? "is-active" : ""
                }`}
                onClick={() => void handleToggleSeeScreen()}
                title={
                  seeScreen
                    ? "See Screen: On (captures active screen locally)"
                    : "See Screen: Off (click to ask about your active screen)"
                }
                aria-label={seeScreen ? "Disable See Screen" : "Enable See Screen"}
                aria-pressed={seeScreen}
              >
                <QuickBarIcon name="screen" size={15} />
              </button>
              <button
                type="button"
                className={`circle-outline-btn quickbar-composer-toggle ${
                  allowOnline ? "globe-active" : ""
                }`}
                onClick={() => setAllowOnline((value) => !value)}
                title={
                  allowOnline
                    ? "Web search: On (click to work offline only)"
                    : "Web search: Off (click to enable live web lookups)"
                }
                aria-label={allowOnline ? "Disable web search" : "Enable web search"}
                aria-pressed={allowOnline}
              >
                <QuickBarIcon name="globe" size={15} />
              </button>
            </div>

            <div className="composer-tools-right">
              <input
                ref={imageInputRef}
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={(e) => void handleImageSelect(e)}
              />
              <button
                type="button"
                className="circle-soft-btn"
                onClick={() => imageInputRef.current?.click()}
                title="Attach image"
                aria-label="Attach image"
              >
                <QuickBarIcon name="attach" size={15} />
              </button>

              {isStreaming ? (
                <button
                  type="button"
                  className="circle-send-btn"
                  onClick={() => {
                    activeReqRef.current = null;
                    void invoke("stop_chat_stream");
                    setIsStreaming(false);
                  }}
                  title="Stop"
                  aria-label="Stop response"
                >
                  <QuickBarIcon name="stop" size={12} />
                </button>
              ) : (
                <button
                  type="button"
                  className="circle-send-btn"
                  disabled={!canSend}
                  onClick={() => void handleSend()}
                  title="Send (Enter)"
                  aria-label="Send message"
                >
                  <QuickBarIcon name="send" size={15} />
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Expandable Response Pane */}
        {(messages.length > 0 || errorText) && (
          <div className="quickbar-body">
            {errorText && <div className="quickbar-error">{errorText}</div>}

            {messages.length > 2 && (
              <button
                type="button"
                className="quickbar-text-btn quickbar-history-toggle"
                onClick={() => setShowFullChat((value) => !value)}
                aria-expanded={showFullChat}
              >
                {showFullChat ? "Show latest" : "Show full chat"}
              </button>
            )}

            {visibleMessages.map((m, idx) => {
              const isLast = idx === visibleMessages.length - 1;
              return (
                <div key={m.id} className={`quickbar-msg quickbar-msg-${m.role}`}>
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
                    <div className="quickbar-tools">
                      {m.toolSteps.map((s) => (
                        <span key={s.stepId} className="quickbar-tool-pill">
                          {s.status === "done" ? (
                            <QuickBarIcon name="check" size={13} />
                          ) : (
                            <QuickBarIcon
                              name="loading"
                              size={13}
                              className="quickbar-icon-spin"
                            />
                          )}
                          <span>{s.label}</span>
                        </span>
                      ))}
                    </div>
                  )}

                  {m.role === "user" ? (
                    <div className="quickbar-user-bubble">{m.content}</div>
                  ) : m.content ? (
                    <div className="quickbar-assistant-body">
                      <MarkdownMessage content={m.content} />
                    </div>
                  ) : isStreaming && isLast ? (
                    <div className="quickbar-thinking">Thinking locally...</div>
                  ) : null}
                </div>
              );
            })}
            <div ref={scrollEndRef} />
          </div>
        )}

        {/* Footer Action Strip once a reply finishes */}
        {lastAssistant && !isStreaming && (
          <div className="quickbar-footer">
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
