import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow, LogicalSize } from "@tauri-apps/api/window";
import type {
  ChatStreamPayload,
  StoredChatThread,
  ToolActivityPayload,
  UiChatMessage,
} from "../types";
import { MarkdownMessage } from "./MarkdownMessage";

const QUICK_WIDTH = 640;

type QuickBarIconName = "pin" | "open" | "close" | "send" | "stop" | "check" | "loading";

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
  const [isStreaming, setIsStreaming] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [hotkeyLabel, setHotkeyLabel] = useState("⌥ Space");
  const [copied, setCopied] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  const threadIdRef = useRef<string>(crypto.randomUUID());
  const createdAtRef = useRef<number>(Date.now());
  const activeReqRef = useRef<string | null>(null);
  const messagesRef = useRef<UiChatMessage[]>([]);
  const pinnedRef = useRef(false);
  const streamingRef = useRef(false);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  pinnedRef.current = pinned;
  streamingRef.current = isStreaming;

  // Transparent background only for the floating quick-bar window
  useEffect(() => {
    document.documentElement.classList.add("quickbar-transparent");
    document.body.classList.add("quickbar-transparent");
    invoke<string>("get_hotkey_label")
      .then(setHotkeyLabel)
      .catch(() => {});

    return () => {
      document.documentElement.classList.remove("quickbar-transparent");
      document.body.classList.remove("quickbar-transparent");
    };
  }, []);

  // Auto-size the OS window to fit compact bar vs. expanded answer card
  useEffect(() => {
    const hasConversation = messages.length > 0 || Boolean(errorText);
    const hasImages = pendingImages.length > 0;
    const targetHeight = hasConversation ? 480 : hasImages ? 186 : 124;

    getCurrentWindow()
      .setSize(new LogicalSize(QUICK_WIDTH, targetHeight))
      .catch(() => {});
  }, [messages.length, pendingImages.length, errorText]);

  useEffect(() => {
    if (messages.length > 0) {
      scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages]);

  // Focus input on hotkey show, auto-hide on Esc or blur (unless pinned/streaming)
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
      const unShown = await listen("quick-bar-shown", () => {
        if (disposed) return;
        setTimeout(() => inputRef.current?.focus(), 30);
      });
      if (disposed) return unShown();
      unsubs.push(unShown);

      const unFocus = await getCurrentWindow().onFocusChanged(({ payload: focused }) => {
        if (disposed) return;
        if (!focused && !pinnedRef.current && !streamingRef.current) {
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
  }, []);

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

  async function handleSend() {
    const trimmed = input.trim();
    if ((!trimmed && pendingImages.length === 0) || isStreaming) return;

    setErrorText(null);
    const imagesToSend = pendingImages.map((img) => img.dataUrl);
    const promptText = trimmed || "Analyze the attached image(s).";

    const userMsg: UiChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: promptText,
      images: imagesToSend.length > 0 ? imagesToSend : undefined,
    };
    const assistantId = crypto.randomUUID();
    const assistantPlaceholder: UiChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      toolSteps: [],
    };

    const prior = messagesRef.current.filter(
      (m) => m.content.trim().length > 0 || (m.images && m.images.length > 0)
    );
    const historyForApi = [
      ...prior.map(({ role, content, images }) => ({
        role,
        content,
        images: images ?? [],
      })),
      { role: "user" as const, content: promptText, images: imagesToSend },
    ];

    setInput("");
    setPendingImages([]);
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
        allowOnlineTools: true,
        responseStyle: "quick",
        language: "English",
        userName: storedUserName || null,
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
    const title = firstUser.slice(0, 48);

    const payload: StoredChatThread = {
      id: threadId,
      title,
      createdAt: createdAtRef.current,
      updatedAt: Date.now(),
      messages: nonEmpty.map(({ images: _imgs, ...rest }) => rest),
    };

    try {
      await invoke("save_chat_thread", { thread: payload });
    } catch {
      // Proceed to main window even if save fails
    }

    // Reset quick bar for next invocation
    threadIdRef.current = crypto.randomUUID();
    createdAtRef.current = Date.now();
    messagesRef.current = [];
    setMessages([]);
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
    setPendingImages([]);
    setErrorText(null);
    inputRef.current?.focus();
  }

  const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant" && m.content);

  return (
    <div className="quickbar-shell">
      <div className="quickbar-card" ref={cardRef}>
        {/* Draggable Header Strip */}
        <div className="quickbar-header" data-tauri-drag-region>
          <div className="quickbar-brand" data-tauri-drag-region>
            <span className="quickbar-dot" />
            <span>Local Desk</span>
            <kbd className="quickbar-kbd">{hotkeyLabel}</kbd>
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
              <span>Full Window</span>
              <QuickBarIcon name="open" size={13} />
            </button>
            <button
              type="button"
              className="quickbar-icon-btn"
              onClick={() => void invoke("hide_quick_bar")}
              title="Hide (Esc)"
              aria-label="Hide quick bar"
            >
              <QuickBarIcon name="close" />
            </button>
          </div>
        </div>

        {/* Pasted Screenshot Previews */}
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
        <div className="quickbar-input-row">
          <textarea
            ref={inputRef}
            rows={1}
            className="quickbar-input"
            placeholder="Ask Local Desk anything or paste a screenshot (Esc to close)..."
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

          {isStreaming ? (
            <button
              type="button"
              className="quickbar-send-btn"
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
              className="quickbar-send-btn"
              disabled={!input.trim() && pendingImages.length === 0}
              onClick={() => void handleSend()}
              title="Send (Enter)"
              aria-label="Send message"
            >
              <QuickBarIcon name="send" size={15} />
            </button>
          )}
        </div>

        {/* Expandable Response Pane */}
        {(messages.length > 0 || errorText) && (
          <div className="quickbar-body">
            {errorText && <div className="quickbar-error">{errorText}</div>}

            {messages.map((m, idx) => {
              const isLast = idx === messages.length - 1;
              return (
                <div key={m.id} className={`quickbar-msg quickbar-msg-${m.role}`}>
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
                            <QuickBarIcon name="loading" size={13} className="quickbar-icon-spin" />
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
