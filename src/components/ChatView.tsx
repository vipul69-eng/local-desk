import { useEffect, useMemo, useRef, useState } from "react";
import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { openPath } from "@tauri-apps/plugin-opener";
import { LANGUAGE_OPTIONS, type SendMessageOptions } from "../hooks/useLocalAi";
import { AttachmentIcon } from "./AttachmentIcon";
import { useLocalVoice } from "../hooks/useLocalVoice";
import { TypingDots } from "./ActivitySteps";
import { SpeechSetupBanner } from "./SpeechSetupBanner";
import { VoiceLiveBar } from "./VoiceLiveBar";
import type {
  AssistantModeId,
  ArchivedAttachment,
  AttachedFile,
  ChatThreadSummary,
  FriendlyError,
  IndexedDocument,
  LanguageOption,
  RagProgressPayload,
  ServerStatus,
  TimerUpdatePayload,
  UiChatMessage,
} from "../types";
import { ChatSidebar } from "./ChatSidebar";
import { LocatedFilesBar, TerminalConfirmationCard } from "./ActionCards";
import {formatSafeToolBadgeLabel} from '../lib/toolHygiene'
import { MarkdownMessage } from "./MarkdownMessage";
import { stripErrorCode } from "../lib/errorCodes";

interface PendingImage {
  id: string;
  name: string;
  dataUrl: string;
  docId?: string;
}

interface Props {
  theme: "light" | "dark";
  onToggleTheme: () => void;
  serverStatus: ServerStatus;
  allowOnlineTools: boolean;
  assistantMode: AssistantModeId;
  onSelectMode: (mode: AssistantModeId) => void;
  language: LanguageOption;
  onSelectLanguage: (lang: LanguageOption) => void;
  userName: string;
  onSaveUserName: (name: string) => void;
  threads: ChatThreadSummary[];
  activeThreadId: string;
  messages: UiChatMessage[];
  isStreaming: boolean;
  error: FriendlyError | null;
  timers: TimerUpdatePayload[];
  onSend: (
    text: string,
    attachments?: AttachedFile[],
    images?: string[],
    voiceMode?: boolean,
    opts?: SendMessageOptions
  ) => void;
  onStop: () => void;
  onNewChat: () => void;
  onSelectThread: (threadId: string) => void;
  onRenameThread: (threadId: string, title: string) => void;
  onDeleteThread: (threadId: string) => void;
  onReconnect: () => void;
  onToggleOnlineTools: () => void;
  onDismissTimer: (id: number) => void;
  onReportError: (summary: string, detail?: string) => void;
  onDismissError: () => void;
  onApproveTerminalConfirmation: any;
  onCancelTerminalConfirmation:any;
}

const ASSISTANT_MODES: Array<{ id: AssistantModeId; label: string; desc: string }> = [
  { id: "everyday", label: "Everyday", desc: "Balanced & natural for daily tasks" },
  { id: "quick", label: "Quick", desc: "Short, direct, scannable answers" },
  { id: "detailed", label: "Detailed", desc: "Deeper breakdowns & comparisons" },
  { id: "writing", label: "Writing", desc: "Polished tone for messages & drafts" },
];

const EXAMPLE_QUERIES = [
  "Explain quantum entanglement simply",
  "Generate a creative app name for task management",
  "Translate 'Better late than never' into Latin",
  "Write a short riddle with the answer 'time'",
];

function formatCountdown(secs: number): string {
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function isImageFile(file: File): boolean {
  if (file.type.startsWith("image/")) return true;
  return /\.(png|jpe?g|webp|heic|heif|tiff?|bmp)$/i.test(file.name);
}

function fileToBase64Native(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result ?? "");
      const commaIdx = dataUrl.indexOf(",");
      resolve(commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl);
    };
    reader.onerror = () => reject(reader.error ?? new Error("Failed reading file"));
    reader.readAsDataURL(file);
  });
}

async function resizeImageFileToDataUrl(file: File, maxDim = 1280): Promise<string | null> {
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
    // HEIC/TIFF may not decode on HTML canvas in some WebViews; native OS OCR still runs in Rust
    return null;
  }
}

function getContextualFollowUps(
  lastAssistant: UiChatMessage
): Array<{ label: string; prompt: string }> {
  const stepsText = (lastAssistant.toolSteps ?? []).map((s) => s.label.toLowerCase()).join(" ");
  const contentLen = lastAssistant.content.trim().length;

  if (stepsText.includes("shopping & task list") || stepsText.includes("saved list")) {
    return [
      {
        label: "Show my full shopping & task list grouped by aisle",
        prompt: "Show my current open shopping and task list grouped cleanly by store aisle.",
      },
      {
        label: "Suggest complementary items or smart swaps",
        prompt:
          "Based on what is currently on my shopping list, suggest a few complementary items or healthier/value swaps I might consider.",
      },
    ];
  }

  if (stepsText.includes("private notes") || stepsText.includes("saved notes")) {
    return [
      {
        label: "Show all my saved notes",
        prompt: "Show all of my saved personal notes.",
      },
    ];
  }

  if (stepsText.includes("weather")) {
    return [
      {
        label: "What should I wear or pack for this forecast?",
        prompt: "Based on that weather forecast, give me a practical outfit and packing suggestion.",
      },
    ];
  }

  if (contentLen >= 420) {
    return [
      {
        label: "Summarize into 3 short action bullets",
        prompt: "Summarize your previous answer into 3 short, easy-to-scan bullet points.",
      },
      {
        label: "Explain in simpler everyday words",
        prompt: "Rewrite the key idea from your previous answer in simpler everyday language.",
      },
    ];
  }

  return [];
}

export function ChatView({
  theme,
  onToggleTheme,
  serverStatus,
  allowOnlineTools,
  assistantMode,
  onSelectMode,
  language,
  onSelectLanguage,
  userName,
  onSaveUserName,
  threads,
  activeThreadId,
  messages,
  isStreaming,
  error,
  timers,
  onSend,
  onStop,
  onNewChat,
  onSelectThread,
  onRenameThread,
  onDeleteThread,
  onReconnect,
  onToggleOnlineTools,
  onDismissTimer,
  onReportError,
  onDismissError,
  onCancelTerminalConfirmation,
  onApproveTerminalConfirmation
}: Props) {
  const [input, setInput] = useState("");
  const [sidebarExpanded, setSidebarExpanded] = useState(true);
  const [modeMenuOpen, setModeMenuOpen] = useState(false);
  const [langMenuOpen, setLangMenuOpen] = useState(false);
  const [profileModalOpen, setProfileModalOpen] = useState(false);
  const [draftName, setDraftName] = useState(userName);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showTechDetail, setShowTechDetail] = useState(false);
  const [attachmentLibraryOpen, setAttachmentLibraryOpen] = useState(false);
  const [archivedAttachments, setArchivedAttachments] = useState<ArchivedAttachment[]>([]);
  const [attachmentError, setAttachmentError] = useState<string | null>(null);
  const [previewImage, setPreviewImage] = useState<string | null>(null);

  const [indexedDocs, setIndexedDocs] = useState<IndexedDocument[]>([]);
  const [indexingStatus, setIndexingStatus] = useState<string | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [isPreparingAttachments, setIsPreparingAttachments] = useState(false);
  const [pendingImages, setPendingImages] = useState<PendingImage[]>([]);

  const activeThreadIdRef = useRef(activeThreadId);
  const isIngestingRef = useRef(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const promptHistoryIndexRef = useRef<number | null>(null);
  const promptDraftRef = useRef("");

  const pendingImagesRef = useRef<PendingImage[]>([]);
  pendingImagesRef.current = pendingImages;

  const promptHistory = useMemo(
    () =>
      messages
        .filter((message) => message.role === "user" && message.content.trim().length > 0)
        .map((message) => message.content),
    [messages]
  );

const lastMessage = messages.length > 0 ? messages[messages.length - 1] : null;
  const hasStreamingText = Boolean(
    isStreaming && lastMessage?.role === "assistant" && lastMessage.content.length > 0
  );
const rawToolLabel =
  isStreaming && lastMessage?.role === "assistant"
    ? lastMessage.toolSteps?.find((s) => s.status === "running")?.label ?? null
    : null;
const activeToolLabel = rawToolLabel ? formatSafeToolBadgeLabel(rawToolLabel) : null;

  const voice = useLocalVoice({
    windowLabel: "main",
    languageName: language.name,
    isStreaming,
    hasStreamingText,
    onFinalTranscript: (transcript) => {
      if (isPreparingAttachments) return;
      const imgs = pendingImagesRef.current.map((img) => img.dataUrl);
      // Speech is bound to this exact reply before it starts, so text still arriving for an
      // earlier reply can never be read out as the answer to this question.
      const assistantId = crypto.randomUUID();
      voice.prepareTurnForSpeech(assistantId);
      promptHistoryIndexRef.current = null;
      promptDraftRef.current = "";
      onSend(transcript, undefined, imgs.length > 0 ? imgs : undefined, true, {
        assistantId,
        fromVoice: true,
      });
      setInput("");
      setPendingImages([]);
    },
    onInterruptStream: onStop,
  });

  useEffect(() => {
    if ((!voice.ttsEnabled && !voice.isCallActive) || messages.length === 0) return;
    const last = messages[messages.length - 1];
    // A reply that was cut off (Stop, an error, leaving the conversation) is never read on to
    // its end: the rest of it would play after the user moved on.
    if (last.role === "assistant" && last.content && !last.interrupted) {
      voice.feedAssistantStream(last.content, !isStreaming, last.id);
    }
  }, [
    messages,
    isStreaming,
    voice.ttsEnabled,
    voice.isCallActive,
    voice.feedAssistantStream,
  ]);

  // The quick bar can open a conversation here. The reply in flight is stopped by useLocalAi;
  // its speech is silenced at the same moment, so it does not carry on into the new one.
  const abandonSpeechTurn = voice.abandonTurn;
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | null = null;
    listen<string>("open-thread-in-main", () => {
      if (!disposed) abandonSpeechTurn();
    }).then((fn) => {
      if (disposed) fn();
      else unlisten = fn;
    });
    return () => {
      disposed = true;
      if (unlisten) unlisten();
    };
  }, [abandonSpeechTurn]);

  const isHome = messages.length === 0;
  const activeModeObj =
    ASSISTANT_MODES.find((m) => m.id === assistantMode) ?? ASSISTANT_MODES[0];
  const statusText =
    serverStatus === "ready"
      ? "Assistant ready locally"
      : serverStatus === "starting"
      ? "Warming up..."
      : serverStatus === "sleeping"
      ? "Resting to save battery"
      : serverStatus === "error"
      ? "Couldn't reach the assistant. Use Reconnect."
      : "Assistant isn't running";

  async function refreshAttachments(threadId: string) {
    const [documents, attachments] = await Promise.all([
      invoke<IndexedDocument[]>("list_thread_documents", { threadId }),
      invoke<ArchivedAttachment[]>("list_thread_attachments", { threadId }),
    ]);
    if (activeThreadIdRef.current === threadId) {
      setIndexedDocs(documents);
      setArchivedAttachments(attachments);
      setAttachmentError(null);
    }
  }

  // Sync indexed documents and reset pending image thumbnails when switching chats
  useEffect(() => {
    activeThreadIdRef.current = activeThreadId;
    promptHistoryIndexRef.current = null;
    promptDraftRef.current = "";
    setPendingImages([]);
    setIndexingStatus(null);
    setIndexedDocs([]);
    setArchivedAttachments([]);
    setAttachmentError(null);
    void refreshAttachments(activeThreadId).catch((err) => {
      setAttachmentError(String(err));
    });
  }, [activeThreadId]);

  // Listen for file-processing progress and native desktop drag-and-drop.
  useEffect(() => {
    let disposed = false;
    let unlistenProgressFn: (() => void) | null = null;
    let unlistenDropFn: (() => void) | null = null;

    const preventBrowserFileNav = (ev: DragEvent) => {
      ev.preventDefault();
    };
    window.addEventListener("dragover", preventBrowserFileNav);
    window.addEventListener("drop", preventBrowserFileNav);

    listen<RagProgressPayload>("rag-index-progress", (e) => {
      if (disposed) return;
      const p = e.payload;
      if (p.threadId !== activeThreadIdRef.current) return;

      if (p.stage === "parsing") {
        setIndexingStatus(
          p.totalChunks > 0
            ? `Reading ${p.fileName} — page ${p.completedChunks} of ${p.totalChunks}...`
            : `Reading ${p.fileName}...`
        );
      } else if (p.stage === "ocr") {
        setIndexingStatus(
          `Reading ${p.fileName} — page ${p.completedChunks} of ${p.totalChunks}...`
        );
      } else if (p.stage === "embedding") {
        const pct =
          p.totalChunks > 0 ? Math.round((p.completedChunks / p.totalChunks) * 100) : 0;
        setIndexingStatus(`Getting ${p.fileName} ready... ${pct}%`);
      } else if (p.stage === "ready") {
        setIndexingStatus(null);
        void refreshAttachments(p.threadId).catch(() => {});
      } else if (p.stage === "error") {
        setIndexingStatus(`Couldn't add "${p.fileName}". Please check the file and try again.`);
      }
    }).then((fn) => {
      if (disposed) fn();
      else unlistenProgressFn = fn;
    });

    let unlistenAttachFn: (() => void) | null = null;
    listen<{ threadId: string }>("chat-attachments-changed", (e) => {
      if (disposed || e.payload.threadId !== activeThreadIdRef.current) return;
      void refreshAttachments(e.payload.threadId).catch(() => {});
    }).then((fn) => {
      if (disposed) fn();
      else unlistenAttachFn = fn;
    });

    getCurrentWebview()
      .onDragDropEvent(async (event) => {
        if (disposed) return;
        const kind = event.payload.type;

        if (kind === "enter" || kind === "over") {
          setIsDraggingFile(true);
          return;
        }
        if (kind === "leave") {
          setIsDraggingFile(false);
          return;
        }
        if (kind === "drop") {
          setIsDraggingFile(false);
          const paths = event.payload.paths ?? [];
          if (paths.length === 0 || isIngestingRef.current) return;

          isIngestingRef.current = true;
          setIsPreparingAttachments(true);
          const targetThread = activeThreadIdRef.current;
          try {
            await invoke<IndexedDocument[]>("ingest_document_paths", {
              threadId: targetThread,
              paths,
            });
            await refreshAttachments(targetThread);
          } catch (err) {
            setIndexingStatus(String(err));
            onReportError("Could not index dropped file.", String(err));
          } finally {
            isIngestingRef.current = false;
            setIsPreparingAttachments(false);
          }
        }
      })
      .then((fn) => {
        if (disposed) fn();
        else unlistenDropFn = fn;
      });

    return () => {
      disposed = true;
      window.removeEventListener("dragover", preventBrowserFileNav);
      window.removeEventListener("drop", preventBrowserFileNav);
      if (unlistenProgressFn) unlistenProgressFn();
      if (unlistenAttachFn) unlistenAttachFn();
      if (unlistenDropFn) unlistenDropFn();
    };
  }, [onReportError]);

  useEffect(() => {
    if (!isHome) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [isHome, messages]);

  useEffect(() => {
    function closeMenus() {
      setModeMenuOpen(false);
      setLangMenuOpen(false);
    }
    window.addEventListener("click", closeMenus);
    return () => window.removeEventListener("click", closeMenus);
  }, []);

  // Escape closes the topmost thing that is open: an image preview, then the profile or
  // attachments dialog, then a menu.
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      if (previewImage) setPreviewImage(null);
      else if (profileModalOpen) setProfileModalOpen(false);
      else if (attachmentLibraryOpen) setAttachmentLibraryOpen(false);
      else if (modeMenuOpen || langMenuOpen) {
        setModeMenuOpen(false);
        setLangMenuOpen(false);
      } else return;
      event.preventDefault();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [previewImage, profileModalOpen, attachmentLibraryOpen, modeMenuOpen, langMenuOpen]);

  async function attachImageFile(file: File): Promise<void> {
    const targetThread = activeThreadIdRef.current;

    // 1. Resize for fast local Gemma 4 Vision input (keep up to 4 images per message)
    const dataUrl = await resizeImageFileToDataUrl(file);
    let pendingImageId: string | undefined;
    if (dataUrl) {
      const id =
        typeof crypto !== "undefined" && "randomUUID" in crypto
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      pendingImageId = id;
      setPendingImages((prev) => [...prev.slice(-3), { id, name: file.name, dataUrl }]);
    }

    // 2. Run native OS OCR and save the extracted content for this chat.
    setIndexingStatus(`Reading ${file.name}...`);
    const bytesBase64 = await fileToBase64Native(file);
    const indexedImage = await invoke<IndexedDocument>("ingest_document_bytes", {
      threadId: targetThread,
      fileName: file.name,
      bytesBase64,
    });
    if (pendingImageId) {
      setPendingImages((prev) =>
        prev.map((image) =>
          image.id === pendingImageId ? { ...image, docId: indexedImage.docId } : image
        )
      );
    }

    await refreshAttachments(targetThread);
  }

  async function handleFileSelect(e: React.ChangeEvent<HTMLInputElement>) {
    const files = Array.from(e.target.files ?? []);
    e.target.value = "";
    if (files.length === 0 || isIngestingRef.current) return;

    isIngestingRef.current = true;
    setIsPreparingAttachments(true);
    const targetThread = activeThreadIdRef.current;
    try {
      for (const file of files) {
        if (isImageFile(file)) {
          await attachImageFile(file);
        } else {
          setIndexingStatus(`Reading ${file.name}...`);
          const bytesBase64 = await fileToBase64Native(file);
          await invoke<IndexedDocument>("ingest_document_bytes", {
            threadId: targetThread,
            fileName: file.name,
            bytesBase64,
          });
        }
      }
      await refreshAttachments(targetThread);
    } catch (err) {
      setIndexingStatus(String(err));
      onReportError("Could not process attached file.", String(err));
    } finally {
      isIngestingRef.current = false;
      setIsPreparingAttachments(false);
    }
  }

  async function handleComposerPaste(e: React.ClipboardEvent<HTMLTextAreaElement>) {
    const items = Array.from(e.clipboardData?.items ?? []);
    const imageItems = items.filter((it) => it.type.startsWith("image/"));
    if (imageItems.length === 0 || isIngestingRef.current) return;

    e.preventDefault();
    isIngestingRef.current = true;
    setIsPreparingAttachments(true);
    try {
      for (const item of imageItems) {
        const blob = item.getAsFile();
        if (!blob) continue;
        const ext = blob.type.split("/")[1]?.replace("jpeg", "jpg") || "png";
        const namedFile = new File([blob], `screenshot-${Date.now()}.${ext}`, {
          type: blob.type || "image/png",
        });
        await attachImageFile(namedFile);
      }
    } catch (err) {
      setIndexingStatus(String(err));
      onReportError("Could not process pasted image.", String(err));
    } finally {
      isIngestingRef.current = false;
      setIsPreparingAttachments(false);
    }
  }

  async function handleRemovePendingImage(id: string) {
    const image = pendingImages.find((img) => img.id === id);
    if (!image) return;

    const remainingImages = pendingImages.filter((img) => img.id !== id);
      if (remainingImages.some((img) => img.name === image.name)) {
        setPendingImages(remainingImages);
        return;
      }

    const indexedDocId =
      image.docId ?? indexedDocs.find((doc) => doc.fileName === image.name)?.docId;
      if (!indexedDocId) {
        setPendingImages(remainingImages);
        return;
      }

      isIngestingRef.current = true;
      setIsPreparingAttachments(true);
      setIndexingStatus("Removing image from this chat...");
      try {
        await handleRemoveDoc(indexedDocId);
        setPendingImages((prev) => prev.filter((pending) => pending.id !== id));
      } catch (err) {
        onReportError("Could not remove this image from the chat's document context.", String(err));
      } finally {
        isIngestingRef.current = false;
        setIsPreparingAttachments(false);
        setIndexingStatus(null);
    }
  }

  async function handleRemoveDoc(docId: string) {
    const targetThread = activeThreadIdRef.current;
    await invoke<IndexedDocument[]>("remove_thread_document", {
      threadId: targetThread,
      docId,
    });
    if (activeThreadIdRef.current === targetThread) {
      setPendingImages((prev) => prev.filter((image) => image.docId !== docId));
    }
    await refreshAttachments(targetThread);
  }

  async function removeSidebarAttachment(attachment: ArchivedAttachment) {
    if (isIngestingRef.current) return;
    isIngestingRef.current = true;
    setIsPreparingAttachments(true);
    setIndexingStatus(`Removing "${attachment.fileName}"...`);
    try {
      await handleRemoveDoc(attachment.docId);
    } catch (err) {
      onReportError("Could not remove the attachment from this chat.", String(err));
    } finally {
      isIngestingRef.current = false;
      setIsPreparingAttachments(false);
      setIndexingStatus(null);
    }
  }

  async function openArchivedAttachment(attachment: ArchivedAttachment) {
    if (!attachment.path) {
      setAttachmentError(`The saved copy of "${attachment.fileName}" is unavailable.`);
      return;
    }
    try {
      await openPath(attachment.path);
      setAttachmentError(null);
    } catch (err) {
      setAttachmentError(`Could not open "${attachment.fileName}": ${String(err)}`);
    }
  }

  // Every action below comes straight from the user and means "stop talking now". abandonTurn is
  // called without an id: with one, it leaves audio playing whenever that id is not the reply the
  // current speech turn belongs to (another conversation's reply, or a message read aloud on its
  // own). Without one it unbinds the reply being read, marks it never to be read again, and
  // always stops the audio.

  /**
   * Sends a prompt the user typed or picked. The previous reply stops being read aloud (it would
   * otherwise sound like the answer to the new question), and speech is bound to the new reply.
   */
  function sendTypedPrompt(promptText: string, images: string[] | undefined, voiceMode: boolean) {
    if (isStreaming) return;
    voice.abandonTurn();
    const assistantId = crypto.randomUUID();
    voice.prepareTurnForSpeech(assistantId);
    onSend(promptText, undefined, images, voiceMode, { assistantId });
  }

  /** Stop button: ends the reply and never reads the rest of it aloud afterwards. */
  function stopReply() {
    voice.abandonTurn();
    onStop();
  }

  // Leaving a conversation silences it, so the old reply is not heard over the next one.
  function startNewChat() {
    voice.abandonTurn();
    onNewChat();
  }

  function openThread(threadId: string) {
    if (threadId !== activeThreadId) voice.abandonTurn();
    onSelectThread(threadId);
  }

  function deleteThread(threadId: string) {
    if (threadId === activeThreadId) voice.abandonTurn();
    onDeleteThread(threadId);
  }

  function handleSubmit() {
    const trimmed = input.trim();
    if ((!trimmed && pendingImages.length === 0) || isStreaming || isPreparingAttachments) return;

    const imagesToSend = pendingImages.map((img) => img.dataUrl);
    const promptText = trimmed || "Analyze the attached image(s).";

    sendTypedPrompt(
      promptText,
      imagesToSend.length > 0 ? imagesToSend : undefined,
      voice.ttsEnabled
    );
    promptHistoryIndexRef.current = null;
    promptDraftRef.current = "";
    setInput("");
    setPendingImages([]);
  }

  function navigatePromptHistory(direction: -1 | 1) {
    if (promptHistory.length === 0) return;

    const currentIndex = promptHistoryIndexRef.current;
    if (direction === -1) {
      if (currentIndex === null) {
        promptDraftRef.current = input;
        promptHistoryIndexRef.current = promptHistory.length - 1;
      } else {
        promptHistoryIndexRef.current = Math.max(0, currentIndex - 1);
      }
    } else {
      if (currentIndex === null) return;
      if (currentIndex < promptHistory.length - 1) {
        promptHistoryIndexRef.current = currentIndex + 1;
      } else {
        promptHistoryIndexRef.current = null;
        const draft = promptDraftRef.current;
        promptDraftRef.current = "";
        setInput(draft);
        requestAnimationFrame(() => {
          const textarea = textareaRef.current;
          textarea?.setSelectionRange(draft.length, draft.length);
        });
        return;
      }
    }

    const selectedIndex = promptHistoryIndexRef.current;
    if (selectedIndex === null) return;
    const selectedPrompt = promptHistory[selectedIndex];
    setInput(selectedPrompt);
    requestAnimationFrame(() => {
      const textarea = textareaRef.current;
      textarea?.setSelectionRange(selectedPrompt.length, selectedPrompt.length);
    });
  }

  async function copyReply(id: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1600);
    } catch {
      // Ignore clipboard failure
    }
  }

  const followUpPills = useMemo(() => {
    if (isStreaming || messages.length === 0) return [];
    const last = messages[messages.length - 1];
    if (last.role !== "assistant" || !last.content.trim()) return [];
    return getContextualFollowUps(last);
  }, [isStreaming, messages]);

  const canSend =
    !isStreaming &&
    !isPreparingAttachments &&
    (input.trim().length > 0 || pendingImages.length > 0);

  const composerCard = (
    <div
      className="composer-card"
      aria-busy={isPreparingAttachments}
      style={
        isDraggingFile
          ? { outline: "2px dashed rgba(0, 0, 0, 0.45)", outlineOffset: "2px" }
          : undefined
      }
    >
      {/* Removable pending image thumbnails queued for local vision */}
      {pendingImages.length > 0 && (
        <div className="pending-image-strip">
          {pendingImages.map((img) => (
            <div key={img.id} className="pending-image-thumb" title={img.name}>
              <img src={img.dataUrl} alt={img.name} />
              <button
                type="button"
                className="pending-image-remove"
                onClick={() => void handleRemovePendingImage(img.id)}
                disabled={isPreparingAttachments}
                aria-label={`Remove ${img.name}`}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      )}

      {(indexingStatus || isDraggingFile) && (
        <div className="attachment-activity">
          {isDraggingFile && (
            <span className="chat-file-drop-chip">
              <AttachmentIcon kind="document" size={14} />
              Drop files to add them to this chat
            </span>
          )}
          {indexingStatus && (
            <span className="chat-document-status">
              <span className="chat-document-spinner" />
              {indexingStatus}
            </span>
          )}
        </div>
      )}

      {voice.missingPermission && (
        <div className="quickbar-permission-banner" style={{ margin: "8px 14px 0" }}>
          <div className="quickbar-permission-copy">
            <strong>
              {voice.missingPermission === "microphone"
                ? "Microphone access needed"
                : "Speech Recognition access needed"}
            </strong>
            <span>
              {voice.permissionDeniedHint && voice.missingPermission === "speech"
                ? "Enable Speech Recognition in System Settings (in dev mode, run tauri dev from macOS Terminal.app rather than VS Code's terminal)."
                : "Allow Local Desk in System Settings to use live two-way voice chat."}
            </span>
          </div>
          <div className="quickbar-permission-actions">
            <button
              type="button"
              className="quickbar-perm-primary"
              onClick={() => void voice.openPermissionSettings()}
            >
              Open System Settings
            </button>
            <button
              type="button"
              className="top-pill-btn"
              onClick={() => void voice.checkPermissions(true)}
            >
              Retry
            </button>
          </div>
        </div>
      )}

      <SpeechSetupBanner
        need={voice.speechSetup}
        progress={voice.speechModelProgress}
        modelBytes={voice.speechModelBytes}
        onDownload={() => {
          void voice.downloadSpeechModel().then((ready) => {
            // The user was starting voice chat when the download was offered; carry on.
            if (ready) void voice.startCall();
          });
        }}
        onCancelDownload={() => void voice.cancelSpeechModelDownload()}
        onDismiss={voice.dismissSpeechSetup}
        secondaryButtonClassName="top-pill-btn"
        style={{ margin: "8px 14px 0" }}
      />

      <VoiceLiveBar
        phase={voice.phase}
        micLevel={voice.micLevel}
        liveTranscript={voice.liveTranscript}
        justInterrupted={voice.justInterrupted}
        activeToolLabel={activeToolLabel}
        onSendNow={() => void voice.commitUtteranceNow()}
        onQuietSpeech={() => {
          voice.abandonTurn();
          if (isStreaming) onStop();
        }}
        onToggleMute={() => void voice.toggleMute()}
        onEndCall={() => void voice.endCall()}
      />

      {voice.voiceError && (
        <div
          className="quickbar-error"
          style={{
            margin: "8px 14px 0",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "10px",
          }}
        >
          <span>{stripErrorCode(voice.voiceError)}</span>
          <button
            type="button"
            className="btn-copy-subtle"
            onClick={() => voice.setVoiceError(null)}
          >
            Dismiss
          </button>
        </div>
      )}
      
      <textarea
        ref={textareaRef}
        rows={isHome ? 2 : 1}
        className="composer-input"
        aria-label="Message"
        placeholder="Ask AI anything, paste a screenshot, or drop a PDF/image"
        value={input}
        onChange={(e) => {
          promptHistoryIndexRef.current = null;
          promptDraftRef.current = "";
          setInput(e.target.value);
        }}
        onPaste={(e) => void handleComposerPaste(e)}
        onKeyDown={(e) => {
          if (
            (e.key === "ArrowUp" || e.key === "ArrowDown") &&
            !e.altKey &&
            !e.ctrlKey &&
            !e.metaKey &&
            !e.shiftKey &&
            e.currentTarget.selectionStart === e.currentTarget.selectionEnd
          ) {
            const isUp = e.key === "ArrowUp";
            const hasMultipleLines = input.includes("\n");
            const atPromptBoundary = isUp
              ? !hasMultipleLines || e.currentTarget.selectionStart === 0
              : !hasMultipleLines ||
                e.currentTarget.selectionEnd === e.currentTarget.value.length;
            if (atPromptBoundary && promptHistory.length > 0) {
              e.preventDefault();
              navigatePromptHistory(isUp ? -1 : 1);
              return;
            }
          }
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSubmit();
          }
        }}
      />

      <div className="composer-toolbar">
        <div className="composer-tools-left">
          {/* Assistant Mode Dropdown Pill */}
          <div className="dropdown-anchor" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              className="composer-mode-pill"
              onClick={() => {
                setModeMenuOpen((v) => !v);
                setLangMenuOpen(false);
              }}
              title="Response style"
              aria-label={`Response style: ${activeModeObj.label}`}
              aria-haspopup="true"
              aria-expanded={modeMenuOpen}
            >
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <rect x="4" y="7" width="16" height="12" rx="3" />
                <line x1="12" y1="3" x2="12" y2="7" />
                <circle cx="9.5" cy="13" r="1.2" fill="currentColor" />
                <circle cx="14.5" cy="13" r="1.2" fill="currentColor" />
              </svg>
              <span>{activeModeObj.label}</span>
              <span className="chevron-down">▾</span>
            </button>

            {modeMenuOpen && (
              <div className="popover-menu popover-up">
                {ASSISTANT_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`popover-item ${assistantMode === m.id ? "selected" : ""}`}
                    aria-pressed={assistantMode === m.id}
                    onClick={() => {
                      onSelectMode(m.id);
                      setModeMenuOpen(false);
                    }}
                  >
                    <div className="popover-item-title">{m.label}</div>
                    <div className="popover-item-desc">{m.desc}</div>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Globe Web Search Toggle */}
          <button
            type="button"
            className={`circle-outline-btn ${allowOnlineTools ? "globe-active" : ""}`}
            onClick={onToggleOnlineTools}
            title={
              allowOnlineTools
                ? "Web search: On (click to work offline only)"
                : "Web search: Off (click to enable live web lookups)"
            }
            aria-pressed={allowOnlineTools}
            aria-label="Web search"
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="12" cy="12" r="9" />
              <line x1="3" y1="12" x2="21" y2="12" />
              <path d="M12 3a14.5 14.5 0 0 1 0 18 14.5 14.5 0 0 1 0-18" />
            </svg>
          </button>

          {/* Language Selector */}
          <div className="dropdown-anchor" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              className="composer-mode-pill language-composer-pill"
              onClick={() => {
                setLangMenuOpen((v) => !v);
                setModeMenuOpen(false);
              }}
              title="Response language"
              aria-label={`Response language: ${language.name}`}
              aria-haspopup="true"
              aria-expanded={langMenuOpen}
            >
              <span>{language.name}</span>
              <span>{language.code}</span>
              <span className="chevron-down">▾</span>
            </button>

            {langMenuOpen && (
              <div className="popover-menu popover-up">
                {LANGUAGE_OPTIONS.map((opt) => (
                  <button
                    key={opt.code}
                    type="button"
                    className={`popover-item popover-item-row ${
                      language.code === opt.code ? "selected" : ""
                    }`}
                    aria-pressed={language.code === opt.code}
                    onClick={() => {
                      onSelectLanguage(opt);
                      setLangMenuOpen(false);
                    }}
                  >
                    <span>{opt.name}</span>
                    <span className="popover-code">{opt.code}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

        </div>

        <div className="composer-tools-right">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md,.csv,.tsv,.json,.yaml,.yml,.toml,.html,.htm,.log,.rs,.py,.js,.ts,.tsx,.png,.jpg,.jpeg,.webp,.heic,.tiff,.bmp"
            style={{ display: "none" }}
            onChange={(e) => void handleFileSelect(e)}
          />

          {/* Spoken Replies (TTS) Toggle */}
          <button
            type="button"
            className={`circle-soft-btn ${voice.ttsEnabled ? "voice-tts-active" : ""}`}
            onClick={() => {
              if (voice.isSpeaking) {
                // While the reply is still being written, a plain stop would pick up again at
                // its next sentence; abandoning the turn keeps the rest of it silent.
                if (isStreaming) voice.abandonTurn();
                else void voice.stopSpeaking();
              } else {
                voice.toggleTts();
              }
            }}
            title={
              voice.isSpeaking
                ? "Speaking (click to stop audio)"
                : voice.ttsEnabled
                ? "Spoken replies: On"
                : "Spoken replies: Off (click to read answers aloud)"
            }
            aria-pressed={voice.ttsEnabled}
            aria-label={voice.isSpeaking ? "Stop audio" : "Spoken replies"}
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
              {voice.ttsEnabled ? (
                <path d="M15.5 8.5a5 5 0 0 1 0 7M18.8 5.8a9 9 0 0 1 0 12.4" />
              ) : (
                <path d="m22 9-6 6M16 9l6 6" />
              )}
            </svg>
          </button>

          {/* Live Two-Way Voice Chat Button */}
          <button
            type="button"
            className={`circle-soft-btn voice-mic-btn ${
              voice.isCallActive ? "is-listening" : ""
            }`}
            disabled={isPreparingAttachments}
            onClick={() => void voice.toggleListening()}
            style={
              voice.isCallActive && voice.phase === "listening"
                ? {
                    boxShadow: `0 0 0 ${Math.round(3 + voice.micLevel * 7)}px rgba(239, 68, 68, 0.22)`,
                  }
                : undefined
            }
            title={
              voice.isCallActive
                ? voice.liveTranscript
                  ? "Send spoken sentence now"
                  : "End live voice chat"
                : "Start live two-way voice chat"
            }
            aria-pressed={voice.isCallActive}
            aria-label={
              voice.isCallActive
                ? voice.liveTranscript
                  ? "Send spoken sentence now"
                  : "End voice chat"
                : "Start voice chat"
            }
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <rect x="9" y="3" width="6" height="11" rx="3" />
              <path d="M5 11a7 7 0 0 0 14 0" />
              <path d="M12 18v3M8.5 21h7" />
            </svg>
          </button>

          {/* Paperclip File & Image Attachment Button */}
          <button
            type="button"
            className="circle-soft-btn"
            disabled={isPreparingAttachments}
            onClick={() => fileInputRef.current?.click()}
            title="Attach PDF, Word, image, CSV, Markdown, or text files"
            aria-label="Attach files"
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M21.44 11.05l-8.49 8.49a5.5 5.5 0 0 1-7.78-7.78l9.19-9.19a3.5 3.5 0 0 1 4.95 4.95l-9.2 9.19a1.5 1.5 0 0 1-2.12-2.12l8.49-8.48" />
            </svg>
          </button>

          {/* Solid Black Send / Stop Circle Button */}
          {isStreaming ? (
            <button
              type="button"
              className="circle-send-btn"
              onClick={stopReply}
              title="Stop generating"
              aria-label="Stop generating"
            >
              <span className="stop-square" />
            </button>
          ) : (
            <button
              type="button"
              className="circle-send-btn"
              onClick={handleSubmit}
              disabled={!canSend}
              title="Send message"
              aria-label="Send message"
            >
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="white"
                strokeWidth="2.3"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <line x1="12" y1="19" x2="12" y2="5" />
                <polyline points="6 11 12 5 18 11" />
              </svg>
            </button>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="craft-root">
      <div
        className={`ambient-glow ${isHome ? "" : "ambient-glow-subtle"}`}
        aria-hidden="true"
      />

      <ChatSidebar
        isOpen={sidebarExpanded}
        userName={userName}
        threads={threads}
        activeThreadId={activeThreadId}
        attachments={archivedAttachments}
        isBusy={isPreparingAttachments}
        onRemoveAttachment={(attachment) => void removeSidebarAttachment(attachment)}
        onOpenProfile={() => {
          setDraftName(userName);
          setProfileModalOpen(true);
        }}
        onNewChat={startNewChat}
        onSelectThread={openThread}
        onRenameThread={onRenameThread}
        onDeleteThread={deleteThread}
        onOpenAttachment={(attachment) => void openArchivedAttachment(attachment)}
      />

      <div className="main-content">
      {attachmentLibraryOpen && (
        <div
          className="attachment-library-backdrop"
          onClick={() => setAttachmentLibraryOpen(false)}
        >
          <section
            className="attachment-library"
            role="dialog"
            aria-modal="true"
            aria-labelledby="attachment-library-title"
            onClick={(event) => event.stopPropagation()}
          >
            <header className="attachment-library-header">
              <div>
                <h2 id="attachment-library-title">Chat attachments</h2>
                <p>Saved files stay here even when they are no longer available to the chat.</p>
              </div>
              <button
                type="button"
                className="attachment-library-close"
                onClick={() => setAttachmentLibraryOpen(false)}
                aria-label="Close attachments"
              >
                ×
              </button>
            </header>

            {attachmentError && (
              <p className="attachment-library-error" role="alert">
                {attachmentError}
              </p>
            )}

            {archivedAttachments.length === 0 ? (
              <p className="attachment-library-empty">No files have been attached to this chat.</p>
            ) : (
              <div className="attachment-library-grid">
                {archivedAttachments.map((attachment) => {
                  const isImage = /\.(png|jpe?g|webp|heic|heif|tiff?|bmp)$/i.test(
                    attachment.fileName
                  );
                  return (
                    <article className="attachment-library-card" key={attachment.docId}>
                      {isImage && attachment.path ? (
                        <img
                          className="attachment-library-thumbnail"
                          src={convertFileSrc(attachment.path)}
                          alt=""
                          onError={(event) => {
                            event.currentTarget.hidden = true;
                          }}
                        />
                      ) : (
                        <span className={`attachment-library-icon ${isImage ? "is-image" : ""}`}>
                          <AttachmentIcon kind={isImage ? "image" : "document"} size={19} />
                        </span>
                      )}
                      <div className="attachment-library-details">
                        <strong title={attachment.fileName}>{attachment.fileName}</strong>
                        <span className={attachment.indexed ? "attachment-library-active" : ""}>
                          {attachment.indexed ? "Available to this chat" : "Saved attachment"}
                        </span>
                        {attachment.path ? (
                          <button
                            type="button"
                            className="attachment-library-open"
                            onClick={() => void openArchivedAttachment(attachment)}
                          >
                            Open in system app
                          </button>
                        ) : (
                          <span className="attachment-library-unavailable">
                            Saved copy unavailable
                          </span>
                        )}
                      </div>
                    </article>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      )}

      {/* Minimal Top Navigation Bar */}
      <header className="craft-topbar">
        <div className="topbar-left">
          <button
            type="button"
            className="sidebar-toggle"
            onClick={() => setSidebarExpanded((open) => !open)}
            aria-label={sidebarExpanded ? "Collapse sidebar" : "Expand sidebar"}
            aria-expanded={sidebarExpanded}
            aria-controls="chat-sidebar"
            title={sidebarExpanded ? "Collapse sidebar" : "Expand sidebar"}
          >
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              {sidebarExpanded ? (
                <path d="m15 18-6-6 6-6" />
              ) : (
                <path d="m9 18 6-6-6-6" />
              )}
            </svg>
          </button>

          <button
            type="button"
            className="brand-button"
            onClick={startNewChat}
            title="Start a new chat"
          >
            <span className="craft-logo-box" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <circle cx="8.2" cy="12" r="4.2" fill="white" />
                <circle cx="15.8" cy="12" r="4.2" fill="white" />
              </svg>
            </span>
            <span className="craft-brand-text">Local Desk</span>
            <span
              className={`status-pip pip-${serverStatus}`}
              title={statusText}
            />
            <span className="activity-step-sr">{statusText}</span>
          </button>

          {(archivedAttachments.length > 0 || attachmentError !== null) && (
            <button
              type="button"
              className="top-pill-btn subtle-history-btn"
              onClick={() => setAttachmentLibraryOpen(true)}
              title="View every file attached to this chat, including removed files"
            >
              Attachments ({archivedAttachments.length})
            </button>
          )}

          {serverStatus === "error" && (
            <button type="button" className="top-pill-btn" onClick={onReconnect}>
              Reconnect
            </button>
          )}
        </div>

        <div className="topbar-right">
          {timers.map((t) => (
            <div key={t.id} className={`timer-pill ${t.done ? "timer-done" : ""}`}>
              <span>
                ⏱ {t.label}: {t.done ? "Done!" : formatCountdown(t.remaining_secs)}
              </span>
              <button
                type="button"
                className="timer-close"
                onClick={() => onDismissTimer(t.id)}
                aria-label={`Dismiss timer ${t.label}`}
              >
                ×
              </button>
            </div>
          ))}

          <button
            type="button"
            className="top-pill-btn theme-toggle-btn"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            aria-pressed={theme === "dark"}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          >
            <span aria-hidden="true">{theme === "dark" ? "☀" : "☾"}</span>
            <span>{theme === "dark" ? "Light" : "Dark"}</span>
          </button>

        </div>
      </header>

      {error && (
        <div className="error-banner floating-error" role="alert">
          <div>
            <div>{error.summary}</div>
            <button
              type="button"
              className="btn-tech-toggle"
              onClick={() => setShowTechDetail((v) => !v)}
            >
              {showTechDetail ? "Hide technical details" : "Technical details"}
            </button>
            {showTechDetail && <pre className="tech-detail">{error.detail}</pre>}
          </div>
          <button type="button" className="btn-dismiss" onClick={onDismissError}>
            Dismiss
          </button>
        </div>
      )}

      {/* Main Content Area: Centered Hero on Home vs. Clean Conversation Thread */}
      {isHome ? (
        <main className="hero-center">
          <div className="hero-column">
            <h1 className="hero-heading">What can I help with?</h1>

            {composerCard}

            <div className="examples-section">
              <div className="examples-title">Examples of queries:</div>
              <div className="examples-list">
                {EXAMPLE_QUERIES.map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="dashed-query-pill"
                    disabled={isPreparingAttachments}
                    onClick={() => sendTypedPrompt(q, undefined, false)}
                  >
                    <span>{q}</span>
                    <span className="pill-chevron">›</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </main>
      ) : (
        <main className="conversation-stage">
          <div className="messages-scroll">
            <div
              className="messages-column"
              role="log"
              aria-label="Conversation"
              aria-busy={isStreaming}
            >
              {messages.map((m, idx) => {
                const isLast = idx === messages.length - 1;
                const isStreamingHere = isStreaming && m.role === "assistant" && isLast;

                return (
                  <div
                    key={m.id}
                    className={`msg-row msg-${m.role}${isLast ? " is-latest" : ""}${
                      isStreamingHere ? " is-streaming" : ""
                    }`}
                  >
                    {m.role === "assistant" && (
                      <span className="msg-avatar" aria-hidden="true">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
                          <circle cx="8.2" cy="12" r="4.2" fill="white" />
                          <circle cx="15.8" cy="12" r="4.2" fill="white" />
                        </svg>
                      </span>
                    )}

                    <div className="msg-content-wrap">
                      {m.images && m.images.length > 0 && (
                        <div className="msg-image-attachments">
                          <div className="msg-attachment-caption">
                            <AttachmentIcon kind="image" size={14} />
                            {m.images.length === 1 ? "Image" : `${m.images.length} images`}
                          </div>
                          <div className="msg-image-gallery">
                            {m.images.map((src, i) => (
                              <button
                                key={i}
                                type="button"
                                className="msg-image-preview"
                                onClick={() => setPreviewImage(src)}
                                title="View image"
                                aria-label={`View attached image ${i + 1}`}
                              >
                                <img src={src} alt={`Attached image ${i + 1}`} />
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      {m.attachments && m.attachments.length > 0 && (
                        <div className="msg-attachments">
                          {m.attachments.map((name) => (
                            <span key={name} className="msg-attachment-pill">
                              <AttachmentIcon
                                kind={
                                  /\.(png|jpe?g|webp|heic|heif|tiff?|bmp)$/i.test(name)
                                    ? "image"
                                    : "document"
                                }
                                size={14}
                              />
                              {name}
                            </span>
                          ))}
                        </div>
                      )}

                     {m.role === "assistant" && m.toolSteps && m.toolSteps.length > 0 && (
  <div className="tool-steps" data-tts-ignore="true">
    {m.toolSteps.map((step) => (
      <span
        key={step.stepId}
        className={`tool-badge tool-badge-${step.status}`}
      >
        {step.status === "done" ? "✓" : "⋯"} {formatSafeToolBadgeLabel(step.label)}
      </span>
    ))}
  </div>
)}

<div className={`msg-body msg-body-${m.role}`}>
  {m.role === "user" ? (
    m.content
  ) : (
    <>
      {m.content ? (
        <MarkdownMessage content={m.content} />
      ) : isStreamingHere &&
        !m.terminalConfirmation &&
        !m.toolSteps?.some((step) => step.status !== "done") ? (
        <TypingDots />
      ) : null}

      {m.terminalConfirmation && (
        <TerminalConfirmationCard
          confirmation={m.terminalConfirmation}
          onApprove={onApproveTerminalConfirmation}
          onCancel={onCancelTerminalConfirmation}
        />
      )}

      {m.locatedFiles && m.locatedFiles.length > 0 && (
        <LocatedFilesBar files={m.locatedFiles} />
      )}
    </>
  )}
</div>

{m.role === "assistant" && m.interrupted && !isStreamingHere && (
  <div className="reply-stopped-note">Stopped</div>
)}

                      {m.role === "assistant" && m.content && !isStreamingHere && (
                        <div className="msg-footer-bar">
                          <button
                            type="button"
                            className="btn-copy-subtle"
                            onClick={() => copyReply(m.id, m.content)}
                          >
                            {copiedId === m.id ? "✓ Copied" : "Copy"}
                          </button>
                          <button
                            type="button"
                            className="btn-copy-subtle"
                            onClick={() => {
                              if (voice.isSpeaking) {
                                void voice.stopSpeaking();
                              } else {
                                void voice.speakMessageOnce(m.content);
                              }
                            }}
                          >
                            {voice.isSpeaking ? "Stop audio" : "Read aloud"}
                          </button>
                        </div>
                      )}

                      {m.role === "assistant" &&
                        isLast &&
                        !isStreamingHere &&
                        followUpPills.length > 0 && (
                          <div className="followup-dashed-list">
                            {followUpPills.map((item) => (
                              <button
                                key={item.label}
                                type="button"
                                className="dashed-query-pill"
                                disabled={isPreparingAttachments}
                                onClick={() => sendTypedPrompt(item.prompt, undefined, false)}
                              >
                                <span>{item.label}</span>
                                <span className="pill-chevron">›</span>
                              </button>
                            ))}
                          </div>
                        )}
                    </div>
                  </div>
                );
              })}
              <div ref={bottomRef} />
            </div>
          </div>

          <div className="docked-composer-wrap">
            <div className="docked-composer-inner">{composerCard}</div>
          </div>
        </main>
      )}

      {previewImage && (
        <div
          className="image-preview-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Image preview"
          onClick={() => setPreviewImage(null)}
        >
          <button
            type="button"
            className="image-preview-close"
            onClick={() => setPreviewImage(null)}
            aria-label="Close image preview"
          >
            ×
          </button>
          <img
            className="image-preview-large"
            src={previewImage}
            alt="Attached image preview"
            onClick={(event) => event.stopPropagation()}
          />
        </div>
      )}

      {/* Local Profile ("Log In") Modal */}
      {profileModalOpen && (
        <div className="modal-backdrop" onClick={() => setProfileModalOpen(false)}>
          <div
            className="modal-card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="profile-modal-title"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 id="profile-modal-title">Local Profile</h3>
            <p className="muted">
              No cloud account needed. Set a display name stored privately on your computer so the
              assistant can personalize replies.
            </p>
            <input
              type="text"
              className="modal-input"
              placeholder="Your first name (optional)"
              aria-label="Display name"
              maxLength={80}
              value={draftName}
              autoFocus
              onChange={(e) => setDraftName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  onSaveUserName(draftName);
                  setProfileModalOpen(false);
                }
              }}
            />
            <div className="modal-actions">
              {userName && (
                <button
                  type="button"
                  className="top-pill-btn"
                  onClick={() => {
                    onSaveUserName("");
                    setDraftName("");
                    setProfileModalOpen(false);
                  }}
                >
                  Clear
                </button>
              )}
              <button
                type="button"
                className="btn-dark"
                onClick={() => {
                  onSaveUserName(draftName);
                  setProfileModalOpen(false);
                }}
              >
                Save
              </button>
            </div>
          </div>
        </div>
      )}

      </div>
    </div>
  );
}
