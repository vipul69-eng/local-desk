import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  AppBootstrap,
  AssistantConfig,
  AssistantModeId,
  AssistantPreferencesPatch,
  AttachedFile,
  ChatAttachmentsChangedPayload,
  ChatFilesLocatedPayload,
  ChatStreamPayload,
  ChatThreadSummary,
  DownloadProgressPayload,
  FriendlyError,
  LanguageOption,
  LocatedFileChip,
  ServerStatus,
  SidecarStatusPayload,
  StoredChatThread,
  TerminalConfirmationPayload,
  TerminalConfirmationResolvedPayload,
  TerminalExecutionResult,
  TimerUpdatePayload,
  ToolActivityPayload,
  UiChatMessage,
} from "../types";
import { buildHistoryForApi, isVoiceContinuation } from "../lib/chatHistory";

/** Extra details about a message being sent. */
export interface SendMessageOptions {
  /**
   * Id for the assistant reply, chosen by the caller so speech can be bound to exactly this
   * reply before it starts streaming.
   */
  assistantId?: string;
  /** The message came from the microphone (used to rejoin a sentence split at a pause). */
  fromVoice?: boolean;
}

export const LANGUAGE_OPTIONS: LanguageOption[] = [
  { code: "ENG", name: "English" },
  { code: "HIN", name: "Hindi" },
  { code: "ESP", name: "Spanish" },
  { code: "FRA", name: "French" },
  { code: "DEU", name: "German" },
];

interface ThreadMeta {
  id: string;
  title: string;
  createdAt: number;
}

function createFreshMeta(): ThreadMeta {
  return {
    id: crypto.randomUUID(),
    title: "New Chat",
    createdAt: Date.now(),
  };
}

function toFriendlyError(raw: string): FriendlyError {
  const lower = raw.toLowerCase();
  if (lower.includes("network") || lower.includes("stalled") || lower.includes("interrupted")) {
    return {
      summary:
        "Couldn't reach the download server. Check your Wi-Fi connection and click Continue — your progress is saved.",
      detail: raw,
    };
  }
  if (lower.includes("storage") || lower.includes("disk write") || lower.includes("space")) {
    return {
      summary:
        "Your computer appears low on storage space. Free up around 3.5 GB of disk space and try again.",
      detail: raw,
    };
  }
  if (lower.includes("binary missing") || lower.includes("llama-server")) {
    return {
      summary: "The local assistant engine could not be started on this device.",
      detail: raw,
    };
  }
  return {
    summary: "Something interrupted the assistant. Please try again in a moment.",
    detail: raw,
  };
}

function isEmptyReply(message: UiChatMessage): boolean {
  return (
    message.role === "assistant" &&
    message.content.trim().length === 0 &&
    (message.toolSteps?.length ?? 0) === 0 &&
    (message.images?.length ?? 0) === 0 &&
    !message.terminalConfirmation &&
    (message.locatedFiles?.length ?? 0) === 0
  );
}

function mergeLocatedFiles(
  existing: LocatedFileChip[] | undefined,
  incoming: LocatedFileChip[]
): LocatedFileChip[] {
  const byPath = new Map<string, LocatedFileChip>();
  for (const item of existing ?? []) byPath.set(item.path, item);
  for (const item of incoming) byPath.set(item.path, item);
  return Array.from(byPath.values()).slice(0, 8);
}

/** Marks stale pending/running terminal confirmations as expired when reopening an older saved thread. */
function normalizeLoadedMessages(loaded: UiChatMessage[]): UiChatMessage[] {
  const now = Date.now();
  return loaded.map((m) => {
    const tc = m.terminalConfirmation;
    if (!tc) return m;
    if (tc.status === "running" || (tc.status === "pending" && now > tc.expiresAtMs)) {
      return {
        ...m,
        terminalConfirmation: {
          ...tc,
          status: "expired",
        },
      };
    }
    return m;
  });
}

/**
 * The reply with this id was cut off. It keeps what it already said, marked as stopped, so
 * neither the user nor the model mistakes it for a finished answer. An empty one is removed.
 */
function markCutOff(list: UiChatMessage[], replyId: string): UiChatMessage[] {
  return list.flatMap((m) => {
    if (m.id !== replyId || m.role !== "assistant") return [m];
    if (isEmptyReply(m)) return [];
    return [{ ...m, interrupted: true }];
  });
}

/** The reply finished; an empty placeholder has nothing to show, so it goes. */
function dropEmptyReply(list: UiChatMessage[], replyId: string): UiChatMessage[] {
  return list.filter((m) => !(m.id === replyId && isEmptyReply(m)));
}

/**
 * The request for this reply failed. Partial text is kept and marked as cut off. With no text,
 * the question it answered is marked failed (it is still sent next time, as a question that got
 * no reply, and never merged into the next one) and the empty placeholder is removed.
 */
function markFailed(list: UiChatMessage[], replyId: string): UiChatMessage[] {
  const idx = list.findIndex((m) => m.id === replyId && m.role === "assistant");
  if (idx < 0) return list;
  const reply = list[idx];
  const next = list.slice();
  if (reply.content.trim().length > 0) {
    next[idx] = { ...reply, interrupted: true };
    return next;
  }
  for (let i = idx - 1; i >= 0; i -= 1) {
    if (next[i].role === "user") {
      next[i] = { ...next[i], failed: true };
      break;
    }
  }
  if (isEmptyReply(reply)) {
    next.splice(idx, 1);
  } else {
    next[idx] = { ...reply, interrupted: true };
  }
  return next;
}

/**
 * Cancels exactly one backend request. Requests from the quick bar are separate and are never
 * touched from here.
 */
async function stopRequest(requestId: string | null): Promise<void> {
  if (!requestId) return;
  await invoke("stop_chat_stream", { requestId }).catch(() => {});
}

export function useLocalAi() {
  const [loadingInit, setLoadingInit] = useState(true);
  const [modelReady, setModelReady] = useState(false);
  const [downloadedBytes, setDownloadedBytes] = useState(0);
  const [totalBytes, setTotalBytes] = useState(0);
  const [speedBps, setSpeedBps] = useState(0);
  const [downloadStatus, setDownloadStatus] = useState<string>("idle");
  const [isDownloading, setIsDownloading] = useState(false);

  const [serverStatus, setServerStatus] = useState<ServerStatus>("stopped");
  const [allowOnlineTools, setAllowOnlineTools] = useState(true);
  const [assistantMode, setAssistantModeState] = useState<AssistantModeId>("everyday");
  const [language, setLanguageState] = useState<LanguageOption>(LANGUAGE_OPTIONS[0]);
  const [userName, setUserName] = useState<string>(() => {
    try {
      return localStorage.getItem("local_desk_local_user") ?? "";
    } catch {
      return "";
    }
  });
  const [error, setError] = useState<FriendlyError | null>(null);

  const initialMeta = useRef<ThreadMeta>(createFreshMeta());
  const activeThreadMetaRef = useRef<ThreadMeta>(initialMeta.current);
  const activeRequestIdRef = useRef<string | null>(null);

  const [activeThreadId, setActiveThreadId] = useState<string>(initialMeta.current.id);
  const [threads, setThreads] = useState<ChatThreadSummary[]>([]);
  const [messages, setMessages] = useState<UiChatMessage[]>([]);
  const messagesRef = useRef<UiChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const isStreamingRef = useRef(false);
  // Bumped by every send and every stop. A send that was overtaken while it waited notices the
  // change and never reaches the backend.
  const sendSeqRef = useRef(0);
  // Bumped whenever another conversation is opened, so a slow load cannot replace a newer one.
  const threadLoadSeqRef = useRef(0);
  // The backend runs every save on its own task, so two saves of one conversation can finish in
  // either order. Writes to one conversation are therefore chained here and reach the backend
  // one at a time, in the order they were asked for: an older snapshot never lands after a newer
  // one, and a save still in flight never brings back a conversation that was just deleted.
  const threadWritesRef = useRef>>(new Map());
  // Conversations deleted in this session. A save asked for after the delete is dropped.
  const deletedThreadIdsRef = useRef<Set<string>>(new Set());
  const [timers, setTimers] = useState<TimerUpdatePayload[]>([]);

  const updateMessages = useCallback(
    (updater: (prev: UiChatMessage[]) => UiChatMessage[]) => {
      const next = updater(messagesRef.current);
      messagesRef.current = next;
      setMessages(next);
      return next;
    },
    []
  );

  const applyConfigToState = useCallback((cfg: AssistantConfig) => {
    setAllowOnlineTools(cfg.allowOnlineTools);
    if (
      cfg.assistantMode === "everyday" ||
      cfg.assistantMode === "quick" ||
      cfg.assistantMode === "detailed" ||
      cfg.assistantMode === "writing"
    ) {
      setAssistantModeState(cfg.assistantMode);
    }
    const matchedLang = LANGUAGE_OPTIONS.find(
      (opt) => opt.code === cfg.languageCode.toUpperCase()
    );
    if (matchedLang) {
      setLanguageState(matchedLang);
    }
    const cleanName = (cfg.userName ?? "").trim();
    setUserName(cleanName);
    try {
      if (cleanName) localStorage.setItem("local_desk_local_user", cleanName);
      else localStorage.removeItem("local_desk_local_user");
    } catch {
      // Ignore storage errors
    }
  }, []);

  const persistPreferencesPatch = useCallback((patch: AssistantPreferencesPatch) => {
    void invoke<AssistantConfig>("update_assistant_preferences", { patch }).catch(() => {});
  }, []);

  const setAssistantMode = useCallback(
    (mode: AssistantModeId) => {
      setAssistantModeState(mode);
      persistPreferencesPatch({ assistantMode: mode });
    },
    [persistPreferencesPatch]
  );

  const setLanguage = useCallback(
    (opt: LanguageOption) => {
      setLanguageState(opt);
      persistPreferencesPatch({ languageCode: opt.code });
    },
    [persistPreferencesPatch]
  );

  const toggleOnlineTools = useCallback(() => {
    setAllowOnlineTools((prev) => {
      const next = !prev;
      persistPreferencesPatch({ allowOnlineTools: next });
      return next;
    });
  }, [persistPreferencesPatch]);

  const saveUserProfile = useCallback(
    (name: string) => {
      const clean = name.trim();
      setUserName(clean);
      try {
        if (clean) localStorage.setItem("local_desk_local_user", clean);
        else localStorage.removeItem("local_desk_local_user");
      } catch {
        // Ignore localStorage failures
      }
      persistPreferencesPatch({ userName: clean });
    },
    [persistPreferencesPatch]
  );

  const upsertThreadSummary = useCallback((summary: ChatThreadSummary) => {
    setThreads((prev) => {
      const rest = prev.filter((t) => t.id !== summary.id);
      return [summary, ...rest].sort((a, b) => b.updatedAt - a.updatedAt);
    });
  }, []);

  /**
   * Runs `write` after every write already queued for this conversation has finished, and
   * settles with its result. The queue itself never fails, so one failed write does not block
   * the ones after it.
   */
  const queueThreadWrite = useCallback(
    <T>(threadId: string, write: () => Promise<T>): Promise<T> => {
      const writes = threadWritesRef.current;
      const previous = writes.get(threadId) ?? Promise.resolve();
      const run = previous.then(write);
      const settled = run.then(
        () => {},
        () => {}
      );
      writes.set(threadId, settled);
      void settled.then(() => {
        if (writes.get(threadId) === settled) writes.delete(threadId);
      });
      return run;
    },
    []
  );

  const persistSnapshot = useCallback(
    async (meta: ThreadMeta, snapshot: UiChatMessage[]) => {
      const nonEmpty = snapshot.filter(
        (m) =>
          m.content.trim().length > 0 ||
          (m.toolSteps && m.toolSteps.length > 0) ||
          Boolean(m.terminalConfirmation) ||
          (m.locatedFiles && m.locatedFiles.length > 0)
      );
      if (nonEmpty.length === 0) return;

      // Strip base64 vision data URLs before persisting so thread JSON files stay lightweight.
      // Everything else is kept, including interrupted / failed / localAction / screenApp /
      // locatedFiles / terminalConfirmation states.
      const lightweightMessages: UiChatMessage[] = nonEmpty.map(
        ({ images: _images, ...rest }) => rest
      );
      const payload: StoredChatThread = {
        id: meta.id,
        title: meta.title,
        createdAt: meta.createdAt,
        updatedAt: Date.now(),
        messages: lightweightMessages,
      };

      try {
        const summary = await queueThreadWrite(meta.id, async () => {
          if (deletedThreadIdsRef.current.has(meta.id)) return null;
          return invoke<ChatThreadSummary>("save_chat_thread", { thread: payload });
        });
        if (!summary) return;
        if (activeThreadMetaRef.current.id === meta.id) {
          activeThreadMetaRef.current = { ...meta, title: summary.title };
        }
        upsertThreadSummary(summary);
      } catch {
        // Non-blocking background persistence
      }
    },
    [queueThreadWrite, upsertThreadSummary]
  );

  /**
   * Clears every "a reply is streaming" marker in one place, so the ref, the state and the
   * active request id can never disagree (a stuck ref made later sends stop the wrong request).
   */
  const finishStream = useCallback(() => {
    activeRequestIdRef.current = null;
    isStreamingRef.current = false;
    setIsStreaming(false);
  }, []);

  /**
   * Lets go of the reply in flight without starting a new one: its later stream events are
   * ignored, a send still waiting to reach the backend is dropped, and its partial text is kept
   * and marked as stopped. Returns the request id the caller must stop in the backend.
   */
  const abandonActiveRequest = useCallback((): string | null => {
    sendSeqRef.current += 1;
    const replyId = activeRequestIdRef.current;
    finishStream();
    if (replyId) {
      updateMessages((prev) => markCutOff(prev, replyId));
    }
    return replyId;
  }, [finishStream, updateMessages]);

  /**
   * Stops the reply in flight, if any, and saves the conversation it belongs to. Everything it
   * needs is read before the first await, so the caller may switch conversations right after
   * calling it.
   */
  const stopAndSaveActive = useCallback(async () => {
    if (!activeRequestIdRef.current && !isStreamingRef.current) return;
    const meta = activeThreadMetaRef.current;
    const replyId = abandonActiveRequest();
    // Queued before the stop round-trip: a spoken barge-in sends its new message in this same
    // tick, and the newer snapshot that send saves must be the last one written.
    const saving = persistSnapshot(meta, messagesRef.current);
    await stopRequest(replyId);
    await saving;
  }, [abandonActiveRequest, persistSnapshot]);

  useEffect(() => {
    let disposed = false;
    const unlisteners: Array<() => void> = [];

    async function setup() {
      const unDl = await listen<DownloadProgressPayload>("model-download-progress", (e) => {
        if (disposed) return;
        const p = e.payload;
        setDownloadedBytes(p.downloaded);
        if (p.total > 0) setTotalBytes(p.total);
        setSpeedBps(p.speed_bps);
        setDownloadStatus(p.status);
        if (p.status === "error" && p.message) {
          setError(toFriendlyError(p.message));
        }
      });
      if (disposed) {
        unDl();
        return;
      }
      unlisteners.push(unDl);

      const unSidecar = await listen<SidecarStatusPayload>("sidecar-status", (e) => {
        if (disposed) return;
        setServerStatus(e.payload.status);
        if (e.payload.status === "error" && e.payload.message) {
          setError(toFriendlyError(e.payload.message));
        }
      });
      if (disposed) {
        unSidecar();
        return;
      }
      unlisteners.push(unSidecar);

      const unCfg = await listen<AssistantConfig>("assistant-config-updated", (e) => {
        if (disposed) return;
        applyConfigToState(e.payload);
      });
      if (disposed) {
        unCfg();
        return;
      }
      unlisteners.push(unCfg);

      const unTool = await listen<ToolActivityPayload>("chat-tool-activity", (e) => {
        if (disposed) return;
        const { request_id, step_id, label, status } = e.payload;
        const isActive = activeRequestIdRef.current === request_id;
        // A step that was under way when the reply was stopped still finishes (Rust never drops
        // a tool halfway). Its result is recorded on the cut-off reply, so the next turn is told
        // what was really done. A step that ended as "Stopped" (the fixed label of a tool that
        // saw the stop before acting) did nothing. Same rule as the quick bar.
        if (!isActive) {
          if (status !== "done" || label === "Stopped") return;
          // Events of the quick bar's own requests reach this window too: no re-render for those.
          const known = messagesRef.current.some(
            (m) => m.id === request_id && (m.toolSteps ?? []).some((s) => s.stepId === step_id)
          );
          if (!known) return;
        }

        updateMessages((prev) =>
          prev.map((m) => {
            if (m.id !== request_id) return m;
            const existing = m.toolSteps ?? [];
            const found = existing.some((s) => s.stepId === step_id);
            // A late result only completes a step the reply already shows; it never adds one.
            if (!isActive && !found) return m;
            const nextSteps = found
              ? existing.map((s) => (s.stepId === step_id ? { stepId: step_id, label, status } : s))
              : [...existing, { stepId: step_id, label, status }];
            return { ...m, toolSteps: nextSteps };
          })
        );
      });
      if (disposed) {
        unTool();
        return;
      }
      unlisteners.push(unTool);

      const unAttach = await listen<ChatAttachmentsChangedPayload>(
        "chat-attachments-changed",
        (e) => {
          if (disposed) return;
          const { threadId, requestId, attachedNames, previewImages } = e.payload;

          setThreads((prev) =>
            prev.map((t) => (t.id === threadId ? { ...t, hasDocuments: true } : t))
          );

          if (threadId !== activeThreadMetaRef.current.id) return;

          updateMessages((prev) => {
            const replyIdx = prev.findIndex((m) => m.id === requestId);
            if (replyIdx <= 0) return prev;
            let userIdx = -1;
            for (let i = replyIdx - 1; i >= 0; i -= 1) {
              if (prev[i].role === "user") {
                userIdx = i;
                break;
              }
            }
            if (userIdx < 0) return prev;

            const target = prev[userIdx];
            const mergedAttachments = Array.from(
              new Set([...(target.attachments ?? []), ...attachedNames])
            );
            const mergedImages = Array.from(
              new Set([...(target.images ?? []), ...previewImages])
            ).slice(0, 4);

            const next = prev.slice();
            next[userIdx] = {
              ...target,
              attachments: mergedAttachments.length > 0 ? mergedAttachments : undefined,
              images: mergedImages.length > 0 ? mergedImages : undefined,
            };
            return next;
          });
        }
      );
      if (disposed) {
        unAttach();
        return;
      }
      unlisteners.push(unAttach);

      const unFiles = await listen<ChatFilesLocatedPayload>("chat-files-located", (e) => {
        if (disposed) return;
        const { threadId, requestId, files } = e.payload;
        if (threadId !== activeThreadMetaRef.current.id || files.length === 0) return;

        updateMessages((prev) =>
          prev.map((m) =>
            m.id === requestId
              ? { ...m, locatedFiles: mergeLocatedFiles(m.locatedFiles, files) }
              : m
          )
        );
      });
      if (disposed) {
        unFiles();
        return;
      }
      unlisteners.push(unFiles);

      const unConfirmReq = await listen<TerminalConfirmationPayload>(
        "terminal-confirmation-requested",
        (e) => {
          if (disposed) return;
          const p = e.payload;
          if (p.threadId !== activeThreadMetaRef.current.id) return;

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
                    status: "pending",
                  },
                };
              }
              if (m.terminalConfirmation?.status === "pending") {
                return {
                  ...m,
                  terminalConfirmation: {
                    ...m.terminalConfirmation,
                    status: "superseded",
                  },
                };
              }
              return m;
            })
          );
        }
      );
      if (disposed) {
        unConfirmReq();
        return;
      }
      unlisteners.push(unConfirmReq);

      const unConfirmRes = await listen<TerminalConfirmationResolvedPayload>(
        "terminal-confirmation-resolved",
        (e) => {
          if (disposed) return;
          const p = e.payload;
          if (p.threadId !== activeThreadMetaRef.current.id) return;

          const next = updateMessages((prev) =>
            prev.map((m) => {
              if (m.terminalConfirmation?.confirmationId !== p.confirmationId) return m;
              return {
                ...m,
                terminalConfirmation: {
                  ...m.terminalConfirmation,
                  status: p.status,
                  exitCode: p.exitCode ?? m.terminalConfirmation.exitCode,
                  output: p.output ?? m.terminalConfirmation.output,
                  error: p.error ?? m.terminalConfirmation.error,
                },
              };
            })
          );

          if (!isStreamingRef.current) {
            void persistSnapshot(activeThreadMetaRef.current, next);
          }
        }
      );
      if (disposed) {
        unConfirmRes();
        return;
      }
      unlisteners.push(unConfirmRes);

      const unChat = await listen<ChatStreamPayload>("chat-stream", (e) => {
        if (disposed) return;
        const { request_id, delta, done, error: streamErr } = e.payload;
        if (activeRequestIdRef.current !== request_id) return;

        if (delta) {
          updateMessages((prev) =>
            prev.map((m) => (m.id === request_id ? { ...m, content: m.content + delta } : m))
          );
        }
        if (streamErr) setError(toFriendlyError(streamErr));
        if (done) {
          finishStream();
          const next = updateMessages((prev) =>
            streamErr ? markFailed(prev, request_id) : dropEmptyReply(prev, request_id)
          );
          void persistSnapshot(activeThreadMetaRef.current, next);
        }
      });
      if (disposed) {
        unChat();
        return;
      }
      unlisteners.push(unChat);

      const unTimer = await listen<TimerUpdatePayload>("timer-updated", (e) => {
        if (disposed) return;
        const t = e.payload;
        setTimers((prev) => {
          const exists = prev.some((x) => x.id === t.id);
          return exists ? prev.map((x) => (x.id === t.id ? t : x)) : [...prev, t];
        });
      });
      if (disposed) {
        unTimer();
        return;
      }
      unlisteners.push(unTimer);

      const unOpenThread = await listen<string>("open-thread-in-main", async (e) => {
        if (disposed) return;
        const threadId = e.payload;
        const loadSeq = ++threadLoadSeqRef.current;
        // A reply still streaming here belongs to the conversation being replaced: stop it and
        // save it first, or its words would be lost and the old conversation left with an
        // unanswered question.
        await stopAndSaveActive();
        try {
          const [loaded, refreshedThreads] = await Promise.all([
            invoke<StoredChatThread>("load_chat_thread", { threadId }),
            invoke<ChatThreadSummary[]>("list_chat_threads").catch(() => []),
          ]);
          if (disposed || loadSeq !== threadLoadSeqRef.current) return;
          // A message sent while the thread was loading belongs to the old conversation too.
          void stopAndSaveActive();
          setThreads(refreshedThreads);
          activeThreadMetaRef.current = {
            id: loaded.id,
            title: loaded.title,
            createdAt: loaded.createdAt,
          };
          setActiveThreadId(loaded.id);
          updateMessages(() => normalizeLoadedMessages(loaded.messages));
        } catch {
          // Ignore if thread was empty
        }
      });
      if (disposed) {
        unOpenThread();
        return;
      }
      unlisteners.push(unOpenThread);

      try {
        const [boot, savedThreads, savedCfg] = await Promise.all([
          invoke<AppBootstrap>("get_initial_state"),
          invoke<ChatThreadSummary[]>("list_chat_threads").catch(() => []),
          invoke<AssistantConfig>("get_assistant_config").catch(() => null),
        ]);
        if (disposed) return;
        if (savedCfg) {
          let legacyName = "";
          try {
            legacyName = (localStorage.getItem("local_desk_local_user") ?? "").trim();
          } catch {
            legacyName = "";
          }
          if (!savedCfg.userName && legacyName) {
            applyConfigToState({ ...savedCfg, userName: legacyName });
            persistPreferencesPatch({ userName: legacyName });
          } else {
            applyConfigToState(savedCfg);
          }
        }
        setModelReady(boot.model_ready);
        setTotalBytes(boot.total_bytes);
        setDownloadedBytes(boot.downloaded_bytes);
        setServerStatus(boot.server_status);
        setThreads(savedThreads);
        if (savedCfg) {
          let legacyName = "";
          try {
            legacyName = (localStorage.getItem("local_desk_local_user") ?? "").trim();
          } catch {
            legacyName = "";
          }
          if (!savedCfg.userName && legacyName) {
            applyConfigToState({ ...savedCfg, userName: legacyName });
            persistPreferencesPatch({ userName: legacyName });
          } else {
            applyConfigToState(savedCfg);
          }
        }
        if (boot.last_error) setError(toFriendlyError(boot.last_error));
      } catch (err) {
        if (!disposed) setError(toFriendlyError(String(err)));
      } finally {
        if (!disposed) setLoadingInit(false);
      }
    }

    setup();
    return () => {
      disposed = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [
    applyConfigToState,
    finishStream,
    persistPreferencesPatch,
    persistSnapshot,
    stopAndSaveActive,
    updateMessages,
  ]);

  const startOrResumeDownload = useCallback(async () => {
    setError(null);
    setIsDownloading(true);
    setDownloadStatus("downloading");
    try {
      await invoke("download_model");
      setServerStatus("ready");
      setModelReady(true);
    } catch (err) {
      const msg = String(err);
      if (!msg.toLowerCase().includes("paused")) {
        setError(toFriendlyError(msg));
      }
    } finally {
      setIsDownloading(false);
      setSpeedBps(0);
    }
  }, []);

  const pauseDownload = useCallback(async () => {
    try {
      await invoke("cancel_download");
    } catch (err) {
      setError(toFriendlyError(String(err)));
    }
  }, []);

  const reconnectAssistant = useCallback(async () => {
    setError(null);
    try {
      await invoke("ensure_sidecar_running");
      setServerStatus("ready");
    } catch (err) {
      setError(toFriendlyError(String(err)));
    }
  }, []);

  const startNewChat = useCallback(async () => {
    threadLoadSeqRef.current += 1;
    // Reads the conversation being left before anything below replaces it.
    const saving = stopAndSaveActive();

    if (messagesRef.current.length > 0) {
      const fresh = createFreshMeta();
      activeThreadMetaRef.current = fresh;
      setActiveThreadId(fresh.id);
      updateMessages(() => []);
    }
    setError(null);
    await saving;
  }, [stopAndSaveActive, updateMessages]);

  const selectThread = useCallback(
    async (threadId: string) => {
      const loadSeq = ++threadLoadSeqRef.current;
      if (threadId === activeThreadMetaRef.current.id) return;

      await stopAndSaveActive();

      setError(null);
      try {
        const loaded = await invoke<StoredChatThread>("load_chat_thread", { threadId });
        // The user picked another conversation while this one was loading.
        if (loadSeq !== threadLoadSeqRef.current) return;
        // A message sent while the thread was loading belongs to the conversation being left.
        void stopAndSaveActive();
        activeThreadMetaRef.current = {
          id: loaded.id,
          title: loaded.title,
          createdAt: loaded.createdAt,
        };
        setActiveThreadId(loaded.id);
        updateMessages(() => normalizeLoadedMessages(loaded.messages));
      } catch (err) {
        if (loadSeq !== threadLoadSeqRef.current) return;
        setError(toFriendlyError(String(err)));
      }
    },
    [stopAndSaveActive, updateMessages]
  );

  const renameThread = useCallback(
    async (threadId: string, title: string) => {
      try {
        const summary = await invoke<ChatThreadSummary>("rename_chat_thread", {
          threadId,
          title,
        });
        if (activeThreadMetaRef.current.id === threadId) {
          activeThreadMetaRef.current = {
            ...activeThreadMetaRef.current,
            title: summary.title,
          };
        }
        upsertThreadSummary(summary);
      } catch (err) {
        setError(toFriendlyError(String(err)));
      }
    },
    [upsertThreadSummary]
  );

  const deleteThread = useCallback(
    async (threadId: string) => {
      const deletingActive = activeThreadMetaRef.current.id === threadId;
      if (deletingActive && (isStreamingRef.current || activeRequestIdRef.current)) {
        // Nothing to save: the conversation is going away.
        await stopRequest(abandonActiveRequest());
      }

      try {
        // Runs after any save of this conversation still in flight, and blocks saves asked for
        // later, so the deleted conversation cannot be written back.
        await queueThreadWrite(threadId, async () => {
          await invoke("delete_chat_thread", { threadId });
          deletedThreadIdsRef.current.add(threadId);
        });
        setThreads((prev) => prev.filter((t) => t.id !== threadId));

        if (deletingActive && activeThreadMetaRef.current.id === threadId) {
          threadLoadSeqRef.current += 1;
          // A message sent while the delete ran belonged to the deleted conversation.
          if (activeRequestIdRef.current) {
            void stopRequest(abandonActiveRequest());
          }
          const fresh = createFreshMeta();
          activeThreadMetaRef.current = fresh;
          setActiveThreadId(fresh.id);
          updateMessages(() => []);
        }
      } catch (err) {
        setError(toFriendlyError(String(err)));
      }
    },
    [abandonActiveRequest, queueThreadWrite, updateMessages]
  );

  const sendMessage = useCallback(
    async (
      rawText: string,
      attachedFiles: AttachedFile[] = [],
      images: string[] = [],
      voiceMode = false,
      opts: SendMessageOptions = {}
    ) => {
      const text = rawText.trim();
      if (!text && attachedFiles.length === 0 && images.length === 0) {
        return;
      }

      // A typed message waits for the current reply; a spoken one talks over it (barge-in).
      // voiceMode is not the signal: it is also on for typed messages while spoken replies are.
      const fromVoice = opts.fromVoice === true;
      if (isStreamingRef.current && !fromVoice) return;

      // Everything up to the first await runs in one go, so a newer send always finds this
      // turn's messages in place, and this turn can tell afterwards whether it was overtaken.
      const seq = ++sendSeqRef.current;
      setError(null);
      const currentMeta = activeThreadMetaRef.current;
      const now = Date.now();

      // This message cuts off the reply still streaming. It keeps what it said, marked as
      // stopped; an empty one is removed.
      const previousId = activeRequestIdRef.current;
      let prior = previousId ? markCutOff(messagesRef.current, previousId) : messagesRef.current;
      prior = prior.filter((m) => !isEmptyReply(m));

      // The speech detector cut one sentence in two at a pause and the first half has had no
      // reply yet: send both halves as one turn, or the model would answer half a sentence.
      const lastMessage = prior.length > 0 ? prior[prior.length - 1] : undefined;
      const continued = isVoiceContinuation(lastMessage, fromVoice, now) ? lastMessage : undefined;
      if (continued) {
        prior = prior.slice(0, -1);
      }

      const ownPrompt =
        text ||
        (images.length > 0
          ? `Analyze attached ${images.length === 1 ? "image" : "images"}`
          : `Analyze attached ${attachedFiles.length === 1 ? "file" : "files"}`);
      const visiblePrompt = continued ? `${continued.content} ${ownPrompt}` : ownPrompt;

      let fullApiContent = visiblePrompt;
      if (attachedFiles.length > 0) {
        const fileBlocks = attachedFiles
          .map((f) => `--- Attached File: ${f.name} ---\n${f.content}`)
          .join("\n\n");
        fullApiContent = `${visiblePrompt}\n\n${fileBlocks}`;
      }

      const turnImages = [...(continued?.images ?? []), ...images];
      const turnAttachments = [
        ...(continued?.attachments ?? []),
        ...attachedFiles.map((f) => f.name),
      ];

      const userMsgForUi: UiChatMessage = {
        // A continued sentence replaces the bubble of its first half.
        id: continued?.id ?? crypto.randomUUID(),
        role: "user",
        content: visiblePrompt,
        attachments: turnAttachments.length > 0 ? turnAttachments : undefined,
        images: turnImages.length > 0 ? turnImages : undefined,
        fromVoice: fromVoice || undefined,
        createdAt: now,
      };

      // The caller picks the reply id so speech is bound to this reply before it streams. Never
      // reuse an id already on screen or the one being cut off: its late events would land here.
      const requestedId = opts.assistantId;
      const assistantId =
        requestedId &&
        requestedId !== previousId &&
        requestedId !== userMsgForUi.id &&
        !prior.some((m) => m.id === requestedId)
          ? requestedId
          : crypto.randomUUID();
      const assistantPlaceholder: UiChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        toolSteps: [],
        createdAt: now,
      };

      const historyForApi = buildHistoryForApi(
        prior,
        { content: fullApiContent, images: turnImages },
        { isScreenTurn: false }
      );

      activeRequestIdRef.current = assistantId;
      isStreamingRef.current = true;
      setIsStreaming(true);
      updateMessages(() => [...prior, userMsgForUi, assistantPlaceholder]);

      void persistSnapshot(currentMeta, [...prior, userMsgForUi]);

      if (previousId) {
        // Only the request this message replaces is stopped; quick-bar requests are untouched.
        await stopRequest(previousId);
        // A newer message, a Stop or a conversation switch came in meanwhile and has already
        // settled this turn's placeholder.
        if (sendSeqRef.current !== seq) return;
      }

      try {
        await invoke("send_chat_stream", {
          requestId: assistantId,
          threadId: currentMeta.id,
          messages: historyForApi,
          allowOnlineTools,
          responseStyle: assistantMode,
          language: language.name,
          userName: userName || null,
          voiceMode,
        });
      } catch (err) {
        // A request that was stopped or replaced already had its reply settled; only the turn
        // still on screen reports the failure.
        if (activeRequestIdRef.current !== assistantId) return;
        finishStream();
        setError(toFriendlyError(String(err)));
        const next = updateMessages((prev) => markFailed(prev, assistantId));
        void persistSnapshot(currentMeta, next);
      }
    },
    [
      allowOnlineTools,
      assistantMode,
      finishStream,
      language.name,
      persistSnapshot,
      updateMessages,
      userName,
    ]
  );

  const approveTerminalConfirmation = useCallback(
    async (confirmationId: string) => {
      const meta = activeThreadMetaRef.current;
      updateMessages((prev) =>
        prev.map((m) =>
          m.terminalConfirmation?.confirmationId === confirmationId
            ? {
                ...m,
                terminalConfirmation: {
                  ...m.terminalConfirmation,
                  status: "running",
                  error: null,
                },
              }
            : m
        )
      );

      try {
        const res = await invoke<TerminalExecutionResult>("approve_terminal_command", {
          threadId: meta.id,
          confirmationId,
        });
        const ok = !res.timedOut && !res.permissionDenied && res.exitCode === 0;
        const auditLine = ok
          ? `Approved and ran \`${res.command}\` in ${res.displayWorkingDir} (exit 0).`
          : `Approved \`${res.command}\` in ${res.displayWorkingDir} (${
              res.timedOut
                ? "timed out"
                : res.permissionDenied
                ? "permission denied"
                : `exit ${res.exitCode ?? "error"}`
            }).`;

        const next = updateMessages((prev) => [
          ...prev.map((m) =>
            m.terminalConfirmation?.confirmationId === confirmationId
              ? {
                  ...m,
                  terminalConfirmation: {
                    ...m.terminalConfirmation,
                    status: (ok ? "approved" : "failed") as "approved" | "failed",
                    exitCode: res.exitCode,
                    output: res.output,
                    error: res.timedOut
                      ? res.output
                      : res.permissionDenied
                      ? "Blocked by OS privacy permissions."
                      : null,
                  },
                }
              : m
          ),
          {
            id: crypto.randomUUID(),
            role: "assistant" as const,
            content: auditLine,
            localAction: true,
            createdAt: Date.now(),
          },
        ]);
        void persistSnapshot(meta, next);
      } catch (err) {
        const errText = String(err);
        const isExpired = errText.toLowerCase().includes("expired");
        const next = updateMessages((prev) =>
          prev.map((m) =>
            m.terminalConfirmation?.confirmationId === confirmationId
              ? {
                  ...m,
                  terminalConfirmation: {
                    ...m.terminalConfirmation,
                    status: isExpired ? "expired" : "failed",
                    error: errText,
                  },
                }
              : m
          )
        );
        void persistSnapshot(meta, next);
      }
    },
    [persistSnapshot, updateMessages]
  );

  const cancelTerminalConfirmation = useCallback(
    async (confirmationId: string) => {
      const meta = activeThreadMetaRef.current;
      let cancelledCmd = "";
      messagesRef.current.forEach((m) => {
        if (m.terminalConfirmation?.confirmationId === confirmationId) {
          cancelledCmd = m.terminalConfirmation.command;
        }
      });

      await invoke("cancel_terminal_command", {
        threadId: meta.id,
        confirmationId,
      }).catch(() => {});

      const next = updateMessages((prev) => [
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
          role: "assistant" as const,
          content: cancelledCmd
            ? `Cancelled terminal command \`${cancelledCmd}\`.`
            : "Cancelled terminal command.",
          localAction: true,
          createdAt: Date.now(),
        },
      ]);
      void persistSnapshot(meta, next);
    },
    [persistSnapshot, updateMessages]
  );

  const stopGeneration = useCallback(async () => {
    await stopAndSaveActive();
  }, [stopAndSaveActive]);

  const dismissTimer = useCallback((id: number) => {
    setTimers((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const reportClientError = useCallback((summary: string, detail?: string) => {
    setError({ summary, detail: detail ?? summary });
  }, []);

  const dismissError = useCallback(() => setError(null), []);

  const approveTerminalConfirmation = useCallback(
    async (confirmationId: string) => {
      const meta = activeThreadMetaRef.current;
      updateMessages((prev) =>
        prev.map((m) =>
          m.terminalConfirmation?.confirmationId === confirmationId
            ? {
                ...m,
                terminalConfirmation: { ...m.terminalConfirmation, status: "running", error: null },
              }
            : m
        )
      );

      try {
        const res = await invoke<TerminalExecutionResult>("approve_terminal_command", {
          threadId: meta.id,
          confirmationId,
        });
        const ok = !res.timedOut && !res.permissionDenied && res.exitCode === 0;
        const auditLine = ok
          ? `Approved and ran \`${res.command}\` in ${res.displayWorkingDir} (exit 0).`
          : `Approved \`${res.command}\` in ${res.displayWorkingDir} (${
              res.timedOut
                ? "timed out"
                : res.permissionDenied
                ? "permission denied"
                : `exit ${res.exitCode ?? "error"}`
            }).`;

        const next = updateMessages((prev) => [
          ...prev,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            content: auditLine,
            localAction: true,
            createdAt: Date.now(),
          },
        ]);
        void persistSnapshot(meta, next);
      } catch (err) {
        const errText = String(err);
        updateMessages((prev) =>
          prev.map((m) =>
            m.terminalConfirmation?.confirmationId === confirmationId
              ? {
                  ...m,
                  terminalConfirmation: {
                    ...m.terminalConfirmation,
                    status: "failed",
                    error: errText,
                  },
                }
              : m
          )
        );
      }
    },
    [persistSnapshot, updateMessages]
  );

  const cancelTerminalConfirmation = useCallback(
    async (confirmationId: string) => {
      const meta = activeThreadMetaRef.current;
      let cancelledCmd = "";
      messagesRef.current.forEach((m) => {
        if (m.terminalConfirmation?.confirmationId === confirmationId) {
          cancelledCmd = m.terminalConfirmation.command;
        }
      });

      await invoke("cancel_terminal_command", {
        threadId: meta.id,
        confirmationId,
      }).catch(() => {});

      const next = updateMessages((prev) => [
        ...prev.map((m) =>
          m.terminalConfirmation?.confirmationId === confirmationId
            ? {
                ...m,
                terminalConfirmation: { ...m.terminalConfirmation, status: "cancelled" as const },
              }
            : m
        ),
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: cancelledCmd
            ? `Cancelled terminal command \`${cancelledCmd}\`.`
            : "Cancelled terminal command.",
          localAction: true,
          createdAt: Date.now(),
        },
      ]);
      void persistSnapshot(meta, next);
    },
    [persistSnapshot, updateMessages]
  );

  return {
    loadingInit,
    modelReady,
    downloadedBytes,
    totalBytes,
    speedBps,
    downloadStatus,
    isDownloading,
    serverStatus,
    allowOnlineTools,
    assistantMode,
    setAssistantMode,
    language,
    setLanguage,
    userName,
    saveUserProfile,
    error,
    threads,
    activeThreadId,
    messages,
    isStreaming,
    timers,
    startOrResumeDownload,
    pauseDownload,
    reconnectAssistant,
    startNewChat,
    selectThread,
    renameThread,
    deleteThread,
    sendMessage,
    approveTerminalConfirmation,
    cancelTerminalConfirmation,
    stopGeneration,
    dismissTimer,
    toggleOnlineTools,
    reportClientError,
    dismissError,
    approveTerminalConfirmation,
    cancelTerminalConfirmation
  };
}
