import { useState } from "react";
import type { ArchivedAttachment, ChatThreadSummary } from "../types";
import { AttachmentIcon } from "./AttachmentIcon";

interface Props {
  isOpen: boolean;
  userName: string;
  threads: ChatThreadSummary[];
  activeThreadId: string;
  attachments: ArchivedAttachment[];
  isBusy: boolean;
  onRemoveAttachment: (attachment: ArchivedAttachment) => void;
  onOpenProfile: () => void;
  onNewChat: () => void;
  onSelectThread: (threadId: string) => void;
  onRenameThread: (threadId: string, title: string) => void;
  onDeleteThread: (threadId: string) => void;
  onOpenAttachment: (attachment: ArchivedAttachment) => void;
}

function formatRelativeTime(timestampMs: number): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - timestampMs) / 1000));
  if (diffSec < 60) return "Just now";
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days === 1) return "Yesterday";
  if (days < 7) return `${days}d ago`;
  return new Date(timestampMs).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
  });
}

export function ChatSidebar({
  isOpen,
  userName,
  threads,
  activeThreadId,
  attachments,
  isBusy,
  onRemoveAttachment,
  onOpenProfile,
  onNewChat,
  onSelectThread,
  onRenameThread,
  onDeleteThread,
  onOpenAttachment,
}: Props) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");

  function beginRename(thread: ChatThreadSummary) {
    setEditingId(thread.id);
    setDraftTitle(thread.title);
  }

  function commitRename(threadId: string) {
    const trimmed = draftTitle.trim();
    if (trimmed) onRenameThread(threadId, trimmed);
    setEditingId(null);
  }

  return (
    <aside
      id="chat-sidebar"
      className={`history-drawer chat-left-sidebar ${isOpen ? "" : "is-collapsed"}`}
      aria-label="Chat sidebar"
      aria-hidden={!isOpen}
      inert={!isOpen}
    >
      <section className="sidebar-profile-section">
        <div className="sidebar-section-heading">Profile</div>
        <button
          type="button"
          className="sidebar-profile-card"
          onClick={onOpenProfile}
          title="Edit local profile"
        >
          <span className="sidebar-profile-avatar" aria-hidden="true">
            {userName.trim().charAt(0).toUpperCase() || "U"}
          </span>
          <span className="sidebar-profile-copy">
            <strong>{userName || "Your profile"}</strong>
            <small>{userName ? "Local profile" : "Set your name"}</small>
          </span>
          <span className="sidebar-profile-edit" aria-hidden="true">›</span>
        </button>
      </section>

      <section className="sidebar-recent-section">
        <div className="sidebar-section-heading sidebar-section-heading-row">
          <span>Recent chats</span>
          <button
            type="button"
            className="sidebar-new-chat"
            onClick={onNewChat}
            title="Start a new chat"
            aria-label="Start a new chat"
          >
            +
          </button>
        </div>
        <div className="thread-list">
          {threads.length === 0 ? (
            <div className="history-empty">Your recent conversations will appear here.</div>
          ) : (
            threads.map((thread) => {
              const isActive = thread.id === activeThreadId;
              const isEditing = editingId === thread.id;

              return (
                <div
                  key={thread.id}
                  className={`thread-item ${isActive ? "active" : ""}`}
                  onClick={() => {
                    if (!isEditing) onSelectThread(thread.id);
                  }}
                >
                  {isEditing ? (
                    <input
                      className="thread-rename-input"
                      aria-label="Chat name"
                      value={draftTitle}
                      autoFocus
                      onClick={(event) => event.stopPropagation()}
                      onChange={(event) => setDraftTitle(event.target.value)}
                      onBlur={() => commitRename(thread.id)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter") commitRename(thread.id);
                        if (event.key === "Escape") setEditingId(null);
                      }}
                    />
                  ) : (
                    <>
                      <div
                        className="thread-main"
                        role="button"
                        tabIndex={0}
                        aria-current={isActive ? "true" : undefined}
                        aria-label={`Open chat: ${thread.title}`}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            onSelectThread(thread.id);
                          }
                        }}
                      >
                        <div className="thread-title-row">
                          <div className="thread-title" title={thread.title}>
                            {thread.title}
                          </div>
                          {thread.hasDocuments && (
                            <span className="thread-docs-badge" title="This chat has documents">
                              Docs
                            </span>
                          )}
                        </div>
                        <div className="thread-meta">
                          {formatRelativeTime(thread.updatedAt)}
                        </div>
                      </div>
                      <div className="thread-actions" onClick={(event) => event.stopPropagation()}>
                        <button
                          type="button"
                          className="icon-btn"
                          title="Rename"
                          aria-label={`Rename chat: ${thread.title}`}
                          onClick={() => beginRename(thread)}
                        >
                          ✎
                        </button>
                        <button
                          type="button"
                          className="icon-btn icon-btn-danger"
                          title="Delete"
                          aria-label={`Delete chat: ${thread.title}`}
                          onClick={() => onDeleteThread(thread.id)}
                        >
                          ×
                        </button>
                      </div>
                    </>
                  )}
                </div>
              );
            })
          )}
        </div>
      </section>

      <section className="sidebar-attachments-section">
        <div className="sidebar-section-heading">Attachments</div>
        <div className="sidebar-attachments-list">
          {attachments.length === 0 ? (
            <div className="history-empty">No attachments in this chat.</div>
          ) : (
            attachments.map((attachment) => (
              <div key={attachment.docId} className="sidebar-attachment-item">
                <button
                  type="button"
                  className="sidebar-attachment-open"
                  onClick={() => onOpenAttachment(attachment)}
                  disabled={!attachment.path}
                  title={
                    attachment.path
                      ? `${attachment.fileName} — open in system app`
                      : `${attachment.fileName} — saved copy unavailable`
                  }
                >
                  <span className="sidebar-attachment-icon">
                    <AttachmentIcon
                      kind={
                        /\.(png|jpe?g|webp|heic|heif|tiff?|bmp)$/i.test(attachment.fileName)
                          ? "image"
                          : "document"
                      }
                      size={16}
                    />
                  </span>
                  <span className="sidebar-attachment-copy">
                    <strong>{attachment.fileName}</strong>
                    <small>{attachment.indexed ? "Available to this chat" : "Saved attachment"}</small>
                  </span>
                </button>
                {attachment.indexed && (
                  <button
                    type="button"
                    className="sidebar-attachment-remove"
                    onClick={() => onRemoveAttachment(attachment)}
                    disabled={isBusy}
                    title="Remove from this chat"
                    aria-label={`Remove ${attachment.fileName} from this chat`}
                  >
                    ×
                  </button>
                )}
              </div>
            ))
          )}
        </div>
      </section>
    </aside>
  );
}
