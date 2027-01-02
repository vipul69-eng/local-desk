import { useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { LocatedFileChip, TerminalConfirmationState } from "../types";

const IS_MAC =
  typeof navigator !== "undefined" && /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent);
const REVEAL_VERB = IS_MAC ? "Reveal in Finder" : "Reveal in Explorer";

function formatCompactBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 1024) return `${Math.max(0, Math.round(bytes || 0))} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function isRevealableHomePath(raw: string): boolean {
  const t = raw.trim();
  if (t.length < 2 || t.length > 260 || t.includes("\n")) return false;
  if (t === "~" || t.startsWith("~/") || t.startsWith("~\\")) return true;
  if (/^\/Users\/[^/\s]+\//.test(t)) return true;
  if (/^[A-Za-z]:\\Users\\[^\\\s]+\\/.test(t)) return true;
  return false;
}

export function InlineRevealPathChip({ pathText }: { pathText: string }) {
  const [status, setStatus] = useState<"idle" | "ok" | "err">("idle");
  const [errMsg, setErrMsg] = useState<string | null>(null);

  async function handleReveal() {
    try {
      await invoke<string>("reveal_in_file_manager", { path: pathText.trim() });
      setStatus("ok");
      setErrMsg(null);
      setTimeout(() => setStatus("idle"), 1500);
    } catch (err) {
      setStatus("err");
      setErrMsg(String(err));
      setTimeout(() => setStatus("idle"), 2600);
    }
  }

  return (
    <span className="p0-inline-path-wrap">
      <code>{pathText}</code>
      <button
        type="button"
        className={`p0-inline-reveal-btn ${status === "err" ? "is-error" : ""}`}
        onClick={() => void handleReveal()}
        title={errMsg || `${REVEAL_VERB}: ${pathText}`}
      >
        {status === "ok" ? "Opened ✓" : status === "err" ? "Not found" : "Reveal"}
      </button>
    </span>
  );
}

export function LocatedFilesBar({
  files,
  compact = false,
}: {
  files?: LocatedFileChip[];
  compact?: boolean;
}) {
  const [activeKey, setActiveKey] = useState<string | null>(null);
  const [errorMap, setErrorMap] = useState<Record<string, string>>({});

  if (!files || files.length === 0) return null;

  async function handleRevealFile(file: LocatedFileChip) {
    try {
      await invoke<string>("reveal_in_file_manager", { path: file.path });
      setActiveKey(file.path);
      setErrorMap((prev) => {
        if (!prev[file.path]) return prev;
        const copy = { ...prev };
        delete copy[file.path];
        return copy;
      });
      setTimeout(() => {
        setActiveKey((cur) => (cur === file.path ? null : cur));
      }, 1500);
    } catch (err) {
      setErrorMap((prev) => ({ ...prev, [file.path]: String(err) }));
    }
  }

  return (
    <div
      className={`p0-files-bar ${compact ? "p0-files-bar-compact" : ""}`}
      data-tts-ignore="true"
    >
      {files.map((file) => {
        const revealed = activeKey === file.path;
        const err = errorMap[file.path];
        const parentFolder =
          file.displayPath.replace(/[\\/][^\\/]+$/, "") || file.displayPath;

        return (
          <button
            key={file.path}
            type="button"
            className={`p0-file-chip ${err ? "is-error" : ""}`}
            onClick={() => void handleRevealFile(file)}
            title={err ? err : `${REVEAL_VERB}: ${file.displayPath}`}
          >
            <svg
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.9"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z" />
            </svg>
            <span className="p0-file-chip-name">{file.fileName}</span>
            <span className="p0-file-chip-meta">
              {parentFolder} · {formatCompactBytes(file.sizeBytes)}
            </span>
            <span className="p0-file-chip-action">
              {err ? "Unavailable" : revealed ? "Revealed ✓" : REVEAL_VERB}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export function TerminalConfirmationCard({
  confirmation,
  compact = false,
  onApprove,
  onCancel,
}: {
  confirmation: TerminalConfirmationState;
  compact?: boolean;
  onApprove?: (confirmationId: string) => void | Promise<void>;
  onCancel?: (confirmationId: string) => void | Promise<void>;
}) {
  const [showOutput, setShowOutput] = useState(false);
  const [localBusy, setLocalBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const { status, command, displayWorkingDir, reason, exitCode, output, error } = confirmation;
  const isRunning = status === "running" || localBusy;
  const isPending = status === "pending" && !localBusy;
  const mergedError = error || localError;

  async function handleApproveClick() {
    setLocalError(null);
    if (onApprove) {
      await onApprove(confirmation.confirmationId);
      return;
    }
    setLocalBusy(true);
    try {
      await invoke("approve_terminal_command", {
        threadId: confirmation.threadId,
        confirmationId: confirmation.confirmationId,
      });
    } catch (err) {
      setLocalError(String(err));
    } finally {
      setLocalBusy(false);
    }
  }

  async function handleCancelClick() {
    setLocalError(null);
    if (onCancel) {
      await onCancel(confirmation.confirmationId);
      return;
    }
    setLocalBusy(true);
    try {
      await invoke("cancel_terminal_command", {
        threadId: confirmation.threadId,
        confirmationId: confirmation.confirmationId,
      });
    } catch (err) {
      setLocalError(String(err));
    } finally {
      setLocalBusy(false);
    }
  }

  const statusBadgeText =
    isRunning
      ? "Running..."
      : status === "pending"
      ? "Confirmation required"
      : status === "approved"
      ? `Approved · Exit ${exitCode ?? 0}`
      : status === "cancelled"
      ? "Cancelled"
      : status === "expired"
      ? "Expired"
      : status === "superseded"
      ? "Superseded"
      : `Failed${exitCode != null ? ` · Exit ${exitCode}` : ""}`;

  return (
    <div
      className={`p0-confirm-card p0-confirm-${status} ${
        compact ? "p0-confirm-compact" : ""
      }`}
      data-tts-ignore="true"
      role="region"
      aria-label="Action confirmation"
    >
      <div className="p0-confirm-header">
        <span className="p0-confirm-title">{reason || "Confirm local action"}</span>
        <span className={`p0-confirm-badge is-${isRunning ? "running" : status}`}>
          {statusBadgeText}
        </span>
      </div>

      <pre className="p0-confirm-cmd">
        <code>{command}</code>
      </pre>

      <div className="p0-confirm-wd">
        Directory: <code>{displayWorkingDir}</code>
      </div>

      {(isPending || isRunning) && (
        <div className="p0-confirm-actions">
          <button
            type="button"
            className="p0-confirm-approve"
            disabled={isRunning}
            onClick={() => void handleApproveClick()}
          >
            {isRunning ? "Running..." : "Approve & Run"}
          </button>
          <button
            type="button"
            className="p0-confirm-cancel"
            disabled={isRunning}
            onClick={() => void handleCancelClick()}
          >
            Cancel
          </button>
        </div>
      )}

      {mergedError && <div className="p0-confirm-error">{mergedError}</div>}

      {output && output.trim().length > 0 && (
        <div className="p0-confirm-output-wrap">
          <button
            type="button"
            className="p0-confirm-output-toggle"
            onClick={() => setShowOutput((s) => !s)}
          >
            {showOutput ? "Hide output" : "Show output"}
          </button>
          {showOutput && <pre className="p0-confirm-output">{output}</pre>}
        </div>
      )}
    </div>
  );
}
