import type { CSSProperties } from "react";
import type { SpeechModelProgress, SpeechSetupNeed } from "../types";

interface SpeechSetupBannerProps {
  /** What voice chat still needs, or `null` when it is ready. */
  need: SpeechSetupNeed | null;
  /** Set while the speech model is downloading. */
  progress: SpeechModelProgress | null;
  /** Size of the speech model in bytes, when known. */
  modelBytes: number;
  onDownload: () => void;
  onCancelDownload: () => void;
  onDismiss: () => void;
  /** Class for the secondary button, so the banner matches the window it sits in. */
  secondaryButtonClassName?: string;
  style?: CSSProperties;
}

function megabytes(bytes: number): number {
  return Math.max(1, Math.round(bytes / 1_000_000));
}

/**
 * Voice chat's one-time setup for local speech recognition (Whisper): download progress the
 * first time voice is used, a retry if that download failed, or a note on platforms where it
 * is not available.
 */
export function SpeechSetupBanner({
  need,
  progress,
  modelBytes,
  onDownload,
  onCancelDownload,
  onDismiss,
  secondaryButtonClassName = "quickbar-text-btn",
  style,
}: SpeechSetupBannerProps) {
  if (!need && !progress) return null;

  if (progress) {
    const total = progress.total > 0 ? progress.total : modelBytes;
    const percent =
      total > 0 ? Math.min(100, Math.floor((progress.downloaded / total) * 100)) : 0;
    const detail =
      progress.status === "verifying"
        ? "Checking the download…"
        : total > 0
          ? `${percent}% of ${megabytes(total)} MB. Voice chat starts when this is done.`
          : "Starting…";

    return (
      <div
        className="quickbar-permission-banner"
        role="status"
        aria-label="Speech model download"
        style={style}
      >
        <div className="quickbar-permission-copy">
          <strong>Downloading the speech model</strong>
          <span>{detail}</span>
        </div>
        <div className="quickbar-permission-actions">
          <button type="button" className={secondaryButtonClassName} onClick={onCancelDownload}>
            Cancel
          </button>
        </div>
      </div>
    );
  }

  if (need === "engine-missing") {
    return (
      <div
        className="quickbar-permission-banner"
        role="region"
        aria-label="Speech recognition setup"
        style={style}
      >
        <div className="quickbar-permission-copy">
          <strong>Local speech recognition is not available here</strong>
          <span>Voice chat with Whisper runs on macOS in this version of Local Desk.</span>
        </div>
        <div className="quickbar-permission-actions">
          <button type="button" className={secondaryButtonClassName} onClick={onDismiss}>
            OK
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      className="quickbar-permission-banner"
      role="region"
      aria-label="Speech recognition setup"
      style={style}
    >
      <div className="quickbar-permission-copy">
        <strong>The speech model could not be downloaded</strong>
        <span>
          Voice chat needs it once
          {modelBytes > 0 ? ` (${megabytes(modelBytes)} MB)` : ""}. Speech is understood on this
          computer; your audio is not sent anywhere.
        </span>
      </div>
      <div className="quickbar-permission-actions">
        <button type="button" className="quickbar-perm-primary" onClick={onDownload}>
          Try again
        </button>
        <button type="button" className={secondaryButtonClassName} onClick={onDismiss}>
          Not now
        </button>
      </div>
    </div>
  );
}
