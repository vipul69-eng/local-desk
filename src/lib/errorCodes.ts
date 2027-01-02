import type { FriendlyError } from "../types";

/**
 * Errors from the app's backend that the window explains to the user start with a stable code in
 * brackets, e.g. "[download_network] Connection stalled…". The window matches on the code, never
 * on the wording, so a chat error can't be mistaken for a download problem.
 */
export type ErrorCode =
  | "paused"
  | "download_busy"
  | "download_network"
  | "download_http"
  | "download_corrupt"
  | "disk"
  | "not_installed"
  | "engine_missing"
  | "sidecar_start"
  | "stream_interrupted";

const CODE_PATTERN = /^\[([a-z_]+)\]\s*/;

export function parseErrorCode(raw: string): { code: string | null; message: string } {
  const match = CODE_PATTERN.exec(raw);
  if (!match) return { code: null, message: raw };
  return { code: match[1], message: raw.slice(match[0].length) };
}

/** The message without its code, for places that show backend errors as they are. */
export function stripErrorCode(raw: string): string {
  return parseErrorCode(raw).message;
}

const SUMMARIES: Record<ErrorCode, string> = {
  paused: "Setup paused. Click Continue to pick up where you left off.",
  download_busy: "Setup is already downloading.",
  download_network:
    "Couldn't reach the download server. Check your Wi-Fi connection and click Continue — your progress is saved.",
  download_http:
    "The download server didn't accept the request. Please try again in a few minutes — your progress is saved.",
  download_corrupt:
    "A downloaded file didn't pass its integrity check and was reset. Click Try Again to download it again.",
  disk: "Local Desk couldn't save files to your disk. Make sure about 3.5 GB is free, then try again.",
  not_installed: "The assistant isn't fully installed yet. Finish the setup download first.",
  engine_missing: "The local assistant engine could not be started on this device.",
  sidecar_start: "Couldn't start the model. Restart Local Desk.",
  stream_interrupted:
    "The assistant stopped while replying. Please try again — if it keeps happening, restart Local Desk.",
};

export function toFriendlyError(raw: string): FriendlyError {
  const { code, message } = parseErrorCode(raw);
  const summary =
    code !== null && Object.prototype.hasOwnProperty.call(SUMMARIES, code)
      ? SUMMARIES[code as ErrorCode]
      : "Something interrupted the assistant. Please try again in a moment.";
  return { summary, detail: message };
}
