export type ServerStatus = "stopped" | "starting" | "ready" | "sleeping" | "error";

export type AssistantModeId = "everyday" | "quick" | "detailed" | "writing";

export interface LanguageOption {
  code: string;
  name: string;
}

export interface AttachedFile {
  id: string;
  name: string;
  content: string;
  sizeLabel: string;
}

export interface AppBootstrap {
  model_ready: boolean;
  total_bytes: number;
  downloaded_bytes: number;
  server_status: ServerStatus;
  last_error: string | null;
  /** Set when the Quick Bar keyboard shortcut couldn't be registered (usually taken by another app). */
  shortcut_warning?: string | null;
}

export interface ChatThreadListing {
  threads: ChatThreadSummary[];
  /** Files that couldn't be read; they were moved to `chats/unreadable`. */
  unreadable: string[];
}

export interface DownloadProgressPayload {
  downloaded: number;
  total: number;
  speed_bps: number;
  status: "downloading" | "verifying" | "paused" | "ready" | "error";
  message?: string | null;
}

export interface SidecarStatusPayload {
  status: ServerStatus;
  message?: string | null;
}

export interface ChatStreamPayload {
  request_id: string;
  delta: string;
  done: boolean;
  error?: string | null;
}

export interface ToolActivityPayload {
  request_id: string;
  step_id: string;
  label: string;
  status: "running" | "done";
}

export interface ToolStep {
  stepId: string;
  label: string;
  status: "running" | "done";
}

export interface FriendlyError {
  summary: string;
  detail: string;
}

export interface UiChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  attachments?: string[];
  images?: string[];
  screenApp?: string;
  toolSteps?: ToolStep[];
  /**
   * Written by the app itself after carrying out a screen command ("show me…", "click…"),
   * not by the model. Shown in the chat, and sent to the model only as a note on the next
   * user message, never as the model's own words.
   */
  localAction?: boolean;
  /** Assistant reply the user cut off (Stop, a new question, talking over it). Keeps its partial text. */
  interrupted?: boolean;
  /** User message whose reply never came because the request failed. */
  failed?: boolean;
  /** User message that came from the microphone rather than the keyboard. */
  fromVoice?: boolean;
  /** When the message was added, in milliseconds since the epoch. */
  createdAt?: number;
  locatedFiles?: LocatedFileChip[];
  terminalConfirmation?: TerminalConfirmationState;
}

/**
 * One message as sent to `send_chat_stream`. `note` is context the app writes itself (turns it
 * handled on its own, steps the assistant took last time); the backend shows it to the model as
 * an app note, never as the user's words, and never feeds it to safety checks.
 */
export interface ApiChatMessage {
  role: "user" | "assistant";
  content: string;
  images: string[];
  interrupted?: boolean;
  note?: string;
}

export interface StoredChatThread {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: UiChatMessage[];
  /** Set by the backend; goes up with every write. Missing in files from older versions. */
  revision?: number;
}

export interface ChatThreadSummary {
  id: string;
  title: string;
  preview: string;
  updatedAt: number;
  messageCount: number;
  hasDocuments: boolean;
  revision: number;
}

export interface TimerUpdatePayload {
  id: number;
  label: string;
  remaining_secs: number;
  done: boolean;
}

export interface IndexedDocument {
  docId: string;
  fileName: string;
  sha256: string;
  pageCount: number;
  chunkCount: number;
  totalChars: number;
  addedAt: string;
  outline?: string[];
}

export interface ArchivedAttachment extends IndexedDocument {
  path: string;
  indexed: boolean;
}

export interface RagProgressPayload {
  threadId: string;
  fileName: string;
  stage: "parsing" | "embedding" | "ready" | "error" | "ocr";
  completedChunks: number;
  totalChunks: number;
  message?: string | null;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  images?: string[];
}

export interface MonitorLogicalBounds {
  x: number;
  y: number;
  width: number;
  height: number;
  scaleFactor: number;
}

export interface ScreenPermissions {
  screenRecording: boolean;
  accessibility: boolean;
  platform: string;
}

export interface ScreenCapturePayload {
  imageDataUrl: string;
  imageWidth: number;
  imageHeight: number;
  monitor: MonitorLogicalBounds;
  frontmostApp: string;
  windowTitle?: string | null;
  ocrText?: string | null;
  capturedAtMs: number;
}

export interface ScreenTurnContext {
  frontmostApp?: string | null;
  windowTitle?: string | null;
  ocrText?: string | null;
  capturedAtMs?: number | null;
}

export interface QuickBarShownPayload {
  capture?: ScreenCapturePayload | null;
  permissionMissing?: boolean;
  error?: string | null;
}

export type VoicePhase =
  | "idle"
  | "listening"
  | "capturing"
  | "thinking"
  | "creating"
  | "speaking"
  | "muted";

export interface VoiceStatus {
  nativeSttSupported: boolean;
  nativeTtsSupported: boolean;
  micPermission: boolean;
  speechPermission: boolean;
  micStatus?: string;
  speechStatus?: string;
  onDeviceSttAvailable: boolean;
  platform: string;
  /** Who turns speech into text: a local Whisper model, the OS recognizer, or the WebView's. */
  sttEngine?: "whisper" | "system" | "browser";
  /** The fields below only mean something when `sttEngine` is "whisper". */
  whisperEngineAvailable?: boolean;
  whisperModelReady?: boolean;
  whisperModelName?: string;
  whisperModelBytes?: number;
}

export interface VoiceTranscriptPayload {
  windowLabel: string;
  text: string;
  isFinal: boolean;
  engine?: "whisper" | "system";
  /** Whisper: the assistant was speaking while this was recorded, so it may be its own voice. */
  duringTts?: boolean;
  /** Whisper: the user had already been recognised as interrupting. */
  userUnlocked?: boolean;
  /** Whisper: recorded through the echo-cancelling microphone path. */
  echoCancelled?: boolean;
  /** Whisper: how much of the recording was actual sound, in milliseconds. */
  voicedMs?: number;
}

/** What voice chat still needs before a local Whisper model can transcribe. */
export type SpeechSetupNeed = "engine-missing" | "model-missing";

export interface SpeechModelProgress {
  downloaded: number;
  total: number;
  status: "downloading" | "verifying" | "ready" | "cancelled" | "error";
  message?: string | null;
}

export interface VoiceLevelPayload {
  windowLabel: string;
  level: number;
}

export interface VoiceTtsStatePayload {
  windowLabel: string;
  speaking: boolean;
}

export interface VoiceErrorPayload {
  windowLabel: string;
  message: string;
}

export interface ChatAttachmentsChangedPayload {
  threadId: string;
  requestId: string;
  attachedNames: string[];
  previewImages: string[];
}

export interface AssistantConfig {
  searxngUrl?: string | null;
  allowOnlineTools: boolean;
  assistantMode: AssistantModeId;
  languageCode: string;
  userName?: string | null;
}

export interface AssistantPreferencesPatch {
  allowOnlineTools?: boolean;
  assistantMode?: AssistantModeId;
  languageCode?: string;
  userName?: string;
}

export interface LocatedFileChip {
  fileName: string;
  path: string;
  displayPath: string;
  sizeBytes: number;
  modifiedAt?: string;
}

export interface ChatFilesLocatedPayload {
  threadId: string;
  requestId: string;
  files: LocatedFileChip[];
}

export type TerminalConfirmationStatus =
  | "pending"
  | "running"
  | "approved"
  | "cancelled"
  | "expired"
  | "superseded"
  | "failed";

export interface TerminalConfirmationState {
  confirmationId: string;
  threadId: string;
  command: string;
  workingDir: string;
  displayWorkingDir: string;
  reason: string;
  expiresAtMs: number;
  status: TerminalConfirmationStatus;
  exitCode?: number | null;
  output?: string | null;
  error?: string | null;
}

export interface TerminalConfirmationPayload {
  confirmationId: string;
  threadId: string;
  requestId: string;
  command: string;
  workingDir: string;
  displayWorkingDir: string;
  reason: string;
  expiresAtMs: number;
}

export interface TerminalConfirmationResolvedPayload {
  confirmationId: string;
  threadId: string;
  status: "approved" | "cancelled" | "expired" | "failed";
  exitCode?: number | null;
  output?: string | null;
  error?: string | null;
}

export interface TerminalExecutionResult {
  confirmationId: string;
  threadId: string;
  command: string;
  displayWorkingDir: string;
  exitCode?: number | null;
  output: string;
  truncated: boolean;
  permissionDenied: boolean;
  timedOut: boolean;
  friendlyError?: string | null;
}


