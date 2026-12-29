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
   * not by the model. Shown in the chat but left out of what is sent to the model.
   */
  localAction?: boolean;
}

export interface StoredChatThread {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: UiChatMessage[];
}

export interface ChatThreadSummary {
  id: string;
  title: string;
  preview: string;
  updatedAt: number;
  messageCount: number;
  hasDocuments: boolean;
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

export interface LogicalRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface NormalizedRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FrontmostAppMetadata {
  name: string;
  pid: number;
  bundleId?: string;
  windowTitle?: string;
  windowBounds?: LogicalRect;
}

export interface UiElement {
  id: number;
  role: string;
  label: string;
  bounds: LogicalRect;
  normBounds: NormalizedRect;
  source: "ax" | "ocr";
  focused?: boolean;
  isSecure?: boolean;
}

export interface UiInspectionResult {
  app: FrontmostAppMetadata;
  monitor: MonitorLogicalBounds;
  elements: UiElement[];
  accessibilityTrusted: boolean;
  usedOcrFallback: boolean;
  axElementCount: number;
  uiSignature: string;
  inspectedAtMs: number;
}

export type OverlayStyle = "guide" | "pilot" | "confirm" | string;

export interface OverlayTargetPayload {
  monitorBounds: MonitorLogicalBounds;
  rect?: LogicalRect | null;
  label?: string | null;
  stepText?: string | null;
  style: OverlayStyle;
  updatedAtMs: number;
}

export interface SetOfMarkCapturePayload {
  imageDataUrl: string;
  imageWidth: number;
  imageHeight: number;
  compactIndex: string;
  taggedCount: number;
  ui: UiInspectionResult;
  capturedAtMs: number;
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
}

export interface VoiceTranscriptPayload {
  windowLabel: string;
  text: string;
  isFinal: boolean;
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

/** Result of pressing an on-screen element after the user asked for it ("click it"). */
export interface ElementActivationResult {
  ok: boolean;
  method: "accessibility_press" | "mouse_click" | "press_unconfirmed" | "none" | string;
  reason?:
    | "accessibility_permission"
    | "covered_by_local_desk"
    | "covered_by_other_window"
    | "disabled"
    | "invalid_target"
    | "unsupported_platform"
    | "not_allowed"
    | "failed"
    | string;
}
