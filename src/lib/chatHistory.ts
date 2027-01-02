// Turns the conversation the chat shows into the history sent to the model, the same way in
// both windows. Pure functions with no React or Tauri, so `node --test` can check them.
//
// What the model must be able to rely on:
// - Messages stay in the order they happened. Nothing is merged; when a question got no reply,
//   the backend puts a short stand-in reply after it.
// - A reply the user cut off is marked, so the model knows the user did not hear the rest.
// - Turns the app answered itself (screen commands) and the steps the assistant took are passed
//   as an app note on the next user message, never as the model's own words. If they were sent
//   as assistant text the model would copy them ("Done, … is clicked") instead of using its tools.
import type { ApiChatMessage, ToolStep, UiChatMessage } from "../types";

/** Longest app note attached to one user message. A note is context, not a transcript. */
export const NOTE_MAX_CHARS = 600;

/**
 * Two spoken messages this close together, with no reply text in between, are one sentence the
 * speech detector split at a pause.
 */
export const VOICE_CONTINUATION_MS = 3000;

const LOCAL_REQUEST_MAX_CHARS = 120;
const LOCAL_REPLY_MAX_CHARS = 200;
const STEP_LABEL_MAX_CHARS = 100;

function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

function clip(text: string, max: number): string {
  const flat = oneLine(text);
  if (flat.length <= max) return flat;
  return `${flat.slice(0, Math.max(0, max - 1)).trimEnd()}…`;
}

function asSentence(text: string): string {
  return /[.!?…]$/.test(text) ? text : `${text}.`;
}

function hasText(message: UiChatMessage): boolean {
  return message.content.trim().length > 0;
}

/**
 * Joins the parts of one note on a single line. When they do not fit, the oldest whole parts go
 * first, because the most recent context matters most for the next answer.
 */
function joinNote(parts: string[]): string | undefined {
  const kept = parts.map(oneLine).filter((part) => part.length > 0);
  while (kept.length > 1 && kept.join(" ").length > NOTE_MAX_CHARS) {
    kept.shift();
  }
  if (kept.length === 0) return undefined;
  return clip(kept.join(" "), NOTE_MAX_CHARS);
}

function describeLocalExchange(request: string | null, reply: string | null): string | null {
  const req = request ? clip(request, LOCAL_REQUEST_MAX_CHARS) : "";
  const rep = reply ? clip(reply, LOCAL_REPLY_MAX_CHARS) : "";
  if (req && rep) return asSentence(`Earlier the app itself handled "${req}": ${rep}`);
  if (req) return `Earlier the app itself handled "${req}".`;
  if (rep) return asSentence(`Earlier the app itself said: ${rep}`);
  return null;
}

function describeToolSteps(steps: ToolStep[] | undefined): string | null {
  const labels = (steps ?? [])
    .filter((step) => step.status === "done")
    .map((step) => clip(step.label, STEP_LABEL_MAX_CHARS))
    .filter((label) => label.length > 0);
  if (labels.length === 0) return null;
  return asSentence(`In your previous reply you did: ${labels.join("; ")}`);
}

/**
 * Builds the messages for `send_chat_stream`.
 *
 * `prior` is the conversation before the new turn, without the new user message and without the
 * empty reply placeholder. The result ends with `current` as the newest user message.
 *
 * On a screen turn the current screenshot is the only image the model gets (older ones would
 * confuse which screen it is looking at), and earlier user messages asked about a screen say
 * which app was on it.
 */
export function buildHistoryForApi(
  prior: UiChatMessage[],
  current: { content: string; images: string[] },
  opts: { isScreenTurn: boolean }
): ApiChatMessage[] {
  const out: ApiChatMessage[] = [];
  // Context waiting for the next real user message.
  let pendingNotes: string[] = [];
  // The user side of a turn the app handled itself, waiting for the app's answer.
  let localRequest: string | null = null;

  const flushLocalRequest = () => {
    if (localRequest === null) return;
    const described = describeLocalExchange(localRequest, null);
    if (described) pendingNotes.push(described);
    localRequest = null;
  };

  const takeNote = (): string | undefined => {
    const note = joinNote(pendingNotes);
    pendingNotes = [];
    return note;
  };

  for (const message of prior) {
    if (message.localAction) {
      if (message.role === "user") {
        flushLocalRequest();
        localRequest = message.content;
      } else {
        const described = describeLocalExchange(localRequest, message.content);
        if (described) pendingNotes.push(described);
        localRequest = null;
      }
      continue;
    }
    flushLocalRequest();

    if (message.role === "assistant") {
      // What the assistant did is passed on even when it wrote nothing (a click with no words),
      // so the next turn still knows it acted.
      const steps = describeToolSteps(message.toolSteps);
      if (steps) pendingNotes.push(steps);
      if (!hasText(message)) continue;
      out.push({
        role: "assistant",
        content: message.content,
        images: opts.isScreenTurn ? [] : message.images ?? [],
        ...(message.interrupted ? { interrupted: true } : {}),
      });
      continue;
    }

    const hadImages = (message.images?.length ?? 0) > 0;
    if (!hasText(message) && !hadImages) continue;
    const prefix =
      opts.isScreenTurn && message.screenApp ? `[Earlier screen: ${message.screenApp}] ` : "";
    const note = takeNote();
    out.push({
      role: "user",
      content: `${prefix}${message.content}`,
      images: opts.isScreenTurn ? [] : message.images ?? [],
      ...(note ? { note } : {}),
    });
  }
  flushLocalRequest();

  const note = takeNote();
  out.push({
    role: "user",
    content: current.content,
    images: current.images,
    ...(note ? { note } : {}),
  });
  return out;
}

/**
 * True when a new spoken message continues the previous one: the speech detector cut one
 * sentence in two at a pause, so the halves belong in one turn. Otherwise the model would get
 * the first half as an unanswered question and answer only the second half.
 *
 * `prev` is the last message of the conversation once empty reply placeholders are removed. When
 * the earlier message already got reply text (or the assistant took steps), that reply is the
 * last message and this returns false.
 *
 * Callers then replace prev's bubble with "prev next" and send that as the single newest user
 * turn.
 */
export function isVoiceContinuation(
  prev: UiChatMessage | undefined,
  nextFromVoice: boolean,
  nowMs: number
): boolean {
  if (!nextFromVoice || !prev) return false;
  if (prev.role !== "user" || !prev.fromVoice || prev.localAction || prev.failed) return false;
  if (typeof prev.createdAt !== "number" || !Number.isFinite(prev.createdAt)) return false;
  const gap = nowMs - prev.createdAt;
  return gap >= 0 && gap <= VOICE_CONTINUATION_MS;
}
