import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  currentMonitor,
  getCurrentWindow,
  LogicalSize,
  PhysicalPosition,
  type Monitor,
} from "@tauri-apps/api/window";
import {
  useLocalVoice,
  type VoiceFinalMeta,
  type VoiceInterruptInfo,
} from "../hooks/useLocalVoice";
import { isAppEchoTurn, useScreenActions } from "../hooks/useScreenActions";
import { buildHistoryForApi, isVoiceContinuation } from "../lib/chatHistory";
import { parseScreenIntent, screenReplies } from "../lib/screenActions";
import type {
  ChatStreamPayload,
  QuickBarShownPayload,
  ScreenAgentAction,
  ScreenAgentStep,
  ScreenCapturePayload,
  ScreenPermissions,
  ScreenTurnContext,
  StoredChatThread,
  ToolActivityPayload,
  UiChatMessage,
} from "../types";
import { ActivitySteps, TypingDots } from "./ActivitySteps";
import { MarkdownMessage } from "./MarkdownMessage";
import { SpeechSetupBanner } from "./SpeechSetupBanner";
import { VoiceLiveBar } from "./VoiceLiveBar";

const QUICK_WIDTH = 640;
const VOICE_PANEL_WIDTH = 360;
const VOICE_PANEL_HEIGHT = 260;
const VOICE_OPTIONS_WIDTH = 640;
const VOICE_WAVE_BARS = [0.28, 0.48, 0.72, 0.95, 0.68, 0.42, 0.82, 0.54, 0.32];
const SEE_SCREEN_STORAGE_KEY = "local_desk_quickbar_see_screen";

type QuickBarIconName =
  | "screen"
  | "mic"
  | "speaker"
  | "speakerOff"
  | "refresh"
  | "globe"
  | "pin"
  | "open"
  | "close"
  | "send"
  | "stop"
  | "check"
  | "loading"
  | "chevronDown";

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
      {name === "screen" && (
        <>
          <rect x="2.5" y="3.75" width="19" height="13.5" rx="2.2" />
          <path d="M8.5 20.25h7M12 17.25v3" />
          <path d="M8.2 10.5s1.6-2.4 3.8-2.4 3.8 2.4 3.8 2.4-1.6 2.4-3.8 2.4-3.8-2.4-3.8-2.4Z" />
          <circle cx="12" cy="10.5" r="1.1" fill="currentColor" />
        </>
      )}
      {name === "mic" && (
        <>
          <rect x="9" y="3" width="6" height="11" rx="3" />
          <path d="M5 11a7 7 0 0 0 14 0" />
          <path d="M12 18v3M8.5 21h7" />
        </>
      )}
      {name === "speaker" && (
        <>
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
          <path d="M15.5 8.5a5 5 0 0 1 0 7" />
          <path d="M18.8 5.8a9 9 0 0 1 0 12.4" />
        </>
      )}
      {name === "speakerOff" && (
        <>
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
          <path d="m22 9-6 6M16 9l6 6" />
        </>
      )}
      {name === "refresh" && (
        <>
          <path d="M20 11a8 8 0 1 0 2 5.3" />
          <path d="M20 4v7h-7" />
        </>
      )}
      {name === "globe" && (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M3 12h18" />
          <path d="M12 3a14.5 14.5 0 0 1 0 18 14.5 14.5 0 0 1 0-18" />
        </>
      )}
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
      {name === "chevronDown" && <path d="m6 9 6 6 6-6" />}
    </svg>
  );
}

function readInitialSeeScreen(): boolean {
  try {
    return localStorage.getItem(SEE_SCREEN_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

function stripBase64DataUrls(text: string): string {
  return text.replace(/data:image\/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+/g, "").trim();
}

function formatScreenDisplayLabel(cap: ScreenCapturePayload, maxTitleChars = 40): string {
  const app = cap.frontmostApp?.trim() || "Desktop";
  const title = cap.windowTitle?.trim();
  if (!title || title.toLowerCase() === app.toLowerCase()) {
    return app;
  }
  const clipped =
    title.length > maxTitleChars ? `${title.slice(0, maxTitleChars).trimEnd()}…` : title;
  return `${app} — ${clipped}`;
}

/** The app part of a label made by formatScreenDisplayLabel ("Mail — Re: invoice" -> "Mail"). */
function appNameOnly(label: string): string {
  return label.split(" — ")[0].trim() || label;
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

/**
 * "No", "never mind", "stop", "cancel": the user is calling off what is in progress, so it must
 * not wait behind a screen command that is still running.
 */
function isDismissOrStop(text: string): boolean {
  if (parseScreenIntent(text)?.kind === "dismiss") return true;
  const s = text
    .toLowerCase()
    .replace(/[.!?…,]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return /^(?:(?:please|ok|okay|hey|no) )?(?:stop|wait|hold on|hang on|pause|cancel|forget it|never ?mind)(?: (?:it|that|this|please))?$/.test(
    s
  );
}

/** First words that take back or redirect what the assistant is doing ("no, the other one"). */
const CORRECTION_FIRST_WORDS = new Set([
  "no",
  "nope",
  "wait",
  "actually",
  "sorry",
  "not",
  "instead",
  "stop",
  "cancel",
]);

/** The user is correcting the request in progress, so it must not finish first. */
function isCorrection(text: string): boolean {
  const first = text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}' ]+/gu, " ")
    .trim()
    .split(/\s+/)[0];
  return CORRECTION_FIRST_WORDS.has(first ?? "");
}

/**
 * Leaves out assistant placeholders that never got any text or steps. `keepId` is the reply
 * still being written, which must stay even while it is empty.
 */
function dropEmptyReplies(list: UiChatMessage[], keepId: string | null): UiChatMessage[] {
  return list.filter(
    (m) =>
      m.id === keepId ||
      m.content.trim().length > 0 ||
      (m.images?.length ?? 0) > 0 ||
      (m.role === "assistant" && (m.toolSteps?.length ?? 0) > 0)
  );
}

function lastAssistantOf(list: UiChatMessage[]): UiChatMessage | undefined {
  for (let i = list.length - 1; i >= 0; i -= 1) {
    if (list[i].role === "assistant") return list[i];
  }
  return undefined;
}

/**
 * A request that ended in an error. A reply that already said something stays, marked as cut
 * off, so the next request tells the model it was never finished and it is not read aloud as
 * if it were whole (same as the main window). An empty reply is taken out unless it did
 * something, and the question is marked as never answered.
 */
function markRequestFailed(list: UiChatMessage[], assistantId: string): UiChatMessage[] {
  const idx = list.findIndex((m) => m.id === assistantId && m.role === "assistant");
  if (idx < 0) return list;
  if (list[idx].content.trim().length > 0) {
    const cut = list.slice();
    cut[idx] = { ...list[idx], interrupted: true };
    return cut;
  }
  const next = list.slice();
  if ((next[idx].toolSteps?.length ?? 0) === 0) next.splice(idx, 1);
  // The question sits right before its reply: nothing else is added while a request is active.
  const userIdx = idx - 1;
  if (userIdx >= 0 && next[userIdx].role === "user") {
    next[userIdx] = { ...next[userIdx], failed: true };
  }
  return next;
}

/** A request that is still being prepared (the screen is being read), not yet sent. */
interface PreparingTurn {
  turn: number;
  text: string;
  fromVoice: boolean;
  createdAt: number;
  /** It is meant to act on the screen (See screen is on), so spoken words queue behind it. */
  screenActions: boolean;
}

/** Spoken words waiting for the screen-actions request in progress to finish. */
interface QueuedVoiceWords {
  text: string;
  /** When the latest of these words came in. */
  lastAt: number;
}

/** How long a spoken request waits for a screen command that is still running. */
const LOCAL_COMMAND_WAIT_MS = 8000;
/**
 * How long spoken words wait for a request that is acting on the screen before they cut it off.
 * Talking while the assistant clicks or scrolls must not cancel the step it is about to take.
 */
const SCREEN_TURN_QUEUE_MS = 15_000;
/** How often queued words look whether that request is done. */
const SCREEN_TURN_POLL_MS = 100;

function sleep(ms: number): Promise<void> {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

/** Resolves to true when `promise` has not settled within `ms`. */
function timedOut(promise: Promise<void>, ms: number): Promise<boolean> {
  return new Promise<boolean>((resolve) => {
    const timer = setTimeout(() => resolve(true), ms);
    void promise.then(() => {
      clearTimeout(timer);
      resolve(false);
    });
  });
}

type InterruptSpeech =
  /** Stop the cut-off reply's audio and never read the rest of it. */
  | "abandon"
  /** The same, for a spoken interruption: the microphone keeps the user's words. */
  | "barge-in"
  /** The voice hook already silenced it (it is the one asking to interrupt). */
  | "silenced";

export function QuickBarView() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<UiChatMessage[]>([]);
  const [pendingImages, setPendingImages] = useState<{ id: string; dataUrl: string }[]>([]);
  const [allowOnline, setAllowOnline] = useState(true);
  const [seeScreen, setSeeScreen] = useState<boolean>(readInitialSeeScreen);
  const [screenCapture, setScreenCapture] = useState<ScreenCapturePayload | null>(null);
  const [screenDismissed, setScreenDismissed] = useState(false);
  const [isCapturingScreen, setIsCapturingScreen] = useState(false);
  const [permissionMissing, setPermissionMissing] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  /** A request is being prepared (local screen command, screen capture) and not sent yet. */
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [showFullChat, setShowFullChat] = useState(false);
  const [copied, setCopied] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  const threadIdRef = useRef<string>(crypto.randomUUID());
  const createdAtRef = useRef<number>(Date.now());
  const activeReqRef = useRef<string | null>(null);
  const messagesRef = useRef<UiChatMessage[]>([]);
  const pendingImagesRef = useRef(pendingImages);
  const pinnedRef = useRef(false);
  const streamingRef = useRef(false);
  const seeScreenRef = useRef(seeScreen);
  const screenCaptureRef = useRef<ScreenCapturePayload | null>(screenCapture);
  const screenDismissedRef = useRef(screenDismissed);
  const isCapturingScreenRef = useRef(isCapturingScreen);
  const lastCaptureAtRef = useRef<number>(0);
  const permissionMissingRef = useRef(permissionMissing);
  const allowOnlineRef = useRef(allowOnline);
  const ttsEnabledLatestRef = useRef(false);
  const prepareSpeechRef = useRef<(msgId: string) => void>(() => {});
  /** voice.abandonTurn, reachable from callbacks that are created before the voice hook. */
  const abandonTurnRef = useRef<(messageId?: string, opts?: { forBargeIn?: boolean }) => void>(
    () => {}
  );
  const voiceEndCallRef = useRef<() => Promise<void>>(async () => {});
  const openingSettingsRef = useRef(false);
  /** A click can move focus to the other app; keep the bar (and its reply) visible until then. */
  const keepOpenUntilRef = useRef(0);
  /** The turn whose screen command set keepOpenUntilRef, so an older one cannot reset it. */
  const keepOpenTurnRef = useRef<number | null>(null);
  /** The turn showing "looking at your screen", so an older one cannot take it down. */
  const capturingTurnRef = useRef<number | null>(null);
  /** The assistant changed something on screen (click, typing, key, scroll, app) in this reply. */
  const agentClickedReqRef = useRef<string | null>(null);
  /**
   * When the assistant last asked the user for a go-ahead ("Should I click Delete all?"). Every
   * question Rust leaves open for a later "yes" comes with a "confirm" event.
   */
  const approvalAskedAtRef = useRef(0);
  /**
   * The id of the last request sent with screen tools (allowScreenActions). While it is the
   * active request, spoken words queue behind it instead of cutting it off.
   */
  const screenActionsReqRef = useRef<string | null>(null);
  /** Spoken words queued behind a screen-actions request; joined if more come in meanwhile. */
  const queuedVoiceRef = useRef<QueuedVoiceWords | null>(null);
  /**
   * Bumped by every new turn and by every stop. Anything a turn was waiting for (a local screen
   * command, a screen capture) is dropped when it comes back to a different number.
   */
  const turnSeqRef = useRef(0);
  /** Bumped only when the user stops or closes, so queued spoken requests are dropped too. */
  const stopEpochRef = useRef(0);
  const submittingRef = useRef(false);
  const preparingRef = useRef<PreparingTurn | null>(null);
  /** Settles when the local screen command in progress ("click Export") is finished. */
  const localInFlightRef = useRef<Promise<void> | null>(null);
  /** The turn that started the command in `localInFlightRef`. */
  const localInFlightTurnRef = useRef(0);
  /** The pending "hide the bar if the user has not come back" timer. */
  const blurHideTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const voicePanelOriginalPositionRef = useRef<PhysicalPosition | null>(null);
  const voicePanelMonitorRef = useRef<Monitor | null>(null);
  const voicePanelPositionGenerationRef = useRef(0);
  /** Spoken fragments from before See screen was switched are never joined with later words. */
  const seeScreenChangedAtRef = useRef(0);

  const {
    handleUtterance: handleScreenUtterance,
    applyAgentAction,
    clear: clearScreenActions,
    supersede: supersedeScreenActions,
  } = useScreenActions();
  const applyAgentActionRef = useRef(applyAgentAction);
  applyAgentActionRef.current = applyAgentAction;
  const clearScreenActionsRef = useRef(clearScreenActions);
  clearScreenActionsRef.current = clearScreenActions;
  const supersedeScreenActionsRef = useRef(supersedeScreenActions);
  supersedeScreenActionsRef.current = supersedeScreenActions;
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  pendingImagesRef.current = pendingImages;
  pinnedRef.current = pinned;
  streamingRef.current = isStreaming;
  seeScreenRef.current = seeScreen;
  screenCaptureRef.current = screenCapture;
  screenDismissedRef.current = screenDismissed;
  isCapturingScreenRef.current = isCapturingScreen;
  permissionMissingRef.current = permissionMissing;
  allowOnlineRef.current = allowOnline;

  const applyFreshCapture = useCallback((captured: ScreenCapturePayload) => {
    screenCaptureRef.current = captured;
    lastCaptureAtRef.current = captured.capturedAtMs || Date.now();
    screenDismissedRef.current = false;
    setScreenDismissed(false);
    setScreenCapture(captured);
  }, []);

  /**
   * Every change to the conversation goes through here, so `messagesRef` is always the list
   * that was last set. (A ref written inside a setState updater can lag behind and later
   * overwrite newer messages.)
   */
  const updateMessages = useCallback((fn: (prev: UiChatMessage[]) => UiChatMessage[]) => {
    const next = fn(messagesRef.current);
    messagesRef.current = next;
    setMessages(next);
  }, []);

  const setSubmitting = useCallback((value: boolean) => {
    submittingRef.current = value;
    setIsSubmitting(value);
  }, []);

  /** Shows "looking at your screen" for this turn. */
  const startCaptureIndicator = useCallback((turn: number) => {
    capturingTurnRef.current = turn;
    setIsCapturingScreen(true);
    isCapturingScreenRef.current = true;
  }, []);

  /** Takes the indicator down, unless a newer turn has put up its own since. */
  const stopCaptureIndicator = useCallback((turn: number) => {
    if (capturingTurnRef.current !== turn) return;
    capturingTurnRef.current = null;
    setIsCapturingScreen(false);
    isCapturingScreenRef.current = false;
  }, []);

  /**
   * Ends the turn in progress: the reply being written, or the request still being prepared.
   * Only this window's own request is stopped; a reply in the main window carries on.
   */
  const interruptActiveStream = useCallback(
    (opts: { speech?: InterruptSpeech } = {}) => {
      // Anything the turn was still waiting for (a capture, a screen command) is dropped when
      // it comes back, and spoken requests queued behind it are dropped too.
      turnSeqRef.current += 1;
      stopEpochRef.current += 1;
      queuedVoiceRef.current = null;
      const preparing = preparingRef.current;
      preparingRef.current = null;
      const wasSubmitting = submittingRef.current;
      if (wasSubmitting) setSubmitting(false);
      // A request still being prepared has not been added to the conversation yet, and the
      // input was already cleared. Its words stay as what the user said (the backend stubs the
      // missing reply), the same as a superseded spoken request. (Words that sounded like the
      // app's own voice never get this far.) No duplicate is possible: preparingRef is cleared
      // in the same step that adds the question when the request is sent.
      if (wasSubmitting && preparing && preparing.text) {
        updateMessages((prev) => [
          ...dropEmptyReplies(prev, activeReqRef.current),
          {
            id: crypto.randomUUID(),
            role: "user",
            content: preparing.text,
            fromVoice: preparing.fromVoice,
            createdAt: preparing.createdAt,
          },
        ]);
      }
      if (wasSubmitting && localInFlightRef.current) {
        // A screen command the app runs itself ("click Export") is part of the request being
        // prepared. It must not press anything after Stop, and later spoken requests must not
        // wait for it. (A newer turn has already superseded a command left over from before.)
        clearScreenActionsRef.current();
        localInFlightRef.current = null;
        // The user's screen command already moved on from any "Should I…?" the assistant left
        // open, and once stopped it can no longer forget that itself. Forgotten now, before any
        // newer request can ask its own question. (A spoken "stop" or "end call" comes here
        // without going through handleStop. Barge-ins and continuations never reach this
        // block: they cut off only a reply being written, never a local command.)
        void invoke("forget_screen_approval").catch(() => {});
      }

      const cancelledId = activeReqRef.current;
      activeReqRef.current = null;
      streamingRef.current = false;
      setIsStreaming(false);
      if (!cancelledId) return;

      void invoke("stop_chat_stream", { requestId: cancelledId }).catch(() => {});
      const speech = opts.speech ?? "abandon";
      if (speech !== "silenced") {
        // The rest of a reply the user cut off must never be read aloud.
        abandonTurnRef.current(cancelledId, { forBargeIn: speech === "barge-in" });
      }

      // What was already written stays, marked as cut off, so the next request tells the model
      // it was interrupted. An empty reply goes; the question stays and is sent as unanswered.
      updateMessages((prev) =>
        prev.flatMap((m) => {
          if (m.id !== cancelledId || m.role !== "assistant") return [m];
          if (m.content.trim().length === 0 && (m.toolSteps?.length ?? 0) === 0) return [];
          return [{ ...m, interrupted: true }];
        })
      );
    },
    [setSubmitting, updateMessages]
  );

  /** Adds a turn the app answered itself (a screen command), and reads the answer aloud. */
  const appendLocalExchange = useCallback(
    (userText: string, replyText: string, fromVoice: boolean) => {
      const assistantId = crypto.randomUUID();
      prepareSpeechRef.current(assistantId);

      updateMessages((prev) => [
        ...dropEmptyReplies(prev, activeReqRef.current),
        {
          id: crypto.randomUUID(),
          role: "user",
          content: userText,
          localAction: true,
          fromVoice,
          createdAt: Date.now(),
        },
        { id: assistantId, role: "assistant", content: replyText, localAction: true },
      ]);
      setErrorText(null);
    },
    [updateMessages]
  );

  const submitPrompt = useCallback(
    async (rawPrompt: string, fromVoice: boolean, voiceMeta?: VoiceFinalMeta) => {
      let text = rawPrompt.trim();
      let arrivedAt = Date.now();

      // The microphone picked up the app's own voice: the audio was recorded while it was
      // speaking (or just after), and the words are what it was saying. They were never the
      // user's, so they are dropped before anything else: no message, no request, nothing cut
      // off, no approval forgotten, nothing said back. They are never sent on with the screen
      // tools taken away either: a real command that repeats the reply's words would then only
      // be answered in words.
      if (fromVoice && text && isAppEchoTurn(text, voiceMeta)) return;

      /** A request that acts on the screen is being prepared or answered right now. */
      const screenTurnBusy = (): boolean =>
        (streamingRef.current &&
          activeReqRef.current !== null &&
          activeReqRef.current === screenActionsReqRef.current) ||
        (submittingRef.current && preparingRef.current?.screenActions === true);

      // Set when a stuck screen command was given up on: these words replace it at once.
      let gaveUpOnLocalCommand = false;

      if (!fromVoice) {
        // One typed turn at a time: Enter and the send button do nothing while a request is
        // being prepared or answered. A background screen refresh does not count.
        if (streamingRef.current || submittingRef.current) return;
      } else if (localInFlightRef.current && !isDismissOrStop(text)) {
        // A short screen command ("click Export") is still running. Let it finish first, so a
        // follow-up like "thanks" does not cancel a click the user asked for. "No", "never
        // mind" and "stop" go ahead at once and call it off. A command that never finishes (an
        // app that stopped responding) holds this request back for a few seconds at most; the
        // turn below then supersedes it, so it can no longer press anything.
        const stopEpoch = stopEpochRef.current;
        while (localInFlightRef.current) {
          const waitingFor: Promise<void> = localInFlightRef.current;
          const gaveUp: boolean = await timedOut(waitingFor, LOCAL_COMMAND_WAIT_MS);
          // The user pressed Stop or closed the bar meanwhile: this request goes too.
          if (stopEpochRef.current !== stopEpoch) return;
          // Only the stuck command is given up on; a newer one that started meanwhile is waited for.
          if (gaveUp && localInFlightRef.current === waitingFor) {
            // The turn below supersedes the stuck command before it can forget a question the
            // assistant left open, which it had moved on from. Forgotten here, before these
            // words reach the assistant, so an "ok" now cannot answer that older question.
            // Not when a newer turn already superseded it: the question is then that turn's.
            if (localInFlightTurnRef.current === turnSeqRef.current) {
              void invoke("forget_screen_approval").catch(() => {});
            }
            // It can no longer act once the turn below supersedes it. Let go of it now, so
            // neither these words nor later ones wait for it, and the shortcut does not answer
            // "one moment" while it is stuck.
            localInFlightRef.current = null;
            clearScreenActionsRef.current();
            gaveUpOnLocalCommand = true;
            break;
          }
        }
      }

      // Nothing to send: no words, no pasted image and no screen to look at.
      const wantsScreen = () =>
        seeScreenRef.current &&
        !permissionMissingRef.current &&
        (fromVoice || !screenDismissedRef.current);
      let screenWanted = wantsScreen();
      if (!text && pendingImagesRef.current.length === 0 && !screenWanted) return;

      if (fromVoice) {
        // Talking while the assistant is acting on the screen must not cancel the click or
        // scroll it is about to make. The new words wait for that request to finish (at most
        // SCREEN_TURN_QUEUE_MS) and are sent after it. Not for "no", "stop" or a correction,
        // which cut it off at once, or for the rest of a sentence whose first half is still
        // being prepared or has had no reply yet, which is joined with it below as before.
        if (text && !gaveUpOnLocalCommand && !isDismissOrStop(text) && !isCorrection(text)) {
          const queued = queuedVoiceRef.current;
          if (queued) {
            // Words are already waiting for the same request: these follow them.
            queued.text = `${queued.text} ${text}`.trim();
            queued.lastAt = arrivedAt;
            return;
          }
          const preparing = preparingRef.current;
          const continuesPreparing = Boolean(
            submittingRef.current &&
              preparing &&
              preparing.text &&
              preparing.createdAt >= seeScreenChangedAtRef.current &&
              isVoiceContinuation(
                {
                  id: "",
                  role: "user",
                  content: preparing.text,
                  fromVoice: preparing.fromVoice,
                  createdAt: preparing.createdAt,
                },
                true,
                arrivedAt
              )
          );
          // The same for a screen request already sent whose reply has not begun: no text, no
          // step, nothing done on screen. The user was still talking when its first half went,
          // so it is cut off below and both halves go as one request, as before. Otherwise the
          // model would act on half a sentence and get the rest later as a new request.
          const activeId = activeReqRef.current;
          const shown = messagesRef.current;
          const activeReply = shown[shown.length - 1];
          const activeAsk = shown[shown.length - 2];
          const continuesSent = Boolean(
            streamingRef.current &&
              activeId !== null &&
              activeId === screenActionsReqRef.current &&
              agentClickedReqRef.current !== activeId &&
              activeReply &&
              activeReply.id === activeId &&
              activeReply.role === "assistant" &&
              activeReply.content.trim().length === 0 &&
              (activeReply.toolSteps?.length ?? 0) === 0 &&
              activeAsk &&
              isVoiceContinuation(activeAsk, true, arrivedAt) &&
              !activeAsk.localAction &&
              (activeAsk.images?.length ?? 0) === 0 &&
              (activeAsk.createdAt ?? 0) >= seeScreenChangedAtRef.current
          );
          if (screenTurnBusy() && !continuesPreparing && !continuesSent) {
            const mine: QueuedVoiceWords = { text, lastAt: arrivedAt };
            queuedVoiceRef.current = mine;
            const queuedAt = arrivedAt;
            const stopEpoch = stopEpochRef.current;
            const giveUpAt = Date.now() + SCREEN_TURN_QUEUE_MS;
            while (screenTurnBusy() && Date.now() < giveUpAt) {
              await sleep(SCREEN_TURN_POLL_MS);
              if (queuedVoiceRef.current !== mine || stopEpochRef.current !== stopEpoch) break;
            }
            // Stopped, closed, or called off by a correction meanwhile: these words go too.
            if (queuedVoiceRef.current !== mine || stopEpochRef.current !== stopEpoch) return;
            if (approvalAskedAtRef.current >= queuedAt) {
              // The request asked "Should I click Delete all?" after these words were spoken,
              // so they cannot answer it: a queued "ok" must not approve it. Forgotten before
              // the words reach the assistant (awaited, so it lands before send_chat_stream).
              // A question asked before they came in stays, as for any spoken words.
              await invoke("forget_screen_approval").catch(() => {});
              if (queuedVoiceRef.current !== mine || stopEpochRef.current !== stopEpoch) return;
            }
            queuedVoiceRef.current = null;
            text = mine.text;
            arrivedAt = mine.lastAt;
            // See screen may have been switched meanwhile. If the request is still going after
            // the longest wait, it is superseded below, the same as for any spoken words.
            screenWanted = wantsScreen();
          }
        } else {
          // "No", "stop" or a correction also calls off words queued before it.
          queuedVoiceRef.current = null;
        }

        if (streamingRef.current) {
          // Talking over a reply that is being written cuts it off.
          interruptActiveStream({ speech: "barge-in" });
        } else if (submittingRef.current && !localInFlightRef.current) {
          // An earlier request is still being prepared (its screen is being read). The newer
          // words win, and the earlier ones stay in the conversation as what the user said.
          const superseded = preparingRef.current;
          preparingRef.current = null;
          turnSeqRef.current += 1;
          if (superseded && superseded.text) {
            updateMessages((prev) => [
              ...dropEmptyReplies(prev, activeReqRef.current),
              {
                id: crypto.randomUUID(),
                role: "user",
                content: superseded.text,
                fromVoice: superseded.fromVoice,
                createdAt: superseded.createdAt,
              },
            ]);
          }
        }

        // The user was still talking: the earlier fragment got no reply yet, so both are one
        // request. Never joined with an image, across a See screen switch, or with "no" /
        // "stop". (Words that sounded like the app's own voice never get this far.)
        const prev = messagesRef.current[messagesRef.current.length - 1];
        if (
          prev &&
          text &&
          !isDismissOrStop(text) &&
          isVoiceContinuation(prev, true, arrivedAt) &&
          !prev.localAction &&
          (prev.images?.length ?? 0) === 0 &&
          (prev.createdAt ?? 0) >= seeScreenChangedAtRef.current
        ) {
          text = `${prev.content} ${text}`.trim();
          updateMessages((list) => list.filter((m) => m.id !== prev.id));
        }
      }

      const turn = ++turnSeqRef.current;
      setSubmitting(true);
      preparingRef.current = {
        turn,
        text,
        fromVoice,
        createdAt: arrivedAt,
        screenActions: screenWanted,
      };
      setInput("");
      // An error from an earlier request does not belong under this one, even while it is
      // still being prepared or if it ends early.
      setErrorText(null);
      if (blurHideTimerRef.current) {
        clearTimeout(blurHideTimerRef.current);
        blurHideTimerRef.current = null;
      }
      // A slower screen command from an earlier turn must not act or draw after this one.
      supersedeScreenActionsRef.current();
      if (!fromVoice) {
        // A typed request: the previous reply stops talking. (Spoken ones already cut it off.)
        abandonTurnRef.current(lastAssistantOf(messagesRef.current)?.id);
      }

      try {
        // Follow-ups about what is already outlined ("click it", "yes", "the other one") and
        // the plainest requests ("click Export" with exactly one Export on screen) are carried
        // out right here, without waiting for the model. Everything else falls through to the
        // assistant below, which works out from the user's words what to click, type, scroll
        // or open.
        if (text && pendingImagesRef.current.length === 0) {
          if (screenWanted) {
            let handledLocally = false;
            if (parseScreenIntent(text) !== null) {
              // Show "looking at your screen" while the screen is read, same as a capture.
              keepOpenTurnRef.current = turn;
              keepOpenUntilRef.current = Number.POSITIVE_INFINITY;
              startCaptureIndicator(turn);
              const localRun = handleScreenUtterance(text, { meta: voiceMeta });
              const settled = localRun.then(
                () => undefined,
                () => undefined
              );
              localInFlightRef.current = settled;
              localInFlightTurnRef.current = turn;
              try {
                const outcome = await localRun;
                handledLocally = outcome.handled;
                // Handled but not a turn of the user's (a likely echo of the app's own voice,
                // "one moment", a replaced command): dropped. Nothing is recorded or said, and
                // an approval the assistant asked for stays.
                if (outcome.handled && outcome.userTurn && turn === turnSeqRef.current) {
                  // Whatever the app did or answered itself, an approval the assistant asked
                  // for earlier is spent. A later "ok" must not press anything. Only for the
                  // turn that is still current: a stale one (stopped, or overtaken by a newer
                  // request) must not wipe a question the newer request has just asked.
                  // interruptActiveStream forgets when it cancels a local command, a request
                  // that gives up waiting on a stuck one forgets before it goes on, and a newer
                  // request takes or clears the slot itself.
                  void invoke("forget_screen_approval").catch(() => {});
                  if (outcome.reply) appendLocalExchange(text, outcome.reply, fromVoice);
                }
              } catch {
                handledLocally = false;
              } finally {
                if (localInFlightRef.current === settled) localInFlightRef.current = null;
                if (keepOpenTurnRef.current === turn) {
                  keepOpenTurnRef.current = null;
                  keepOpenUntilRef.current = handledLocally ? Date.now() + 1500 : 0;
                }
                stopCaptureIndicator(turn);
              }
            }
            if (handledLocally) return;
            // Stopped, or a newer request came in, while the screen was being read.
            if (turn !== turnSeqRef.current) return;
          } else if (!seeScreenRef.current) {
            const intent = parseScreenIntent(text);
            const wantsClick =
              intent !== null &&
              (intent.kind === "click" || intent.kind === "click-pending") &&
              intent.saidClick;
            if (wantsClick) {
              void invoke("forget_screen_approval").catch(() => {});
              appendLocalExchange(text, screenReplies.needsSeeScreen(), fromVoice);
              return;
            }
          }
        }

        // Read again: See screen may have been switched off while a screen command ran.
        const wantsLiveScreen =
          seeScreenRef.current &&
          !permissionMissingRef.current &&
          (fromVoice || !screenDismissedRef.current);

        let activeScreen = wantsLiveScreen ? screenCaptureRef.current : null;

        // Always grab a fresh screen + high-res OCR snapshot on spoken turns and any turn >450ms
        // after initial hotkey capture, so navigating tabs in Safari or switching apps is reflected immediately.
        if (wantsLiveScreen) {
          const ageMs = activeScreen ? Date.now() - activeScreen.capturedAtMs : Infinity;
          if (fromVoice || !activeScreen || ageMs > 450) {
            startCaptureIndicator(turn);
            try {
              const fresh = await invoke<ScreenCapturePayload>("capture_active_screen", {
                includeOcr: true,
              });
              if (turn === turnSeqRef.current) {
                activeScreen = fresh;
                applyFreshCapture(fresh);
              }
            } catch (err) {
              const msg = String(err);
              if (msg.toLowerCase().includes("permission")) {
                setPermissionMissing(true);
                permissionMissingRef.current = true;
                activeScreen = null;
                setScreenCapture(null);
                screenCaptureRef.current = null;
              }
            } finally {
              stopCaptureIndicator(turn);
            }
          }
        }
        // Stopped, or a newer request came in, while the screen was being captured.
        if (turn !== turnSeqRef.current) return;
        // See screen switched off during the capture: the screen is not sent.
        if (!seeScreenRef.current) activeScreen = null;

        const imgsSnapshot = pendingImagesRef.current;
        if (!text && imgsSnapshot.length === 0 && !activeScreen) {
          return;
        }

        setErrorText(null);

        const isScreenTurn = Boolean(activeScreen);
        const promptText =
          text ||
          (isScreenTurn
            ? "Explain what is currently on my screen."
            : "Analyze the attached image(s).");

        const currentTurnImages =
          isScreenTurn && activeScreen
            ? [activeScreen.imageDataUrl]
            : imgsSnapshot.map((img) => img.dataUrl);

        const screenContext: ScreenTurnContext | null =
          isScreenTurn && activeScreen
            ? {
                frontmostApp: activeScreen.frontmostApp,
                windowTitle: activeScreen.windowTitle ?? null,
                ocrText: activeScreen.ocrText ?? null,
                capturedAtMs: activeScreen.capturedAtMs,
              }
            : null;

        const screenBadgeLabel =
          isScreenTurn && activeScreen ? formatScreenDisplayLabel(activeScreen, 44) : undefined;

        const userMsg: UiChatMessage = {
          id: crypto.randomUUID(),
          role: "user",
          content: promptText,
          images: !isScreenTurn && currentTurnImages.length > 0 ? currentTurnImages : undefined,
          screenApp: screenBadgeLabel,
          fromVoice,
          createdAt: arrivedAt,
        };
        const assistantId = crypto.randomUUID();
        const assistantPlaceholder: UiChatMessage = {
          id: assistantId,
          role: "assistant",
          content: "",
          toolSteps: [],
        };

        // In a turn about the screen the assistant gets tools to operate it: click, type, press
        // keys, scroll, switch apps. That depends only on See screen and the snapshot. Words
        // that sounded like the app's own voice were dropped before they got here; a turn is
        // never sent with its tools taken away because of a suspected echo.
        const allowScreenActions = isScreenTurn;

        // The conversation so far, in order. Turns the app answered itself, and steps the
        // assistant took, travel as app notes rather than as anyone's words.
        const prior = dropEmptyReplies(messagesRef.current, null);
        const historyForApi = buildHistoryForApi(
          prior,
          { content: promptText, images: currentTurnImages },
          { isScreenTurn }
        );

        setPendingImages([]);
        pendingImagesRef.current = [];
        prepareSpeechRef.current(assistantId);
        agentClickedReqRef.current = null;
        activeReqRef.current = assistantId;
        // Spoken words queue behind this request while it is the active one (see submitPrompt).
        screenActionsReqRef.current = allowScreenActions ? assistantId : null;
        streamingRef.current = true;
        setIsStreaming(true);
        preparingRef.current = null;
        setSubmitting(false);
        updateMessages(() => [...prior, userMsg, assistantPlaceholder]);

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
            allowOnlineTools: allowOnlineRef.current,
            responseStyle: "quick",
            language: "English",
            userName: storedUserName || null,
            screenContext,
            voiceMode: fromVoice || ttsEnabledLatestRef.current,
            allowScreenActions,
          });
        } catch (err) {
          // Only the request on screen reports its error. One the user already stopped or
          // replaced must not show up under a newer turn.
          if (activeReqRef.current === assistantId) {
            activeReqRef.current = null;
            streamingRef.current = false;
            setIsStreaming(false);
            setErrorText(String(err));
            updateMessages((prev) => markRequestFailed(prev, assistantId));
          }
        }
      } finally {
        if (preparingRef.current?.turn === turn) preparingRef.current = null;
        if (turn === turnSeqRef.current && submittingRef.current) setSubmitting(false);
      }
    },
    [
      appendLocalExchange,
      applyFreshCapture,
      handleScreenUtterance,
      interruptActiveStream,
      setSubmitting,
      startCaptureIndicator,
      stopCaptureIndicator,
      updateMessages,
    ]
  );

  const lastMsg = messages.length > 0 ? messages[messages.length - 1] : null;
  const hasStreamingText = Boolean(
    isStreaming && lastMsg?.role === "assistant" && lastMsg.content.length > 0
  );
  const activeToolLabel =
    isStreaming && lastMsg?.role === "assistant"
      ? lastMsg.toolSteps?.find((s) => s.status === "running")?.label ?? null
      : null;

  const voice = useLocalVoice({
    windowLabel: "quick-bar",
    languageName: "English",
    isStreaming,
    isCapturingScreen,
    hasStreamingText,
    isTurnPending: isSubmitting,
    onFinalTranscript: (transcript: string, meta?: VoiceFinalMeta) => {
      void submitPrompt(transcript, true, meta);
    },
    // The voice hook asks for this when the user talks over a reply, says "stop" or "wait", or
    // ends the call; it has already silenced its own speech. Those cut the request off at once.
    // A spoken request it accepted ("utterance") comes to submitPrompt right after this, which
    // decides: never cut off for the app's own echo, and a request acting on the screen is cut
    // off only by a correction (otherwise the words wait for it). Called with nothing, it cuts
    // off at once, as before.
    onInterruptStream: (info?: VoiceInterruptInfo) => {
      if (info?.kind === "utterance") return;
      interruptActiveStream({ speech: "silenced" });
    },
  });

  ttsEnabledLatestRef.current = voice.ttsEnabled || voice.isCallActive;
  prepareSpeechRef.current = voice.prepareTurnForSpeech;
  abandonTurnRef.current = voice.abandonTurn;
  voiceEndCallRef.current = voice.endCall;

  /** This window has a voice call, its microphone, or its own speech running. */
  const voiceActiveRef = useRef(false);
  voiceActiveRef.current = voice.isCallActive || voice.isListening || voice.isSpeaking;

  /**
   * Ends whatever the bar is doing: the reply being written or the request being prepared,
   * outlines on screen, an approval the assistant asked for, and this window's voice. Used
   * whenever the bar is closed, hidden or reset.
   */
  const endTurn = useCallback((): Promise<void> => {
    if (streamingRef.current || submittingRef.current) interruptActiveStream();
    // Spoken words still waiting for a screen request that has just finished go too.
    queuedVoiceRef.current = null;
    clearScreenActionsRef.current();
    // A "Should I…?" asked in this conversation must not be answered by a "yes" in the next one
    // (a new chat in place does not hide the bar or send anything that would clear it).
    void invoke("forget_screen_approval").catch(() => {});
    // cancel_voice_listening and stop_speaking act on the app-wide microphone and voice. End
    // them only when this window has a call or is speaking, or hiding the bar would cut off the
    // main window's call or read-aloud. (Rust's hide paths already stop this window's own voice.)
    if (!voiceActiveRef.current) return Promise.resolve();
    return voiceEndCallRef.current();
  }, [interruptActiveStream]);
  const endTurnRef = useRef(endTurn);
  endTurnRef.current = endTurn;

  /** Stop / Cancel: ends the turn and silences the reply that was being read aloud. */
  const handleStop = () => {
    const activeId = activeReqRef.current;
    const lastAssistantId = lastAssistantOf(messagesRef.current)?.id;
    interruptActiveStream();
    // The user called the request off and nothing replaces it, so a "Should I…?" the assistant
    // left open must not be answered by a later "yes". (Rust leaves the question alone for a
    // stopped request, because a barge-in or voice continuation that replaces it needs it; that
    // path goes through interruptActiveStream, never through here. Esc and X forget in endTurn.)
    void invoke("forget_screen_approval").catch(() => {});
    // While a request was only being prepared, the previous reply may still be talking.
    if (!activeId || lastAssistantId !== activeId) abandonTurnRef.current(lastAssistantId);
  };

  const refreshScreenCapture = useCallback(
    async (promptPermission = false) => {
      if (isCapturingScreenRef.current) return;
      setIsCapturingScreen(true);
      isCapturingScreenRef.current = true;
      setErrorText(null);
      try {
        const perms = await invoke<ScreenPermissions>("check_screen_permissions", {
          prompt: promptPermission,
        });
        if (!perms.screenRecording) {
          setPermissionMissing(true);
          permissionMissingRef.current = true;
          setScreenCapture(null);
          screenCaptureRef.current = null;
          return;
        }

        setPermissionMissing(false);
        permissionMissingRef.current = false;
        const captured = await invoke<ScreenCapturePayload>("capture_active_screen", {
          includeOcr: true,
        });
        applyFreshCapture(captured);
      } catch (err) {
        const msg = String(err);
        if (msg.toLowerCase().includes("permission")) {
          setPermissionMissing(true);
          permissionMissingRef.current = true;
          setScreenCapture(null);
          screenCaptureRef.current = null;
        } else {
          setErrorText(msg);
        }
      } finally {
        // A request that started reading the screen meanwhile takes its own indicator down.
        if (capturingTurnRef.current === null) {
          setIsCapturingScreen(false);
          isCapturingScreenRef.current = false;
        }
      }
    },
    [applyFreshCapture]
  );

  useEffect(() => {
    document.documentElement.classList.add("quickbar-transparent");
    document.body.classList.add("quickbar-transparent");

    invoke("set_quick_bar_see_screen", { enabled: seeScreenRef.current }).catch(() => {});

    const onStorage = (e: StorageEvent) => {
      if (e.key === "local_desk_theme") {
        document.documentElement.dataset.theme = e.newValue === "dark" ? "dark" : "light";
      }
    };
    window.addEventListener("storage", onStorage);

    return () => {
      window.removeEventListener("storage", onStorage);
      document.documentElement.classList.remove("quickbar-transparent");
      document.body.classList.remove("quickbar-transparent");
    };
  }, []);

  // Auto-size the OS window for the compact bar, voice flow, screen strip, or chat pane.
  useEffect(() => {
    const hasConversation = messages.length > 0 || Boolean(errorText) || Boolean(voice.voiceError);
    const hasImages = pendingImages.length > 0;
    const showScreenPermBanner = seeScreen && permissionMissing;
    const showVoicePermBanner = Boolean(voice.missingPermission);
    const showSpeechSetupBanner = Boolean(voice.speechSetup || voice.speechModelProgress);
    const showScreenBar = seeScreen && !permissionMissing;
    const showVoiceLiveBar = voice.phase !== "idle";

    let targetWidth = QUICK_WIDTH;
    let targetHeight = 124;
    if (voice.isCallActive) {
      targetWidth = optionsOpen ? VOICE_OPTIONS_WIDTH : VOICE_PANEL_WIDTH;
      targetHeight = VOICE_PANEL_HEIGHT;
    } else {
      if (optionsOpen) targetHeight += 320;
      if (hasConversation) {
        targetHeight = showVoiceLiveBar ? 545 : 510;
      } else {
        if (showScreenPermBanner) targetHeight += 72;
        if (showVoicePermBanner) targetHeight += 74;
        if (showSpeechSetupBanner) targetHeight += 88;
        if (showScreenBar) targetHeight += 52;
        if (showVoiceLiveBar) targetHeight += 56;
        if (hasImages) targetHeight += 64;
      }
    }

    getCurrentWindow()
      .setSize(new LogicalSize(targetWidth, targetHeight))
      .catch((error) => console.error("Could not resize Quick View", error));
  }, [
    messages.length,
    optionsOpen,
    pendingImages.length,
    errorText,
    seeScreen,
    permissionMissing,
    screenCapture,
    screenDismissed,
    isCapturingScreen,
    voice.missingPermission,
    voice.speechSetup,
    voice.speechModelProgress,
    voice.phase,
    voice.isCallActive,
    voice.voiceError,
  ]);

  useEffect(() => {
    const generation = ++voicePanelPositionGenerationRef.current;
    const window = getCurrentWindow();

    if (!voice.isCallActive) {
      const originalPosition = voicePanelOriginalPositionRef.current;
      voicePanelOriginalPositionRef.current = null;
      voicePanelMonitorRef.current = null;
      if (originalPosition) {
        void window
          .setPosition(originalPosition)
          .catch((error) => console.error("Could not restore Quick View position", error));
      }
      return;
    }

    void (async () => {
      try {
        if (!voicePanelOriginalPositionRef.current || !voicePanelMonitorRef.current) {
          const [originalPosition, monitor] = await Promise.all([
            window.outerPosition(),
            currentMonitor(),
          ]);
          if (generation !== voicePanelPositionGenerationRef.current) return;
          voicePanelOriginalPositionRef.current ??= originalPosition;
          voicePanelMonitorRef.current ??= monitor;
        }

        const monitor = voicePanelMonitorRef.current;
        if (!monitor) return;

        const scale = monitor.scaleFactor;
        const edge = Math.round(12 * scale);
        const panelWidth = Math.round(
          (optionsOpen ? VOICE_OPTIONS_WIDTH : VOICE_PANEL_WIDTH) * scale
        );
        const x = Math.max(
          monitor.workArea.position.x + edge,
          monitor.workArea.position.x + monitor.workArea.size.width - panelWidth - edge
        );
        const panelHeight = Math.round(VOICE_PANEL_HEIGHT * scale);
        const y = Math.max(
          monitor.workArea.position.y + edge,
          monitor.workArea.position.y + monitor.workArea.size.height - panelHeight - edge
        );
        await window.setPosition(new PhysicalPosition(x, y));
      } catch (error) {
        console.error("Could not position compact voice panel", error);
      }
    })();
  }, [optionsOpen, voice.isCallActive]);

  useEffect(() => {
    if (messages.length > 0) {
      scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, showFullChat]);

  // Stream completed clauses into TTS during active turns. A reply the user cut off is never
  // read any further.
  useEffect(() => {
    if ((!voice.ttsEnabled && !voice.isCallActive) || messages.length === 0) return;
    const last = messages[messages.length - 1];
    if (last.role === "assistant" && last.content && !last.interrupted) {
      voice.feedAssistantStream(last.content, !isStreaming, last.id);
    }
  }, [messages, isStreaming, voice.ttsEnabled, voice.isCallActive, voice.feedAssistantStream]);

  useEffect(() => {
    let disposed = false;
    let focusRefreshTimer: ReturnType<typeof setTimeout> | null = null;
    let voiceScreenRefreshTimer: ReturnType<typeof setTimeout> | null = null;
    const unsubs: Array<() => void> = [];

    // Keep Quick Bar open while Live Voice Chat is active so you can navigate other apps!
    // And while a request is being prepared or answered: it may act on the screen, and the
    // user must be able to see it and press Stop.
    const mayAutoHide = () =>
      !pinnedRef.current &&
      !streamingRef.current &&
      !submittingRef.current &&
      !voiceActiveRef.current &&
      !openingSettingsRef.current;

    // Hides the bar a little later if the user has not come back to it. Only for the turn that
    // asked for it, and only once that turn is done: when a newer turn starts, the bar stays.
    const scheduleDeferredHide = (delayMs: number) => {
      const turnAtSchedule = turnSeqRef.current;
      if (blurHideTimerRef.current) clearTimeout(blurHideTimerRef.current);
      const fire = () => {
        blurHideTimerRef.current = null;
        if (disposed || turnSeqRef.current !== turnAtSchedule) return;
        if (streamingRef.current || submittingRef.current) {
          // That turn is still going; look again once it has had time to finish.
          blurHideTimerRef.current = setTimeout(fire, 1500);
          return;
        }
        if (!document.hasFocus() && mayAutoHide()) {
          clearScreenActionsRef.current();
          void invoke("hide_quick_bar");
        }
      };
      blurHideTimerRef.current = setTimeout(fire, delayMs);
    };

    const scheduleVoiceScreenRefresh = () => {
      if (voiceScreenRefreshTimer) clearTimeout(voiceScreenRefreshTimer);
      voiceScreenRefreshTimer = setTimeout(() => {
        voiceScreenRefreshTimer = null;
        if (!disposed && voiceActiveRef.current && seeScreenRef.current) {
          void refreshScreenCapture(false);
        }
      }, 350);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        void endTurnRef.current();
        void invoke("hide_quick_bar");
      }
    };
    window.addEventListener("keydown", onKeyDown);

    async function wireEvents() {
      const unShown = await listen<QuickBarShownPayload | null>("quick-bar-shown", (e) => {
        if (disposed) return;
        const payload = e.payload;

        if (seeScreenRef.current && payload) {
          if (payload.permissionMissing) {
            setPermissionMissing(true);
            permissionMissingRef.current = true;
            setScreenCapture(null);
            screenCaptureRef.current = null;
          } else if (payload.capture) {
            setPermissionMissing(false);
            permissionMissingRef.current = false;
            applyFreshCapture(payload.capture);
            setErrorText(null);
          } else if (payload.error) {
            setErrorText(payload.error);
          } else {
            void refreshScreenCapture(false);
          }
        }

        setTimeout(() => inputRef.current?.focus(), 30);
      });
      if (disposed) return unShown();
      unsubs.push(unShown);

      // The bar was hidden (hotkey, Esc, closed, or handed over to the main window). Rust has
      // already stopped this window's requests; nothing here may go on acting or talking with
      // no bar and no Stop button in sight.
      const unHidden = await listen<null>("quick-bar-hidden", () => {
        if (disposed) return;
        void endTurnRef.current();
      });
      if (disposed) return unHidden();
      unsubs.push(unHidden);

      const unFocus = await getCurrentWindow().onFocusChanged(({ payload: focused }) => {
        if (disposed) return;
        if (focused) {
          if (seeScreenRef.current && permissionMissingRef.current) {
            void refreshScreenCapture(false);
          } else if (
            seeScreenRef.current &&
            !permissionMissingRef.current &&
            !screenDismissedRef.current &&
            !streamingRef.current
          ) {
            // Refresh the preview pill when clicking back into a pinned / voice-active Quick Bar
            // after navigating to another Safari tab or application.
            if (focusRefreshTimer) clearTimeout(focusRefreshTimer);
            focusRefreshTimer = setTimeout(() => {
              if (
                !disposed &&
                seeScreenRef.current &&
                !permissionMissingRef.current &&
                !screenDismissedRef.current &&
                !streamingRef.current &&
                !isCapturingScreenRef.current &&
                Date.now() - lastCaptureAtRef.current > 1200
              ) {
                void refreshScreenCapture(false);
              }
            }, 180);
          }
          void voice.checkPermissions(false);
          return;
        }
        if (Date.now() < keepOpenUntilRef.current) {
          // Focus left because the app just clicked something for the user. Leave the reply up
          // for a moment, then tidy away if they have not come back to the bar.
          scheduleDeferredHide(4500);
          return;
        }

        if (!focused && mayAutoHide()) {
          clearScreenActionsRef.current();
          void invoke("hide_quick_bar");
        }
      });
      if (disposed) return unFocus();
      unsubs.push(unFocus);

      const unTool = await listen<ToolActivityPayload>("chat-tool-activity", (e) => {
        if (disposed) return;
        const { request_id, step_id, label, status } = e.payload;
        const isActive = activeReqRef.current === request_id;
        // A screen step that was under way when the user cut the reply off still finishes (Rust
        // never drops one halfway). Its result is recorded on the cut-off reply, so the next
        // turn's app note says what was really done. A step that ended as "Stopped" (the fixed
        // label of a screen tool that saw the stop before acting) did nothing.
        if (!isActive && (status !== "done" || label === "Stopped")) return;

        updateMessages((prev) =>
          prev.map((m) => {
            if (m.id !== request_id) return m;
            const steps = m.toolSteps ?? [];
            const exists = steps.some((s) => s.stepId === step_id);
            // A late result only completes a step the reply already shows; it never adds one.
            if (!isActive && !exists) return m;
            const updated = exists
              ? steps.map((s) => (s.stepId === step_id ? { stepId: step_id, label, status } : s))
              : [...steps, { stepId: step_id, label, status }];
            return { ...m, toolSteps: updated };
          })
        );
      });
      if (disposed) return unTool();
      unsubs.push(unTool);

      // The assistant pointed at or pressed something on screen with its tools.
      const unAgent = await listen<ScreenAgentAction>("screen-agent-action", (e) => {
        if (disposed) return;
        const action = e.payload;
        // Noted even for a reply no longer shown: forgetting a question too often is safe.
        if (action.kind === "confirm") approvalAskedAtRef.current = Date.now();
        if (activeReqRef.current !== action.requestId || !seeScreenRef.current) {
          // It belongs to a reply the user has since stopped. Take down the outline that was
          // put up for the click; there is nothing to show for it any more.
          if (action.kind === "clicked" || action.kind === "failed") {
            void invoke("clear_overlay").catch(() => {});
          }
          return;
        }
        if (action.kind === "clicked") agentClickedReqRef.current = action.requestId;
        void applyAgentActionRef.current(action);
        if (action.kind === "clicked") scheduleVoiceScreenRefresh();
      });
      if (disposed) return unAgent();
      unsubs.push(unAgent);

      // The assistant typed, pressed a key, scrolled or opened an app.
      const unStep = await listen<ScreenAgentStep>("screen-agent-step", (e) => {
        if (disposed) return;
        const step = e.payload;
        if (step.kind === "confirm") approvalAskedAtRef.current = Date.now();
        if (activeReqRef.current !== step.requestId) return;
        if (step.kind === "confirm") {
          // It is asking about a key press. An older outline must not turn the user's "yes"
          // into a click on something else; the answer goes back to the assistant.
          clearScreenActionsRef.current();
        } else {
          agentClickedReqRef.current = step.requestId;
          scheduleVoiceScreenRefresh();
        }
      });
      if (disposed) return unStep();
      unsubs.push(unStep);

      const unStream = await listen<ChatStreamPayload>("chat-stream", (e) => {
        if (disposed) return;
        const { request_id, delta, done, error } = e.payload;
        if (activeReqRef.current !== request_id) return;

        if (delta) {
          updateMessages((prev) =>
            prev.map((m) => (m.id === request_id ? { ...m, content: m.content + delta } : m))
          );
        }
        if (error) setErrorText(error);
        if (done) {
          activeReqRef.current = null;
          streamingRef.current = false;
          setIsStreaming(false);
          // A request that ended in an error with nothing said: the question stays unanswered.
          if (error) updateMessages((prev) => markRequestFailed(prev, request_id));

          const agentClicked = agentClickedReqRef.current === request_id;
          if (agentClicked) {
            agentClickedReqRef.current = null;
            // The click may have moved focus to the other app, which normally hides the bar.
            // Leave the reply up for a while, then tidy away if the user has not come back.
            scheduleDeferredHide(8000);
          }
        }
      });
      if (disposed) return unStream();
      unsubs.push(unStream);
    }

    void wireEvents();
    return () => {
      disposed = true;
      if (focusRefreshTimer) clearTimeout(focusRefreshTimer);
      if (blurHideTimerRef.current) {
        clearTimeout(blurHideTimerRef.current);
        blurHideTimerRef.current = null;
      }
      if (voiceScreenRefreshTimer) clearTimeout(voiceScreenRefreshTimer);
      window.removeEventListener("keydown", onKeyDown);
      unsubs.forEach((fn) => fn());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [applyFreshCapture, refreshScreenCapture, updateMessages]);

  async function handleToggleSeeScreen() {
    const next = !seeScreen;
    setSeeScreen(next);
    seeScreenRef.current = next;
    seeScreenChangedAtRef.current = Date.now();
    screenDismissedRef.current = false;
    setScreenDismissed(false);

    try {
      localStorage.setItem(SEE_SCREEN_STORAGE_KEY, next ? "1" : "0");
    } catch {
      // Ignore storage write errors
    }
    void invoke("set_quick_bar_see_screen", { enabled: next }).catch(() => {});

    if (!next) {
      clearScreenActions();
      setScreenCapture(null);
      screenCaptureRef.current = null;
      setPermissionMissing(false);
      permissionMissingRef.current = false;
      return;
    }

    await refreshScreenCapture(true);
    inputRef.current?.focus();
  }

  async function handleOpenScreenPermissionSettings() {
    openingSettingsRef.current = true;
    try {
      await invoke<ScreenPermissions>("check_screen_permissions", { prompt: true }).catch(
        () => {}
      );
      await invoke("open_screen_permission_settings", {
        permission: "screen_recording",
      });
    } catch (err) {
      setErrorText(String(err));
    } finally {
      setTimeout(() => {
        openingSettingsRef.current = false;
      }, 600);
    }
  }

  async function handleOpenVoicePermissionSettings() {
    openingSettingsRef.current = true;
    try {
      await voice.openPermissionSettings();
    } finally {
      setTimeout(() => {
        openingSettingsRef.current = false;
      }, 600);
    }
  }

  async function handleDownloadSpeechModel() {
    const ready = await voice.downloadSpeechModel();
    // The user was starting voice chat when the download was offered; carry on with that.
    if (ready) await voice.startCall();
  }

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

  async function handleOpenInFullWindow() {
    // Stop first, so the saved thread holds the reply as far as it got (marked as cut off) and
    // nothing goes on acting from a bar that is about to hide.
    await endTurn();

    // A reply that only acted ("Clicked Export", no words) is kept: the main window tells the
    // model about those steps, so it still knows what was done.
    const nonEmpty = messagesRef.current.filter(
      (m) =>
        m.content.trim().length > 0 || (m.role === "assistant" && (m.toolSteps?.length ?? 0) > 0)
    );
    if (nonEmpty.length === 0) {
      await invoke("open_main_window", { threadId: null });
      return;
    }

    const threadId = threadIdRef.current;
    const firstUser = nonEmpty.find((m) => m.role === "user")?.content ?? "Quick Chat";
    const title = stripBase64DataUrls(firstUser).slice(0, 48) || "Quick Chat";

    // The flags travel too: the main window must keep turns the app answered itself out of the
    // model's words, and must know which replies were cut off or never came.
    const diskSafeMessages: UiChatMessage[] = nonEmpty.map((m) => ({
      id: m.id,
      role: m.role,
      content: stripBase64DataUrls(m.content),
      ...(m.attachments && m.attachments.length > 0 ? { attachments: m.attachments } : {}),
      ...(m.toolSteps && m.toolSteps.length > 0 ? { toolSteps: m.toolSteps } : {}),
      ...(m.localAction ? { localAction: true } : {}),
      // Only the app's name goes to disk. The badge also carries the window title, which can
      // name a customer, file or record that was on screen; that stays in this session only.
      ...(m.screenApp ? { screenApp: appNameOnly(m.screenApp) } : {}),
      ...(m.interrupted ? { interrupted: true } : {}),
      ...(m.failed ? { failed: true } : {}),
    }));

    const payload: StoredChatThread = {
      id: threadId,
      title,
      createdAt: createdAtRef.current,
      updatedAt: Date.now(),
      messages: diskSafeMessages,
    };

    try {
      await invoke("save_chat_thread", { thread: payload });
    } catch {
      // Proceed to main window even if save fails
    }

    threadIdRef.current = crypto.randomUUID();
    createdAtRef.current = Date.now();
    updateMessages(() => []);
    setShowFullChat(false);
    setPendingImages([]);
    setInput("");
    setErrorText(null);

    await invoke("open_main_window", { threadId });
  }

  function handleClear() {
    void endTurn();
    threadIdRef.current = crypto.randomUUID();
    createdAtRef.current = Date.now();
    updateMessages(() => []);
    setPendingImages([]);
    setErrorText(null);
    voice.setVoiceError(null);
    inputRef.current?.focus();
  }

  const activeScreenReady =
    seeScreen && !permissionMissing && !screenDismissed && Boolean(screenCapture);
  // Enter and the send button follow the same rule. A background screen refresh does not
  // block sending; the request takes its own fresh capture anyway.
  const canSend =
    !isStreaming &&
    !isSubmitting &&
    (input.trim().length > 0 || pendingImages.length > 0 || activeScreenReady);

  const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant" && m.content);
  const latestUserIndex = messages.reduce(
    (latestIndex, message, index) => (message.role === "user" ? index : latestIndex),
    -1
  );
  const visibleMessages = showFullChat ? messages : messages.slice(Math.max(0, latestUserIndex));

  const pillDisplayLabel = screenCapture ? formatScreenDisplayLabel(screenCapture, 36) : "";
  const pillTooltip = screenCapture
    ? screenCapture.windowTitle
      ? `${screenCapture.frontmostApp} — ${screenCapture.windowTitle}`
      : screenCapture.frontmostApp
    : "";
  const voiceScreenReady = seeScreen && !permissionMissing && Boolean(screenCapture);
  const voiceScreenStatus = permissionMissing
    ? "No access"
    : isCapturingScreen
      ? "Updating…"
      : seeScreen
        ? "Waiting…"
        : "Screen off";
  const micIntensity = Number.isFinite(voice.micLevel)
    ? Math.min(1, Math.max(0, voice.micLevel))
    : 0;
  const voiceModeLabel =
    voice.phase === "listening"
      ? voice.justInterrupted
        ? "Your turn"
        : "Listening"
      : voice.phase === "muted"
        ? "Microphone paused"
        : voice.phase === "capturing"
          ? "Checking screen"
          : voice.phase === "thinking"
            ? activeToolLabel || "Thinking"
            : voice.phase === "creating"
              ? "Preparing a reply"
              : "Speaking";

  return (
    <div
      className={`quickbar-shell${voice.isCallActive ? " quickbar-shell-voice" : ""}${
        voice.isCallActive && optionsOpen ? " quickbar-shell-voice-options-open" : ""
      }`}
    >
      <div className="quickbar-card" ref={cardRef}>
        {/* Draggable Header Strip */}
        <div className="quickbar-header" data-tauri-drag-region>
          <div className="quickbar-brand" data-tauri-drag-region>
            <span className="quickbar-dot" />
            <span>Local Desk</span>
          </div>

          <div className="quickbar-actions">
            <div className="quickbar-options">
              <button
                type="button"
                className={`quickbar-text-btn quickbar-options-trigger ${
                  optionsOpen ? "active" : ""
                }`}
                onClick={() => setOptionsOpen((open) => !open)}
                aria-expanded={optionsOpen}
                aria-controls="quickbar-options-panel"
              >
                <span>Options</span>
                <QuickBarIcon
                  name="chevronDown"
                  size={12}
                  className="quickbar-options-chevron"
                />
              </button>
              {optionsOpen && (
                <div
                  className="quickbar-options-panel"
                  id="quickbar-options-panel"
                  aria-label="Quickbar options"
                >
                  <div className="quickbar-options-heading">Quick settings</div>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => void handleToggleSeeScreen()}
                    aria-pressed={seeScreen}
                  >
                    <QuickBarIcon name="screen" size={15} />
                    <span>See screen</span>
                    <span className="quickbar-option-status">{seeScreen ? "On" : "Off"}</span>
                  </button>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => {
                      setOptionsOpen(false);
                      void voice.toggleHandsFree();
                    }}
                    aria-pressed={voice.isCallActive}
                  >
                    <QuickBarIcon name="mic" size={15} />
                    <span>Live voice chat</span>
                    <span className="quickbar-option-status">
                      {voice.isCallActive ? "On" : "Off"}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => {
                      if (voice.isSpeaking) {
                        if (streamingRef.current) {
                          // A plain stop would pick up again at the reply's next sentence.
                          voice.abandonTurn(lastAssistantOf(messagesRef.current)?.id);
                        } else {
                          void voice.stopSpeaking();
                        }
                      } else {
                        voice.toggleTts();
                      }
                    }}
                    aria-pressed={voice.ttsEnabled}
                  >
                    <QuickBarIcon
                      name={voice.ttsEnabled ? "speaker" : "speakerOff"}
                      size={15}
                    />
                    <span>Read replies aloud</span>
                    <span className="quickbar-option-status">
                      {voice.ttsEnabled ? "On" : "Off"}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => setAllowOnline((value) => !value)}
                    aria-pressed={allowOnline}
                  >
                    <QuickBarIcon name="globe" size={15} />
                    <span>Web search</span>
                    <span className="quickbar-option-status">{allowOnline ? "On" : "Off"}</span>
                  </button>
                  <button
                    type="button"
                    className="quickbar-option-row"
                    onClick={() => setPinned((value) => !value)}
                    aria-pressed={pinned}
                  >
                    <QuickBarIcon name="pin" size={15} />
                    <span>Keep open</span>
                    <span className="quickbar-option-status">{pinned ? "On" : "Off"}</span>
                  </button>
                </div>
              )}
            </div>

            {messages.length > 0 && (
              <button
                type="button"
                className="quickbar-text-btn quickbar-header-btn"
                onClick={handleClear}
                title="Start a new chat"
              >
                New
              </button>
            )}

            <button
              type="button"
              className="quickbar-icon-btn quickbar-header-icon"
              onClick={() => void handleOpenInFullWindow()}
              title="Continue in full Local Desk window"
              aria-label="Continue in full Local Desk window"
            >
              <QuickBarIcon name="open" size={13} />
            </button>

            <button
              type="button"
              className="quickbar-icon-btn quickbar-header-icon"
              onClick={() => {
                void endTurn();
                void invoke("hide_quick_bar");
              }}
              title="Hide (Esc)"
              aria-label="Hide quick bar"
            >
              <QuickBarIcon name="close" />
            </button>
          </div>
        </div>

        {/* Inline OS Screen Recording Permission Banner */}
        {!voice.isCallActive && seeScreen && permissionMissing && (
          <div className="quickbar-permission-banner" role="region" aria-label="Screen permission">
            <div className="quickbar-permission-copy">
              <strong>Screen Recording access needed</strong>
              <span>Allow Local Desk in System Settings to read your active display locally.</span>
            </div>
            <div className="quickbar-permission-actions">
              <button
                type="button"
                className="quickbar-perm-primary"
                onClick={() => void handleOpenScreenPermissionSettings()}
              >
                Open System Settings
              </button>
              <button
                type="button"
                className="quickbar-text-btn"
                onClick={() => void refreshScreenCapture(false)}
              >
                Retry
              </button>
            </div>
          </div>
        )}

        {/* Inline Microphone / Speech Recognition Permission Banner */}
        {voice.missingPermission && (
          <div className="quickbar-permission-banner" role="region" aria-label="Voice permission">
            <div className="quickbar-permission-copy">
              <strong>
                {voice.missingPermission === "microphone"
                  ? "Microphone access needed"
                  : "Speech Recognition access needed"}
              </strong>
              <span>
                {voice.permissionDeniedHint && voice.missingPermission === "speech"
                  ? "Enable in System Settings (run tauri dev from Terminal.app if VS Code suppressed the prompt)."
                  : "Enable access in System Settings for live voice chat & screen guidance."}
              </span>
            </div>
            <div className="quickbar-permission-actions">
              <button
                type="button"
                className="quickbar-perm-primary"
                onClick={() => void handleOpenVoicePermissionSettings()}
              >
                Open System Settings
              </button>
              <button
                type="button"
                className="quickbar-text-btn"
                onClick={() => void voice.checkPermissions(true)}
              >
                Retry
              </button>
            </div>
          </div>
        )}

        {/* Local speech recognition (Whisper) still needs its model, or was left out of this build */}
        <SpeechSetupBanner
          need={voice.speechSetup}
          progress={voice.speechModelProgress}
          modelBytes={voice.speechModelBytes}
          onDownload={() => void handleDownloadSpeechModel()}
          onCancelDownload={() => void voice.cancelSpeechModelDownload()}
          onDismiss={voice.dismissSpeechSetup}
        />

        {/* Compact Removable Screen Preview Pill (shows App + Active Safari/Window Tab Title) */}
        {!voice.isCallActive && seeScreen && !permissionMissing && (
          <div className="quickbar-screen-row">
            {isCapturingScreen ? (
              <div className="quickbar-screen-pill">
                <QuickBarIcon name="loading" size={13} className="quickbar-icon-spin" />
                <span className="quickbar-screen-app">Refreshing active screen & OCR...</span>
              </div>
            ) : screenCapture && !screenDismissed ? (
              <div className="quickbar-screen-pill">
                <img
                  src={screenCapture.imageDataUrl}
                  alt={`Active screen: ${pillTooltip}`}
                  className="quickbar-screen-thumb"
                />
                <span className="quickbar-screen-app" title={pillTooltip}>
                  Screen · <strong>{pillDisplayLabel}</strong>
                </span>
                {screenCapture.ocrText && <span className="quickbar-screen-ocr-tag">OCR</span>}
                <button
                  type="button"
                  className="quickbar-screen-pill-btn"
                  onClick={() => void refreshScreenCapture(false)}
                  title="Refresh screen capture"
                  aria-label="Refresh screen capture"
                >
                  <QuickBarIcon name="refresh" size={12} />
                </button>
                <button
                  type="button"
                  className="quickbar-screen-pill-btn"
                  onClick={() => {
                    setScreenCapture(null);
                    screenCaptureRef.current = null;
                    setScreenDismissed(true);
                    screenDismissedRef.current = true;
                  }}
                  title="Detach screen from next typed message"
                  aria-label="Remove screen capture"
                >
                  <QuickBarIcon name="close" size={12} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="quickbar-screen-recapture"
                onClick={() => {
                  setScreenDismissed(false);
                  screenDismissedRef.current = false;
                  void refreshScreenCapture(false);
                }}
              >
                <QuickBarIcon name="refresh" size={12} />
                <span>Capture active screen</span>
              </button>
            )}
          </div>
        )}

        {voice.isCallActive ? (
          <section
            className={`quickbar-voice-flow quickbar-voice-flow-compact quickbar-voice-flow-${voice.phase}`}
            aria-label="Live voice conversation"
          >
            <div
              className={`quickbar-voice-screen${
                voiceScreenReady ? " quickbar-voice-screen-sharing" : ""
              }`}
              title={voiceScreenReady ? pillTooltip : voiceScreenStatus}
              aria-label={
                voiceScreenReady
                  ? `Agent is seeing ${pillTooltip}`
                  : voiceScreenStatus
              }
            >
              {voiceScreenReady && screenCapture ? (
                <img
                  src={screenCapture.imageDataUrl}
                  alt=""
                  className="quickbar-voice-screen-thumb"
                />
              ) : (
                <span className="quickbar-voice-screen-icon" aria-hidden="true">
                  <QuickBarIcon
                    name={isCapturingScreen ? "loading" : "screen"}
                    size={15}
                    className={isCapturingScreen ? "quickbar-icon-spin" : undefined}
                  />
                </span>
              )}
              <span className="quickbar-voice-screen-copy">
                {voiceScreenReady && <span className="quickbar-voice-screen-dot" />}
                <strong>
                  {voiceScreenReady && screenCapture
                    ? screenCapture.frontmostApp
                    : voiceScreenStatus}
                </strong>
              </span>
            </div>
            <div
              className={`quickbar-voice-waveform quickbar-voice-waveform-${voice.phase}`}
              aria-hidden="true"
            >
              {VOICE_WAVE_BARS.map((amplitude, index) => (
                <span
                  className="quickbar-voice-wave-bar"
                  key={index}
                  style={{
                    height: `${voice.phase === "listening"
                      ? 4 + amplitude * micIntensity * 24
                      : 7 + amplitude * 13}px`,
                    animationDelay: `${index * 65}ms`,
                  }}
                />
              ))}
            </div>
            <div className="quickbar-voice-state" role="status" aria-live="polite">
              {voiceModeLabel}
            </div>
            {voice.phase === "listening" && voice.liveTranscript.trim() && (
              <p className="quickbar-voice-transcript">{voice.liveTranscript}</p>
            )}
            <div className="quickbar-voice-controls">
              <button
                type="button"
                className="quickbar-voice-control"
                onClick={() => void voice.toggleMute()}
                aria-label={voice.phase === "muted" ? "Resume microphone" : "Mute microphone"}
              >
                <QuickBarIcon name="mic" size={14} />
                <span>{voice.phase === "muted" ? "Resume" : "Mute"}</span>
              </button>
              <button
                type="button"
                className="quickbar-voice-control is-end"
                onClick={() => void voice.endCall()}
                aria-label="End live voice chat"
              >
                <QuickBarIcon name="close" size={14} />
                <span>End</span>
              </button>
            </div>
          </section>
        ) : (
          <VoiceLiveBar
            compact
            phase={voice.phase}
            micLevel={voice.micLevel}
            liveTranscript={voice.liveTranscript}
            justInterrupted={voice.justInterrupted}
            activeToolLabel={activeToolLabel}
            onSendNow={() => void voice.commitUtteranceNow()}
            onQuietSpeech={() => {
              voice.abandonTurn(lastAssistantOf(messagesRef.current)?.id);
              if (streamingRef.current) interruptActiveStream({ speech: "silenced" });
            }}
            onToggleMute={() => void voice.toggleMute()}
            onEndCall={() => void voice.endCall()}
          />
        )}

        {/* Pasted Clipboard Screenshot Previews */}
        {!voice.isCallActive && pendingImages.length > 0 && (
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

        {/* Quick Prompt Row with Live Voice Mic + Send */}
        {!voice.isCallActive && (
          <div className="quickbar-input-row">
            <textarea
              ref={inputRef}
              rows={1}
              className="quickbar-input"
              placeholder={
                activeScreenReady && screenCapture
                  ? `Ask about ${screenCapture.frontmostApp}, or tell me what to do there`
                  : "Ask Local Desk, tap the mic for live voice, or paste a screenshot..."
              }
              value={input}
              autoFocus
              onChange={(e) => setInput(e.target.value)}
              onPaste={(e) => void handlePaste(e)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (canSend) void submitPrompt(input, false);
                }
              }}
            />

            <button
              type="button"
              className="voice-mic-btn"
              onClick={() => void voice.toggleListening()}
              title="Start live two-way voice chat"
              aria-label="Start live voice chat"
            >
              <QuickBarIcon name="mic" size={15} />
            </button>

            {isStreaming || isSubmitting ? (
              <button
                type="button"
                className="quickbar-send-btn"
                onClick={handleStop}
                title={isStreaming ? "Stop" : "Cancel"}
                aria-label={isStreaming ? "Stop response" : "Cancel request"}
              >
                <QuickBarIcon name="stop" size={12} />
              </button>
            ) : (
              <button
                type="button"
                className="quickbar-send-btn"
                disabled={!canSend}
                onClick={() => void submitPrompt(input, false)}
                title="Send (Enter)"
                aria-label="Send message"
              >
                <QuickBarIcon name="send" size={15} />
              </button>
            )}
          </div>
        )}

        {/* Expandable Response Pane */}
        {!voice.isCallActive && (messages.length > 0 || errorText || voice.voiceError) && (
          <div className="quickbar-body">
            {(errorText || voice.voiceError) && (
              <div className="quickbar-error">{errorText || voice.voiceError}</div>
            )}

            {messages.length > 1 && (
              <button
                type="button"
                className="quickbar-text-btn quickbar-history-toggle"
                onClick={() => setShowFullChat((showing) => !showing)}
                aria-expanded={showFullChat}
              >
                {showFullChat ? "Show latest chat" : `Show full chat (${messages.length} messages)`}
              </button>
            )}

            {visibleMessages.map((m, idx) => {
              const isLast = idx === visibleMessages.length - 1;
              return (
                <div
                  key={m.id}
                  className={`quickbar-msg quickbar-msg-${m.role}${
                    isStreaming && isLast && m.role === "assistant" ? " is-streaming" : ""
                  }`}
                >
                  {m.screenApp && (
                    <div className="quickbar-msg-screen-tag">
                      <QuickBarIcon name="screen" size={12} />
                      <span>Screen · {m.screenApp}</span>
                    </div>
                  )}

                  {m.images && m.images.length > 0 && (
                    <div className="quickbar-msg-imgs">
                      {m.images.map((src, i) => (
                        <img key={i} src={src} alt="Attached" />
                      ))}
                    </div>
                  )}

                  {m.role === "assistant" && m.toolSteps && m.toolSteps.length > 0 && (
                    <ActivitySteps steps={m.toolSteps} active={isStreaming && isLast} />
                  )}

                  {m.role === "user" ? (
                    <div className="quickbar-user-bubble">{m.content}</div>
                  ) : m.content ? (
                    <div className="quickbar-assistant-body">
                      <MarkdownMessage content={m.content} />
                    </div>
                  ) : isStreaming && isLast && !m.toolSteps?.some((s) => s.status !== "done") ? (
                    <div className="quickbar-thinking">
                      <TypingDots />
                    </div>
                  ) : null}

                  {m.role === "assistant" && m.interrupted && (
                    <div className="reply-stopped-note">Stopped</div>
                  )}
                </div>
              );
            })}
            <div ref={scrollEndRef} />
          </div>
        )}

        {/* Footer Action Strip once a reply finishes */}
        {!voice.isCallActive && lastAssistant && !isStreaming && (
          <div className="quickbar-footer">
            <button
              type="button"
              className="quickbar-text-btn quickbar-with-icon"
              onClick={() => {
                if (voice.isSpeaking) {
                  void voice.stopSpeaking();
                } else {
                  void voice.speakMessageOnce(lastAssistant.content);
                }
              }}
            >
              <QuickBarIcon name={voice.isSpeaking ? "stop" : "speaker"} size={13} />
              <span>{voice.isSpeaking ? "Stop audio" : "Read aloud"}</span>
            </button>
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
