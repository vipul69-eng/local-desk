import { useCallback, useEffect, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import type {
  ElementActivationResult,
  LogicalRect,
  MonitorLogicalBounds,
  ScreenAgentAction,
  UiElement,
  UiInspectionResult,
} from "../types";
import {
  agentActionView,
  centerDistance,
  describePosition,
  displayLabel,
  isBareClickVerb,
  isLikelyEchoOf,
  mayPressLocally,
  parseScreenIntent,
  pickExactControl,
  scoreLabelMatch,
  screenHints,
  screenReplies,
  tokenizeLabel,
} from "../lib/screenActions";
import type { VoiceFinalMeta } from "./useLocalVoice";

/**
 * The quick bar's side of acting on the user's screen.
 *
 * Understanding what the user wants is the assistant's job: it is given the controls on screen
 * and tools to point at them and press them (`screen_tools.rs`), so "take me to billing" or
 * "open the second tab" need no fixed wording. This hook does three smaller things around that:
 *
 *   • Follow-ups about what is already outlined, which need no model and should be instant:
 *       "click it", "yes" (in the turn right after the app itself offered a click), "the other
 *       one", "never mind".
 *   • A shortcut for the plainest requests: "click Export" / "show me Export" when exactly one
 *     control on screen carries exactly that name. Text read off the screen never counts, files
 *     and folders are only shown here, never pressed (`mayPressLocally`), and anything less
 *     certain goes to the assistant.
 *   • Showing what the assistant did (`applyAgentAction`): outlining the control it pointed at
 *     or pressed, and remembering it so "click it" refers to it.
 *
 * Nothing here outlines a control just because an assistant reply mentions it.
 */

/** A spoken "click it" refers to the highlight for this long after it appeared. */
const PENDING_CLICK_WINDOW_MS = 60_000;
/**
 * A bare "yes" only counts as "click it" this soon after the app offered a click. Long enough
 * for the offer to be read aloud first.
 */
const CONFIRM_WINDOW_MS = 45_000;
/** How long a highlight stays on screen when nothing else happens. */
const HIGHLIGHT_LINGER_MS = 20_000;
/** How long the "clicked" pulse stays visible. */
const CLICKED_LINGER_MS = 1_300;
/** How closely a re-found element's label must match the one that was outlined. */
const EXACT_ENOUGH_SCORE = 0.97;
/** A re-found element further away than this is treated as a different element. */
const MAX_REFIND_DRIFT_PX = 600;
/** Longest wait for a replaced command to wind down before a new one starts. */
const SUPERSEDED_WAIT_MS = 3_000;
/**
 * A lone "click" presses an outline only when the shortcut itself offered it this recently. It
 * is often the first half of a sentence split at a pause, and the rest names something else.
 */
const BARE_CLICK_WINDOW_MS = 15_000;

/**
 * The microphone picked up the app's own voice: the audio was recorded while the app was
 * speaking (or just after), and the words are what it was saying. Judged from capture-time
 * evidence only (see `VoiceFinalMeta`); typed text (no meta) is never echo.
 */
export function isAppEchoTurn(text: string, meta: VoiceFinalMeta | undefined): boolean {
  return Boolean(meta && meta.recordedDuringTts && isLikelyEchoOf(text, meta.spokenReference));
}

export interface ScreenCommandOutcome {
  /** `false`: not a screen command (or nothing matched) — send the words to the assistant as usual. */
  handled: boolean;
  /** What to show and speak back to the user. Empty when there is nothing to say. */
  reply: string;
  /**
   * The user's turn was answered here. False for words that were not really a turn of theirs:
   * a likely echo of the app's own voice, a "one moment" reply, or a command that a newer one
   * replaced. Only a user turn may forget an approval or be recorded as an exchange.
   */
  userTurn: boolean;
}

export interface ScreenCommandContext {
  /**
   * For spoken commands: the voice hook's capture-time evidence. A click command recorded while
   * the app was speaking and made up of what it was saying is treated as the microphone hearing
   * the app (`isAppEchoTurn`).
   */
  meta?: VoiceFinalMeta;
}

type LocalOutcome = ScreenCommandOutcome;

const NOT_HANDLED: LocalOutcome = { handled: false, reply: "", userTurn: false };

function handled(reply: string): LocalOutcome {
  return { handled: true, reply, userTurn: true };
}

/** Handled, so nothing goes to the assistant, but not an answer to anything the user asked. */
function notATurn(reply = ""): LocalOutcome {
  return { handled: true, reply, userTurn: false };
}

interface TargetSpot {
  /** The element's own label as detected on screen. */
  label: string;
  role: string;
  /** What gets highlighted and clicked. */
  rect: LogicalRect;
  /**
   * The whole detected element. Differs from `rect` when only a few words inside a longer
   * line of text were asked for.
   */
  elementBounds: LogicalRect;
  source: "ax" | "ocr";
}

interface PendingTarget extends TargetSpot {
  pid: number;
  monitor: MonitorLogicalBounds;
  shownAtMs: number;
  /**
   * The app itself asked whether to press this, so a short "yes" may confirm. Only the local
   * shortcut offers that; anything the assistant outlined or asked about never does. Reset
   * once the conversation moves on.
   */
  offeredClick: boolean;
  /**
   * The user's turn (see `turnRef`) in which this was set up. A "yes" only answers the app's
   * offer in the very next turn.
   */
  offerTurn: number;
  /** "shortcut": the app found it by its exact name. "assistant": the assistant outlined it. */
  origin: "shortcut" | "assistant";
  /** Other controls with exactly the same name, for "the other one". Only the shortcut fills it. */
  alternatives: TargetSpot[];
}

function spotOf(element: UiElement): TargetSpot {
  return {
    label: element.label,
    role: element.role,
    rect: element.bounds,
    elementBounds: element.bounds,
    source: element.source === "ocr" ? "ocr" : "ax",
  };
}

/** Where `spot.rect` sits now that its element is at `current` (it may have scrolled). */
function projectRect(spot: TargetSpot, current: LogicalRect): LogicalRect {
  const from = spot.elementBounds;
  if (from.width <= 0 || from.height <= 0) return current;
  const sx = current.width / from.width;
  const sy = current.height / from.height;
  return {
    x: current.x + (spot.rect.x - from.x) * sx,
    y: current.y + (spot.rect.y - from.y) * sy,
    width: spot.rect.width * sx,
    height: spot.rect.height * sy,
  };
}

export function useScreenActions() {
  const pendingRef = useRef<PendingTarget | null>(null);
  const clearTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const overlayShownRef = useRef(false);
  /**
   * Bumped by every new command, by `clear`, `supersede` and the assistant's own actions, so a
   * slow command that was replaced cannot touch the screen afterwards.
   */
  const runIdRef = useRef(0);
  /** The command that may still touch the screen, so the next one never overlaps it. */
  const inflightRef = useRef<{ runId: number; done: Promise<void> } | null>(null);
  /**
   * Counts the user's turns. The quick bar calls `supersede` once at the start of each one,
   * including turns that go straight to the assistant and never reach `handleUtterance`. That
   * is how the app knows a question came in between its offer and a later "yes".
   */
  const turnRef = useRef(0);

  const cancelClearTimer = useCallback(() => {
    if (clearTimerRef.current) {
      clearTimeout(clearTimerRef.current);
      clearTimerRef.current = null;
    }
  }, []);

  const hideOverlay = useCallback(() => {
    cancelClearTimer();
    if (!overlayShownRef.current) return;
    overlayShownRef.current = false;
    void invoke("clear_overlay").catch(() => {});
  }, [cancelClearTimer]);

  /**
   * Removes the highlight and forgets what "it" refers to. A command still in flight (possibly
   * stuck in an app that stopped responding) can no longer act, since the run id moves on, so it
   * is let go of too: the next command neither waits for it nor answers "one moment".
   */
  const clear = useCallback(() => {
    runIdRef.current += 1;
    pendingRef.current = null;
    inflightRef.current = null;
    hideOverlay();
  }, [hideOverlay]);

  /**
   * A newer turn has started: a local command still in flight drops its result instead of
   * outlining or pressing anything. The current outline and what "it" refers to stay. Call it
   * once at the start of every turn: it also counts turns, so an offer the app made is only
   * answered by the turn right after it.
   */
  const supersede = useCallback(() => {
    runIdRef.current += 1;
    turnRef.current += 1;
  }, []);

  const showOverlay = useCallback(
    async (
      spot: TargetSpot,
      monitor: MonitorLogicalBounds,
      style: "guide" | "pilot" | "confirm",
      stepText: string,
      lingerMs: number
    ) => {
      cancelClearTimer();
      overlayShownRef.current = true;
      try {
        await invoke("show_overlay_target", {
          monitorBounds: monitor,
          rect: spot.rect,
          label: displayLabel(spot.label, 60),
          stepText,
          style,
        });
      } catch {
        overlayShownRef.current = false;
        return;
      }
      cancelClearTimer();
      clearTimerRef.current = setTimeout(() => {
        clearTimerRef.current = null;
        overlayShownRef.current = false;
        void invoke("clear_overlay").catch(() => {});
      }, lingerMs);
    },
    [cancelClearTimer]
  );

  const pressSpot = useCallback(
    async (
      spot: TargetSpot,
      pid: number,
      monitor: MonitorLogicalBounds,
      origin: PendingTarget["origin"],
      runId: number
    ): Promise<LocalOutcome> => {
      if (!pid) {
        pendingRef.current = null;
        await showOverlay(spot, monitor, "guide", screenHints.here, HIGHLIGHT_LINGER_MS);
        return handled(screenReplies.unknownApp(spot.label));
      }

      await showOverlay(spot, monitor, "pilot", screenHints.clicking, CLICKED_LINGER_MS + 1_500);
      // Cancelled (Escape, bar closed, a newer turn) while the highlight was going up: do not click.
      if (runIdRef.current !== runId) return notATurn();

      let result: ElementActivationResult;
      try {
        result = await invoke<ElementActivationResult>("activate_screen_element", {
          pid,
          rect: spot.rect,
        });
      } catch {
        result = { ok: false, method: "none", reason: "failed" };
      }
      const superseded = runIdRef.current !== runId;

      if (result.ok) {
        // Pressed and done with, even if a newer turn started meanwhile: a later "yes" or
        // "click it" must not press it a second time.
        pendingRef.current = null;
        if (superseded) return notATurn();
        void showOverlay(spot, monitor, "pilot", screenHints.clicked, CLICKED_LINGER_MS);
        return handled(
          result.method === "press_unconfirmed"
            ? screenReplies.pressedUnconfirmed(spot.label)
            : screenReplies.clicked(spot.label)
        );
      }

      // Something newer took over during the press. Leave what it set up alone.
      if (superseded) return notATurn();

      // Leave it highlighted so the user can see what was meant and ask again.
      pendingRef.current = {
        ...spot,
        pid,
        monitor,
        shownAtMs: Date.now(),
        offeredClick: false,
        offerTurn: turnRef.current,
        origin,
        alternatives: [],
      };
      void showOverlay(spot, monitor, "confirm", screenHints.failed, HIGHLIGHT_LINGER_MS);
      return handled(screenReplies.failure(result.reason, spot.label));
    },
    [showOverlay]
  );

  /** "click it": make sure the highlighted element is still there, then press it. */
  const pressPending = useCallback(
    async (pending: PendingTarget, runId: number): Promise<LocalOutcome> => {
      const labelTokens = tokenizeLabel(pending.label);

      let ui: UiInspectionResult;
      try {
        ui = await invoke<UiInspectionResult>("inspect_active_ui", {
          includeText: pending.source === "ocr",
        });
      } catch {
        return handled(screenReplies.screenUnreadable());
      }
      if (runIdRef.current !== runId) return notATurn();

      // The same label, closest to where it was highlighted. The screen may have scrolled.
      let refound: { rect: LogicalRect; bounds: LogicalRect; distance: number } | null = null;
      for (const el of ui.elements) {
        // Text read off the screen is never pressed, and a control found through Accessibility
        // must be found that way again, not guessed from the screen image.
        if (el.role === "text") continue;
        if (pending.source === "ax" && el.source !== "ax") continue;
        const { score } = scoreLabelMatch(labelTokens, tokenizeLabel(el.label));
        if (score < EXACT_ENOUGH_SCORE) continue;
        // Same element, possibly resized: if its size changed a lot it is not the same thing.
        const widthRatio = el.bounds.width / Math.max(1, pending.elementBounds.width);
        if (widthRatio < 0.8 || widthRatio > 1.25) continue;
        const rect = projectRect(pending, el.bounds);
        const distance = centerDistance(rect, pending.rect);
        if (!refound || distance < refound.distance) {
          refound = { rect, bounds: el.bounds, distance };
        }
      }

      if (!refound || refound.distance > MAX_REFIND_DRIFT_PX || ui.app.pid !== pending.pid) {
        const label = pending.label;
        clear();
        return handled(screenReplies.vanished(label));
      }

      return pressSpot(
        { ...pending, rect: refound.rect, elementBounds: refound.bounds },
        ui.app.pid,
        ui.monitor,
        pending.origin,
        // `clear()` was not called on this path, so the run id is unchanged.
        runId
      );
    },
    [clear, pressSpot]
  );

  const runCommand = useCallback(
    async (text: string, context: ScreenCommandContext): Promise<LocalOutcome> => {
      const intent = parseScreenIntent(text);
      if (!intent) return NOT_HANDLED;

      // A command that was replaced drops its result at its next step. Let it get there first,
      // so two commands never touch the screen at once and this one sees what it left behind.
      // If it is stuck, the busy check below answers instead of waiting forever.
      const earlier = inflightRef.current;
      if (earlier && earlier.runId !== runIdRef.current) {
        await Promise.race([
          earlier.done,
          new Promise<void>((resolve) => setTimeout(resolve, SUPERSEDED_WAIT_MS)),
        ]);
      }

      const now = Date.now();
      const pending = pendingRef.current;
      const pendingAgeMs = pending ? now - pending.shownAtMs : Infinity;
      const livePending = pending && pendingAgeMs <= PENDING_CLICK_WINDOW_MS ? pending : null;
      // Only the turn right after the offer can answer it. If anything was said in between, it
      // went to the assistant, which may have asked its own question; a "yes" now answers that.
      const canConfirmWithYes =
        pending !== null &&
        pending.offeredClick &&
        pendingAgeMs <= CONFIRM_WINDOW_MS &&
        turnRef.current - pending.offerTurn <= 1;

      if (intent.kind === "dismiss") {
        if (intent.explicit) {
          if (!pending && !overlayShownRef.current) return NOT_HANDLED;
          clear();
          return handled(screenReplies.cleared());
        }
        if (canConfirmWithYes) {
          clear();
          return handled(screenReplies.leftAlone());
        }
        return NOT_HANDLED;
      }

      if (intent.kind === "next-match") {
        if (!livePending) return NOT_HANDLED;
        const choices = livePending.alternatives.filter((spot) => spot.role !== "text");
        // No other control with exactly this name. The shortcut only knows exact names, so
        // whatever else the user may mean is for the assistant to find: it sees every control
        // on screen. It also picked an outline of its own from that whole list.
        if (choices.length === 0) return NOT_HANDLED;
        const [next, ...rest] = choices;
        const current: TargetSpot = {
          label: livePending.label,
          role: livePending.role,
          rect: livePending.rect,
          elementBounds: livePending.elementBounds,
          source: livePending.source,
        };
        pendingRef.current = {
          ...livePending,
          ...next,
          shownAtMs: now,
          // Only controls the app itself found by their exact name are offered for a "yes".
          offeredClick: livePending.origin === "shortcut",
          offerTurn: turnRef.current,
          alternatives: [...rest, current],
        };
        await showOverlay(
          next,
          livePending.monitor,
          "guide",
          screenHints.offerClickOrNext,
          HIGHLIGHT_LINGER_MS
        );
        return handled(screenReplies.nextMatch(describePosition(next.rect, livePending.monitor)));
      }

      let pressTarget: PendingTarget | null = null;
      if (intent.kind === "click-pending") {
        // A bare "yes" is only consent right after the app itself offered to click.
        if (!intent.explicit && !canConfirmWithYes) return NOT_HANDLED;
        pressTarget = intent.explicit ? livePending : pending;
        // A lone "click" may be only the first half of what the user is saying ("click … the
        // Save button"). It presses only what the shortcut itself just offered; anything older
        // goes to the assistant, by which time the rest of the sentence can join it.
        if (
          pressTarget &&
          intent.explicit &&
          isBareClickVerb(text) &&
          !(
            pressTarget.origin === "shortcut" &&
            pressTarget.offeredClick &&
            now - pressTarget.shownAtMs <= BARE_CLICK_WINDOW_MS
          )
        ) {
          return NOT_HANDLED;
        }
        // Nothing is outlined, so "it" is something from the conversation; the assistant has
        // that context and can work out what is meant. Text read off the screen is not a
        // control. Files and folders are never pressed here, since pressing one may open it
        // (see `mayPressLocally`): the assistant selects it with one pointer click, or opens it
        // with its open tool, which checks for apps, installers and scripts first. "open it"
        // on a list row (a mail message, a row in a file list) goes to that open tool too.
        if (!pressTarget || !mayPressLocally(pressTarget.role, intent.wantsOpen)) {
          return NOT_HANDLED;
        }
      }

      // Everything below can end in a click. If the "command" was recorded while the app was
      // speaking and is just what it was saying, assume the microphone heard the app and press
      // nothing. The same rule as the quick bar's own echo check.
      const mayClick = intent.kind === "click" || intent.kind === "click-pending";
      if (mayClick && isAppEchoTurn(text, context.meta)) {
        return notATurn(screenReplies.possibleEcho());
      }

      if (inflightRef.current) {
        // A previous command is still touching the screen; do not stack a second action on it.
        return notATurn(screenReplies.busy());
      }

      const runId = ++runIdRef.current;
      let finish = () => {};
      const done = new Promise<void>((resolve) => {
        finish = resolve;
      });
      inflightRef.current = { runId, done };
      try {
        if (intent.kind === "click-pending") {
          return pressTarget ? await pressPending(pressTarget, runId) : NOT_HANDLED;
        }

        // "show me X" / "click X". Handled here only in the plain case: the user used a
        // direct verb and exactly one control on screen carries exactly that name. That is
        // instant and needs no model. Everything else — "open", "go to", "take me to", a near
        // miss, several matches, text read off the screen, or a name that is nowhere on
        // screen — goes to the assistant, which sees the whole list of controls and has tools
        // to point at them and press them.
        if (intent.kind === "click" && intent.soft) return NOT_HANDLED;

        let ui: UiInspectionResult;
        try {
          ui = await invoke<UiInspectionResult>("inspect_active_ui", { includeText: false });
        } catch {
          return NOT_HANDLED;
        }
        if (runIdRef.current !== runId) return notATurn();

        // Matched on the words as said, role words included: "click copy link" must not press
        // a button called "Copy" just because "link" can also be a role word.
        const pick = pickExactControl(ui.elements, intent.spoken, intent.roleHint);
        if (!pick) return NOT_HANDLED;
        const spot = spotOf(pick.element);
        // "click report" on a file or folder: pressing it here may open it, while one click
        // must only select it. The assistant does that with the pointer. "show" stays here.
        if (intent.kind === "click" && !mayPressLocally(spot.role, false)) return NOT_HANDLED;

        if (intent.kind === "show") {
          pendingRef.current = {
            ...spot,
            pid: ui.app.pid,
            monitor: ui.monitor,
            shownAtMs: Date.now(),
            offeredClick: true,
            offerTurn: turnRef.current,
            origin: "shortcut",
            alternatives: pick.others.map(spotOf),
          };
          await showOverlay(spot, ui.monitor, "guide", screenHints.offerClick, HIGHLIGHT_LINGER_MS);
          return handled(
            screenReplies.highlighted(spot.label, describePosition(spot.rect, ui.monitor))
          );
        }

        return await pressSpot(spot, ui.app.pid, ui.monitor, "shortcut", runId);
      } finally {
        if (inflightRef.current?.runId === runId) inflightRef.current = null;
        finish();
      }
    },
    [clear, pressPending, pressSpot, showOverlay]
  );

  /**
   * Handles one thing the user said or typed. Returns `handled: false` when it is not a screen
   * command, or names nothing that is on screen — the caller then sends it to the assistant.
   *
   * `userTurn: false` with `handled: true` means the words were not a turn of the user's (a
   * likely echo, "one moment", a replaced command): the caller drops them. Only for
   * `userTurn: true` does the caller forget an approval the assistant asked for and record the
   * exchange; it alone knows whether this turn is still the current one.
   */
  const handleUtterance = useCallback(
    async (text: string, context: ScreenCommandContext = {}): Promise<ScreenCommandOutcome> => {
      const outcome = await runCommand(text, context);
      if (!outcome.handled && pendingRef.current) {
        // The conversation moved on to the assistant. A later "yes" answers the assistant,
        // not the app's earlier offer; an explicit "click it" still works.
        pendingRef.current.offeredClick = false;
      }
      return { handled: outcome.handled, reply: outcome.reply, userTurn: outcome.userTurn };
    },
    [runCommand]
  );

  /**
   * Shows what the assistant just did on screen with its tools, and remembers the control so
   * the user can follow up with "click it". Nothing it outlines is offered for a bare "yes".
   */
  const applyAgentAction = useCallback(
    async (action: ScreenAgentAction): Promise<void> => {
      // Anything slower that is still in flight must not draw over this.
      runIdRef.current += 1;

      const spot: TargetSpot = {
        label: action.label,
        role: action.role,
        rect: action.rect,
        elementBounds: action.elementBounds,
        source: action.source === "ocr" ? "ocr" : "ax",
      };
      const view = agentActionView(action.kind, action.role);
      // Not remembering a confirm outline also drops any older one, so the user's "yes" or
      // "click it" goes to the assistant and cannot press some earlier outline instead.
      pendingRef.current = view.remember
        ? {
            ...spot,
            pid: action.pid,
            monitor: action.monitor,
            shownAtMs: Date.now(),
            offeredClick: false,
            offerTurn: turnRef.current,
            origin: "assistant",
            alternatives: [],
          }
        : null;
      await showOverlay(
        spot,
        action.monitor,
        view.style,
        view.hint,
        view.brief ? CLICKED_LINGER_MS : HIGHLIGHT_LINGER_MS
      );
    },
    [showOverlay]
  );

  useEffect(() => {
    return () => {
      if (clearTimerRef.current) clearTimeout(clearTimerRef.current);
      if (overlayShownRef.current) {
        overlayShownRef.current = false;
        void invoke("clear_overlay").catch(() => {});
      }
    };
  }, []);

  return { handleUtterance, applyAgentAction, clear, supersede };
}
