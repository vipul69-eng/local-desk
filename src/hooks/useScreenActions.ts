import { useCallback, useEffect, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import type {
  ElementActivationResult,
  LogicalRect,
  MonitorLogicalBounds,
  UiInspectionResult,
} from "../types";
import {
  CLICK_MIN_SCORE,
  CLICK_SOFT_MIN_SCORE,
  GUIDE_MIN_SCORE,
  SHOW_MIN_SCORE,
  centerDistance,
  describePosition,
  displayLabel,
  extractQuotedLabels,
  isLikelyEchoOf,
  parseScreenIntent,
  rankElements,
  scoreLabelMatch,
  screenHints,
  screenReplies,
  tokenizeLabel,
  topCandidates,
  type ElementMatch,
} from "../lib/screenActions";

/**
 * Lets the user point at and press things on their screen by name:
 *
 *   "show me Export"   → highlights it, clicks nothing
 *   "click it"         → presses whatever is highlighted
 *   "click Export"     → finds it and presses it straight away
 *
 * Clicks only ever come from the user's own words. The assistant's replies can move the
 * highlight (`guideFromAssistantReply`) but can never press anything.
 */

/** A spoken "click it" refers to the highlight for this long after it appeared. */
const PENDING_CLICK_WINDOW_MS = 60_000;
/** A bare "yes" only counts as "click it" this soon after the app offered to click. */
const CONFIRM_WINDOW_MS = 30_000;
/** How long a highlight stays on screen when nothing else happens. */
const HIGHLIGHT_LINGER_MS = 20_000;
/** How long the "clicked" pulse stays visible. */
const CLICKED_LINGER_MS = 1_300;
/** An exact label match from Accessibility alone is good enough; otherwise also read screen text. */
const EXACT_ENOUGH_SCORE = 0.97;
/** A re-found element further away than this is treated as a different element. */
const MAX_REFIND_DRIFT_PX = 600;

export interface ScreenCommandOutcome {
  /** `false`: not a screen command (or nothing matched) — send the words to the assistant as usual. */
  handled: boolean;
  /** What to show and speak back to the user. Empty when there is nothing to say. */
  reply: string;
}

export interface ScreenCommandContext {
  /**
   * For spoken commands: what the app itself was saying aloud just now, if anything. A click
   * command made up entirely of those words is treated as the microphone hearing the app.
   */
  recentlySpokenByApp?: string;
}

const NOT_HANDLED: ScreenCommandOutcome = { handled: false, reply: "" };

function handled(reply: string): ScreenCommandOutcome {
  return { handled: true, reply };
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
   * The app itself asked whether to press this, so a short "yes" may confirm. Never set for
   * highlights that came from an assistant reply, and reset once the conversation moves on.
   */
  offeredClick: boolean;
  /** Other equally good matches, for "the other one". */
  alternatives: TargetSpot[];
}

function toSpot(match: ElementMatch): TargetSpot {
  return {
    label: match.element.label,
    role: match.element.role,
    rect: match.rect,
    elementBounds: match.element.bounds,
    source: match.element.source === "ocr" ? "ocr" : "ax",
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
  /** Bumped by every new command so a slow, superseded one cannot touch the screen afterwards. */
  const runIdRef = useRef(0);
  const busyRef = useRef(false);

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

  /** Removes the highlight and forgets what "it" refers to. */
  const clear = useCallback(() => {
    runIdRef.current += 1;
    pendingRef.current = null;
    hideOverlay();
  }, [hideOverlay]);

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

  const setPending = useCallback(
    (spot: TargetSpot, ui: UiInspectionResult, offeredClick: boolean, alternatives: TargetSpot[]) => {
      pendingRef.current = {
        ...spot,
        pid: ui.app.pid,
        monitor: ui.monitor,
        shownAtMs: Date.now(),
        offeredClick,
        alternatives,
      };
    },
    []
  );

  /**
   * Finds on-screen elements named `target`. Starts with the Accessibility tree (fast, exact
   * geometry); unless that already gives an exact label match, also reads the visible text.
   */
  const findOnScreen = useCallback(
    async (
      target: string,
      roleHint: string | null
    ): Promise<{ ui: UiInspectionResult; matches: ElementMatch[] } | null> => {
      let ui: UiInspectionResult | null = null;
      let matches: ElementMatch[] = [];

      try {
        ui = await invoke<UiInspectionResult>("inspect_active_ui", { includeText: false });
        matches = rankElements(ui.elements, target, roleHint);
      } catch {
        ui = null;
      }

      if (!ui || !matches[0] || matches[0].score < EXACT_ENOUGH_SCORE) {
        try {
          const withText = await invoke<UiInspectionResult>("inspect_active_ui", {
            includeText: true,
          });
          const textMatches = rankElements(withText.elements, target, roleHint);
          if (!ui || (textMatches[0] && (!matches[0] || textMatches[0].rank >= matches[0].rank))) {
            ui = withText;
            matches = textMatches;
          }
        } catch {
          // Screen text is unavailable (for example no Screen Recording permission); keep what we have.
        }
      }

      return ui ? { ui, matches } : null;
    },
    []
  );

  const pressSpot = useCallback(
    async (
      spot: TargetSpot,
      pid: number,
      monitor: MonitorLogicalBounds,
      runId: number
    ): Promise<ScreenCommandOutcome> => {
      if (!pid) {
        pendingRef.current = null;
        await showOverlay(spot, monitor, "guide", screenHints.here, HIGHLIGHT_LINGER_MS);
        return handled(screenReplies.unknownApp(spot.label));
      }

      await showOverlay(spot, monitor, "pilot", screenHints.clicking, CLICKED_LINGER_MS + 1_500);
      // Cancelled (Escape, bar closed) while the highlight was going up: do not click.
      if (runIdRef.current !== runId) return handled("");

      let result: ElementActivationResult;
      try {
        result = await invoke<ElementActivationResult>("activate_screen_element", {
          pid,
          rect: spot.rect,
        });
      } catch {
        result = { ok: false, method: "none", reason: "failed" };
      }

      if (result.ok) {
        pendingRef.current = null;
        void showOverlay(spot, monitor, "pilot", screenHints.clicked, CLICKED_LINGER_MS);
        return handled(
          result.method === "press_unconfirmed"
            ? screenReplies.pressedUnconfirmed(spot.label)
            : screenReplies.clicked(spot.label)
        );
      }

      // Leave it highlighted so the user can see what was meant and ask again.
      pendingRef.current = {
        ...spot,
        pid,
        monitor,
        shownAtMs: Date.now(),
        offeredClick: false,
        alternatives: [],
      };
      void showOverlay(spot, monitor, "confirm", screenHints.failed, HIGHLIGHT_LINGER_MS);
      return handled(screenReplies.failure(result.reason, spot.label));
    },
    [showOverlay]
  );

  /** "click it": make sure the highlighted element is still there, then press it. */
  const pressPending = useCallback(
    async (pending: PendingTarget, runId: number): Promise<ScreenCommandOutcome> => {
      const labelTokens = tokenizeLabel(pending.label);

      let ui: UiInspectionResult;
      try {
        ui = await invoke<UiInspectionResult>("inspect_active_ui", {
          includeText: pending.source === "ocr",
        });
      } catch {
        return handled(screenReplies.screenUnreadable());
      }
      if (runIdRef.current !== runId) return handled("");

      // The same label, closest to where it was highlighted. The screen may have scrolled.
      let refound: { rect: LogicalRect; bounds: LogicalRect; distance: number } | null = null;
      for (const el of ui.elements) {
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
        // `clear()` was not called on this path, so the run id is unchanged.
        runId
      );
    },
    [clear, pressSpot]
  );

  const runCommand = useCallback(
    async (text: string, context: ScreenCommandContext): Promise<ScreenCommandOutcome> => {
      const intent = parseScreenIntent(text);
      if (!intent) return NOT_HANDLED;

      const now = Date.now();
      const pending = pendingRef.current;
      const pendingAgeMs = pending ? now - pending.shownAtMs : Infinity;
      const livePending = pending && pendingAgeMs <= PENDING_CLICK_WINDOW_MS ? pending : null;
      const canConfirmWithYes =
        pending !== null && pending.offeredClick && pendingAgeMs <= CONFIRM_WINDOW_MS;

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
        if (livePending.alternatives.length === 0) {
          return handled(screenReplies.onlyMatch(livePending.label));
        }
        const [next, ...rest] = livePending.alternatives;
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
          offeredClick: true,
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

      // A bare "yes" is only consent right after the app itself offered to click.
      if (intent.kind === "click-pending" && !intent.explicit && !canConfirmWithYes) {
        return NOT_HANDLED;
      }

      // Everything below can end in a click. If the "command" is just words the app was saying
      // aloud a moment ago, assume the microphone heard the app and press nothing.
      const mayClick = intent.kind === "click" || intent.kind === "click-pending";
      if (
        mayClick &&
        context.recentlySpokenByApp &&
        isLikelyEchoOf(text, context.recentlySpokenByApp)
      ) {
        return handled(screenReplies.possibleEcho());
      }

      if (busyRef.current) {
        // A previous command is still touching the screen; do not stack a second action on it.
        return handled(screenReplies.busy());
      }

      const runId = ++runIdRef.current;
      busyRef.current = true;
      try {
        if (intent.kind === "click-pending") {
          const target = intent.explicit ? livePending : pending;
          if (!target) {
            // "Click it" with nothing highlighted deserves a direct answer. "Open it" or
            // "select that" is more likely part of the conversation with the assistant.
            return intent.saidClick ? handled(screenReplies.nothingHighlighted()) : NOT_HANDLED;
          }
          return await pressPending(target, runId);
        }

        // "show me X" / "click X"
        const found = await findOnScreen(intent.target, intent.roleHint);
        if (runIdRef.current !== runId) return handled("");
        if (!found) {
          return intent.kind === "click" && intent.saidClick
            ? handled(screenReplies.screenUnreadable())
            : NOT_HANDLED;
        }

        const { ui, matches } = found;
        const best = matches[0];

        if (intent.kind === "show") {
          const candidates = topCandidates(matches, SHOW_MIN_SCORE);
          if (candidates.length === 0) return NOT_HANDLED;

          const first = toSpot(candidates[0]);
          const where = describePosition(first.rect, ui.monitor);
          setPending(first, ui, true, candidates.slice(1).map(toSpot));
          await showOverlay(
            first,
            ui.monitor,
            "guide",
            candidates.length > 1 ? screenHints.offerClickOrNext : screenHints.offerClick,
            HIGHLIGHT_LINGER_MS
          );

          if (candidates.length > 1) {
            return handled(
              screenReplies.highlightedOneOfMany(candidates.length, intent.target, where)
            );
          }
          return handled(
            candidates[0].score < GUIDE_MIN_SCORE
              ? screenReplies.closestMatch(first.label, where)
              : screenReplies.highlighted(first.label, where)
          );
        }

        // intent.kind === "click"
        if (intent.soft) {
          // "Open Settings", "go to Reports": often just conversation. Only a near-exact label
          // counts, and even then it is pointed out and offered, never pressed outright.
          const offered = topCandidates(matches, CLICK_SOFT_MIN_SCORE);
          if (offered.length === 0) return NOT_HANDLED;

          const first = toSpot(offered[0]);
          const where = describePosition(first.rect, ui.monitor);
          setPending(first, ui, true, offered.slice(1).map(toSpot));
          await showOverlay(
            first,
            ui.monitor,
            "confirm",
            offered.length > 1 ? screenHints.offerClickOrNext : screenHints.confirmSpot,
            HIGHLIGHT_LINGER_MS
          );
          return handled(
            offered.length > 1
              ? screenReplies.ambiguousClick(offered.length, intent.target, where)
              : screenReplies.highlighted(first.label, where)
          );
        }

        const confident = topCandidates(matches, CLICK_MIN_SCORE);

        if (confident.length === 1) {
          return await pressSpot(toSpot(confident[0]), ui.app.pid, ui.monitor, runId);
        }

        if (confident.length > 1) {
          // Several controls carry this label. Point at one and let the user choose.
          const first = toSpot(confident[0]);
          setPending(first, ui, true, confident.slice(1).map(toSpot));
          await showOverlay(
            first,
            ui.monitor,
            "confirm",
            screenHints.offerClickOrNext,
            HIGHLIGHT_LINGER_MS
          );
          return handled(
            screenReplies.ambiguousClick(
              confident.length,
              intent.target,
              describePosition(first.rect, ui.monitor)
            )
          );
        }

        // Nothing matched well enough to click outright: show the closest thing and ask.
        if (best && best.score >= SHOW_MIN_SCORE) {
          const first = toSpot(best);
          setPending(first, ui, true, []);
          await showOverlay(first, ui.monitor, "confirm", screenHints.confirmSpot, HIGHLIGHT_LINGER_MS);
          return handled(
            screenReplies.unsureMatch(first.label, describePosition(first.rect, ui.monitor))
          );
        }

        return intent.saidClick ? handled(screenReplies.notFound(intent.target)) : NOT_HANDLED;
      } finally {
        busyRef.current = false;
      }
    },
    [clear, findOnScreen, pressPending, pressSpot, setPending, showOverlay]
  );

  /**
   * Handles one thing the user said or typed. Returns `handled: false` when it is not a screen
   * command, or names nothing that is on screen — the caller then sends it to the assistant.
   */
  const handleUtterance = useCallback(
    async (text: string, context: ScreenCommandContext = {}): Promise<ScreenCommandOutcome> => {
      const outcome = await runCommand(text, context);
      if (!outcome.handled && pendingRef.current) {
        // The conversation moved on to the assistant. A later "yes" answers the assistant,
        // not the app's earlier offer; an explicit "click it" still works.
        pendingRef.current.offeredClick = false;
      }
      return outcome;
    },
    [runCommand]
  );

  /**
   * After the assistant answers a question about the screen, highlight the first control it
   * named in quotes, if that control is really there. Guidance only: this never clicks, and a
   * plain "yes" afterwards is not treated as permission to click.
   */
  const guideFromAssistantReply = useCallback(
    async (replyText: string): Promise<void> => {
      const labels = extractQuotedLabels(replyText);
      if (labels.length === 0 || busyRef.current) return;

      const runId = runIdRef.current;
      let ui: UiInspectionResult;
      try {
        ui = await invoke<UiInspectionResult>("inspect_active_ui", { includeText: true });
      } catch {
        return;
      }
      // The user moved on (new command, cleared, closed) while the screen was being read.
      if (runIdRef.current !== runId || busyRef.current) return;

      for (const label of labels) {
        const candidates = topCandidates(rankElements(ui.elements, label, null), GUIDE_MIN_SCORE);
        if (candidates.length === 0) continue;

        const first = toSpot(candidates[0]);
        setPending(first, ui, false, candidates.slice(1).map(toSpot));
        await showOverlay(first, ui.monitor, "guide", screenHints.nextStep, HIGHLIGHT_LINGER_MS);
        return;
      }
    },
    [setPending, showOverlay]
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

  return { handleUtterance, guideFromAssistantReply, clear };
}
