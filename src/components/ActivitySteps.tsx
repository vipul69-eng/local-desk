import { useState } from "react";
import type { ToolStep } from "../types";

interface ActivityStepsProps {
  steps: ToolStep[];
  /** The reply these steps belong to is still being written. */
  active: boolean;
}

/** A finished reply with more steps than this folds them into one line. */
const FOLD_ABOVE = 3;

/**
 * What the assistant did while answering (searched, clicked, typed, scrolled…), as a short
 * list: a spinner on the step in progress, a tick on the finished ones.
 *
 * Once the reply is no longer being written, a step that never finished (the user stopped the
 * reply, or it failed) can no longer be in progress, so it gets a quiet dash instead of a
 * spinner that would turn forever. That also covers chats saved with such a step.
 */
export function ActivitySteps({ steps, active }: ActivityStepsProps) {
  const [expanded, setExpanded] = useState(false);
  if (steps.length === 0) return null;

  const foldable = !active && steps.length > FOLD_ABOVE;
  const shown = foldable && !expanded ? steps.slice(-1) : steps;

  return (
    <div className="activity-steps">
      {foldable && (
        <button
          type="button"
          className="activity-steps-toggle"
          onClick={() => setExpanded((open) => !open)}
          aria-expanded={expanded}
        >
          {expanded ? "Hide steps" : `${steps.length} steps`}
        </button>
      )}
      <ol className="activity-steps-list">
        {shown.map((step) => {
          const done = step.status === "done";
          const stopped = !done && !active;
          const stateClass = done ? "is-done" : stopped ? "is-stopped" : "is-running";
          return (
            <li
              key={step.stepId}
              className={`activity-step ${stateClass}`}
              title={stopped ? "Stopped before it finished" : undefined}
            >
              <span className="activity-step-mark" aria-hidden="true">
                {done ? (
                  <svg width="10" height="10" viewBox="0 0 12 12" fill="none">
                    <path
                      d="M2.5 6.4 5 8.8l4.6-5.4"
                      stroke="currentColor"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                ) : stopped ? (
                  <svg width="10" height="10" viewBox="0 0 12 12" fill="none">
                    <path
                      d="M3.5 6h5"
                      stroke="currentColor"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                    />
                  </svg>
                ) : (
                  <span className="activity-step-spinner" />
                )}
              </span>
              <span className="activity-step-label">{step.label}</span>
              {stopped && <span className="activity-step-sr"> (stopped)</span>}
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/** Three quiet dots shown while the assistant has not written anything yet. */
export function TypingDots({ label = "Thinking" }: { label?: string }) {
  return (
    <span className="typing-dots" role="status" aria-label={label}>
      <span />
      <span />
      <span />
    </span>
  );
}
