import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { OverlayTargetPayload } from "../types";

function normalizeStyleKind(raw?: string | null): "guide" | "pilot" | "confirm" {
  const s = (raw ?? "guide").toLowerCase();
  if (s.includes("confirm") || s.includes("warn") || s.includes("amber")) {
    return "confirm";
  }
  if (s.includes("pilot") || s.includes("pulse") || s.includes("act")) {
    return "pilot";
  }
  return "guide";
}

export function ScreenOverlayView() {
  const [target, setTarget] = useState<OverlayTargetPayload | null>(null);

  useEffect(() => {
    document.documentElement.classList.add("screen-overlay-transparent");
    document.body.classList.add("screen-overlay-transparent");

    let disposed = false;
    const unsubs: Array<() => void> = [];

    invoke<OverlayTargetPayload | null>("get_overlay_state")
      .then((initial) => {
        if (!disposed && initial) {
          setTarget(initial);
        }
      })
      .catch(() => {});

    async function wireListeners() {
      const unUpdate = await listen<OverlayTargetPayload>("screen-overlay-update", (e) => {
        if (!disposed) {
          setTarget(e.payload);
        }
      });
      if (disposed) {
        unUpdate();
        return;
      }
      unsubs.push(unUpdate);

      const unClear = await listen("screen-overlay-clear", () => {
        if (!disposed) {
          setTarget(null);
        }
      });
      if (disposed) {
        unClear();
        return;
      }
      unsubs.push(unClear);
    }

    void wireListeners();

    return () => {
      disposed = true;
      unsubs.forEach((fn) => fn());
      document.documentElement.classList.remove("screen-overlay-transparent");
      document.body.classList.remove("screen-overlay-transparent");
    };
  }, []);

  if (!target) {
    return null;
  }

  const modeKind = normalizeStyleKind(target.style);
  const mon = target.monitorBounds;
  const viewW = Math.max(1, mon.width || window.innerWidth);
  const viewH = Math.max(1, mon.height || window.innerHeight);

  const pad = 5;
  let boxLayout: {
    left: number;
    top: number;
    width: number;
    height: number;
    placeTooltipBelow: boolean;
    tooltipLeft: number;
    tooltipTop: number;
  } | null = null;

  if (target.rect && target.rect.width > 0 && target.rect.height > 0) {
    const rawX = target.rect.x - mon.x;
    const rawY = target.rect.y - mon.y;
    const left = Math.max(2, rawX - pad);
    const top = Math.max(2, rawY - pad);
    const width = Math.min(viewW - left - 2, target.rect.width + pad * 2);
    const height = Math.min(viewH - top - 2, target.rect.height + pad * 2);

    const placeTooltipBelow = top < 74;
    const tooltipLeft = Math.max(16, Math.min(left, viewW - 340));
    const tooltipTop = placeTooltipBelow ? top + height + 10 : Math.max(12, top - 10);

    boxLayout = {
      left,
      top,
      width: Math.max(12, width),
      height: Math.max(12, height),
      placeTooltipBelow,
      tooltipLeft,
      tooltipTop,
    };
  }

  const badgePrimary = target.stepText?.trim() || "";
  const badgeSecondary =
    target.label?.trim() && !badgePrimary.includes(target.label.trim())
      ? target.label.trim()
      : "";
  const hasTooltip = Boolean(badgePrimary || badgeSecondary);

  return (
    <div className={`screen-overlay-stage screen-overlay-${modeKind}`} aria-hidden="true">
      {/* Subtle perimeter border glow indicating active Guide / Pilot / Confirm state */}
      <div className="screen-overlay-perimeter" />

      {/* Glowing animated highlight ring around the target UI element */}
      {boxLayout && (
        <div
          key={`${Math.round(boxLayout.left)}-${Math.round(boxLayout.top)}-${modeKind}`}
          className="screen-overlay-target-ring"
          style={{
            left: `${boxLayout.left}px`,
            top: `${boxLayout.top}px`,
            width: `${boxLayout.width}px`,
            height: `${boxLayout.height}px`,
          }}
        >
          <span className="screen-overlay-pulse" />
        </div>
      )}

      {/* Floating tooltip badge anchored to the target (or top-center if non-element instruction) */}
      {hasTooltip && (
        <div
          className={`screen-overlay-tooltip ${
            boxLayout
              ? boxLayout.placeTooltipBelow
                ? "is-below"
                : "is-above"
              : "is-centered"
          }`}
          style={
            boxLayout
              ? {
                  left: `${boxLayout.tooltipLeft}px`,
                  top: `${boxLayout.tooltipTop}px`,
                }
              : undefined
          }
        >
          <span className="screen-overlay-tooltip-dot" />
          <div className="screen-overlay-tooltip-copy">
            {badgePrimary && (
              <span className="screen-overlay-tooltip-step">{badgePrimary}</span>
            )}
            {badgeSecondary && (
              <span className="screen-overlay-tooltip-label">{badgeSecondary}</span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
