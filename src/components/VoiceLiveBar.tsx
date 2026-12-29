import type { VoicePhase } from "../types";

interface Props {
  phase: VoicePhase;
  micLevel: number;
  liveTranscript: string;
  justInterrupted: boolean;
  activeToolLabel?: string | null;
  compact?: boolean;
  onSendNow: () => void;
  onQuietSpeech: () => void;
  onToggleMute: () => void;
  onEndCall: () => void;
}

const BAR_WEIGHTS = [0.55, 0.9, 1.25, 0.85, 0.6];

export function VoiceLiveBar({
  phase,
  micLevel,
  liveTranscript,
  justInterrupted,
  activeToolLabel,
  compact = false,
  onSendNow,
  onQuietSpeech,
  onToggleMute,
  onEndCall,
}: Props) {
  if (phase === "idle") return null;

  const hasLiveWords = liveTranscript.trim().length > 0;

  let badgeLabel = "Listening";
  let detailText = "Talk naturally — pauses send automatically";

  if (phase === "listening") {
    badgeLabel = justInterrupted ? "Interrupted · Listening" : "Listening";
    detailText = hasLiveWords
      ? `“${liveTranscript}”`
      : justInterrupted
      ? "Paused — go ahead with your next thought…"
      : "Talk naturally — pauses send automatically";
  } else if (phase === "capturing") {
    badgeLabel = "Checking screen";
    detailText = "Capturing your active display…";
  } else if (phase === "thinking") {
    badgeLabel = "Thinking";
    detailText = activeToolLabel ? activeToolLabel : "Processing your voice prompt…";
  } else if (phase === "creating") {
    badgeLabel = "Creating & speaking";
    detailText = "Generating reply — start talking anytime to interrupt";
  } else if (phase === "speaking") {
    badgeLabel = "Speaking";
    detailText = "Start talking anytime to pause & ask next";
  } else if (phase === "muted") {
    badgeLabel = "Mic paused";
    detailText = "Click Resume when you are ready to talk";
  }

  return (
    <div
      className={`voice-live-bar phase-${phase} ${compact ? "is-compact" : ""}`}
      role="status"
      aria-live="polite"
    >
      {/* Left Animated Visualizer (Waveform / Thinking Orb / Speaking Equalizer) */}
      <div className="voice-live-visual" aria-hidden="true">
        {phase === "thinking" || phase === "capturing" ? (
          <div className="voice-thinking-orb">
            <span />
            <span />
            <span />
          </div>
        ) : (
          <div
            className={`voice-eq-bars ${
              phase === "speaking" || phase === "creating" ? "is-speaking-anim" : ""
            }`}
          >
            {BAR_WEIGHTS.map((weight, idx) => {
              const dynamicScale =
                phase === "listening"
                  ? Math.min(1, 0.24 + micLevel * weight * 1.15)
                  : phase === "muted"
                  ? 0.2
                  : undefined;
              return (
                <span
                  key={idx}
                  className="voice-eq-bar"
                  style={
                    dynamicScale !== undefined
                      ? { transform: `scaleY(${dynamicScale.toFixed(2)})` }
                      : undefined
                  }
                />
              );
            })}
          </div>
        )}
      </div>

      {/* Center Status Pill + Live Transcript / Thinking Status */}
      <div className="voice-live-copy">
        <span className="voice-live-badge">{badgeLabel}</span>
        <span
          className={`voice-live-detail ${hasLiveWords ? "has-transcript" : ""}`}
          title={detailText}
        >
          {detailText}
        </span>
      </div>

      {/* Right Call Controls */}
      <div className="voice-live-actions">
        {phase === "listening" && hasLiveWords && (
          <button
            type="button"
            className="voice-live-chip is-primary"
            onClick={onSendNow}
            title="Send spoken prompt immediately"
          >
            Send
          </button>
        )}

        {(phase === "speaking" || phase === "creating") && (
          <button
            type="button"
            className="voice-live-chip"
            onClick={onQuietSpeech}
            title="Pause assistant speech and wait for your next prompt"
          >
            Pause
          </button>
        )}

        <button
          type="button"
          className="voice-live-chip"
          onClick={onToggleMute}
          title={phase === "muted" ? "Resume microphone" : "Temporarily mute microphone"}
        >
          {phase === "muted" ? "Resume" : "Mute"}
        </button>

        <button
          type="button"
          className="voice-live-chip is-danger"
          onClick={onEndCall}
          title="End live voice conversation"
        >
          End
        </button>
      </div>
    </div>
  );
}
