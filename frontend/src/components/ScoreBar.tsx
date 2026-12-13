interface ScoreBarProps {
  value: number; // 0..1
  showPercent?: boolean;
}

export function ScoreBar({ value, showPercent = true }: ScoreBarProps) {
  const clamped = Math.max(0, Math.min(1, value));
  const pct = Math.round(clamped * 1000) / 10;
  const color =
    clamped >= 0.85
      ? "var(--pass)"
      : clamped >= 0.6
        ? "var(--warn)"
        : "var(--fail)";

  return (
    <div className="score-bar-wrap">
      <div className="score-bar-track">
        <div
          className="score-bar-fill"
          style={{ width: `${pct}%`, background: color }}
        />
      </div>
      <span className="mono" style={{ fontSize: 12, fontWeight: 600, minWidth: 44, textAlign: "right" }}>
        {showPercent ? `${pct.toFixed(1)}%` : clamped.toFixed(2)}
      </span>
    </div>
  );
}
