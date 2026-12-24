export default function ChartDot({ x, y, r, color, label, className = "", pressed, onFocus, onBlur, onPick }) {
  return (
    <g className={`chart-dot ${className}`} role="button" tabIndex={0} aria-pressed={pressed} aria-label={label}
      onFocus={(e) => e.currentTarget.matches(":focus-visible") && onFocus()}
      onBlur={onBlur}
      onClick={(e) => {
        if (e.detail) return;
        e.stopPropagation();
        onPick();
      }}
      onKeyDown={(e) => {
        if (e.key !== "Enter" && e.key !== " ") return;
        e.preventDefault();
        onPick();
      }}>
      <circle cx={x} cy={y} r={r} fill={color} className="mark" />
    </g>
  );
}
