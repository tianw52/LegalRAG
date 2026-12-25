export default function ChartDot({ x, y, r, color, label, className = "", pressed, square, onFocus, onBlur, onPick }) {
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
      {square ? <rect x={x - r * 0.9} y={y - r * 0.9} width={r * 1.8} height={r * 1.8} fill={color} className="mark" />
        : <circle cx={x} cy={y} r={r} fill={color} className="mark" />}
    </g>
  );
}
