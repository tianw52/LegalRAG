// One horizontal bar split into segments by count (e.g. the outcomes of one court level),
// drawn as on the "Outcome breakdown" canvas: 2px gaps, each segment showing its count.
// Segment width = value / scale, so sibling bars compare by case count (scale = the
// largest row total).  Segments are buttons when `onSegment` is given; `selected`
// marks the chosen segment key.
// segments: [{key, label, value, color, fg?, title?}]  (fg = count text colour, title = hover text)
export default function StackedBar({ segments, scale, onSegment, selected, height = 32, label, showCounts = true }) {
  const total = segments.reduce((n, s) => n + s.value, 0);
  const max = scale || total || 1;
  return (
    <span className="stacked-bar" style={{ height }} role={onSegment ? "group" : "img"}
      aria-label={label ? `${label}: ${total} cases` : undefined}>
      {segments.filter((s) => s.value > 0).map((s) => {
        const style = { width: `${(s.value / max) * 100}%`, background: s.color, color: s.fg || "var(--ink)" };
        const title = s.title || `${s.label}: ${s.value}`;
        const text = showCounts ? s.value : null;
        return onSegment ? (
          <button key={s.key} type="button" className={`stack-seg seg-${s.key} ${selected === s.key ? "on" : ""}`} style={style}
            title={title} aria-label={title} aria-pressed={selected === s.key} onClick={() => onSegment(s.key)}>
            {text}
          </button>
        ) : (
          <span key={s.key} className={`stack-seg seg-${s.key}`} style={style} title={title}>{text}</span>
        );
      })}
    </span>
  );
}
