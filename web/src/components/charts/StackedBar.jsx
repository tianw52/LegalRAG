// One horizontal bar split into segments by count (e.g. outcomes of a court level).
// Length is relative to `scale` (the largest total among sibling bars), so bars
// compare by case count; n is shown at the end.  Segments are buttons when
// `onSegment` is given; `selected` marks the chosen segment key.
// segments: [{key, label, value, color, title?}] (title = hover text, default "label: value")
export default function StackedBar({ segments, scale, onSegment, selected, height = 14, label }) {
  const total = segments.reduce((n, s) => n + s.value, 0);
  const width = scale ? (total / scale) * 100 : 100;
  return (
    <div className="stacked" aria-label={label ? `${label}: ${total} cases` : undefined}>
      <div className="stacked-bar" style={{ width: `${width}%`, height }}>
        {segments.filter((s) => s.value > 0).map((s) => {
          const style = { flex: s.value, background: s.color };
          const title = s.title || `${s.label}: ${s.value}`;
          return onSegment ? (
            <button key={s.key} type="button" className={`seg ${selected === s.key ? "on" : ""}`} style={style}
              title={title} aria-label={title} aria-pressed={selected === s.key} onClick={() => onSegment(s.key)} />
          ) : (
            <i key={s.key} style={style} title={title} />
          );
        })}
      </div>
      <span className="stacked-n mono small">{total}</span>
    </div>
  );
}
