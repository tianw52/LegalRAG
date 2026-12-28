const STEP = 32; // px for each press of an arrow key

// The line between two parts of a page, one above the other: drag it, or use the arrow keys,
// to size the part below.  onResize(px), or null to go back to its own size (double click).
// The limits are those of the part's CSS (min-height, max-height).
export default function SplitLine({ below, label, onResize }) {
  const drag = (e) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    onResize(fit(below.current, below.current.getBoundingClientRect().bottom - e.clientY));
  };
  const key = (e) => {
    const by = { ArrowUp: STEP, ArrowDown: -STEP }[e.key];
    if (!by) return;
    e.preventDefault();
    onResize(fit(below.current, below.current.offsetHeight + by));
  };
  return (
    <div className="split-line" role="separator" aria-orientation="horizontal" aria-label={label} tabIndex={0}
      title="Drag to resize, double click to reset"
      onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)} onPointerMove={drag}
      onKeyDown={key} onDoubleClick={() => onResize(null)}>
      <i aria-hidden="true" />
    </div>
  );
}

function fit(part, height) {
  const { minHeight, maxHeight } = getComputedStyle(part);
  return Math.round(Math.max(parseFloat(minHeight), Math.min(parseFloat(maxHeight), height)));
}
