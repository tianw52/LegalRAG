import { useRef } from "react";

const STEP = 32; // px for each press of an arrow key

// The line between two parts of a page, one above the other: drag it, or use the arrow keys,
// to size the part below.  onResize(px), or null to go back to its own size (double click).
// The limits are those of the part's CSS (min-height, max-height).
//   corner  the same handle as a small grip in the top right corner of a box; mouse and touch only
export default function SplitLine({ below, label, onResize, corner = false }) {
  const grab = useRef(0); // px from the top of the part to the pointer
  const start = (e) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    grab.current = e.clientY - below.current.getBoundingClientRect().top;
  };
  const drag = (e) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    onResize(fit(below.current, below.current.getBoundingClientRect().bottom - e.clientY + grab.current));
  };
  const key = (e) => {
    const by = { ArrowUp: STEP, ArrowDown: -STEP }[e.key];
    if (!by) return;
    e.preventDefault();
    onResize(fit(below.current, below.current.offsetHeight + by));
  };
  const mouse = { onPointerDown: start, onPointerMove: drag, onDoubleClick: () => onResize(null), title: "Drag to resize, double click to reset" };
  if (corner) {
    return (
      <span className="split-corner" aria-hidden="true" {...mouse}>
        <svg width="16" height="16" viewBox="0 0 16 16"><path d="M2 2 14 14M8 2l6 6" /></svg>
      </span>
    );
  }
  return (
    <div className="split-line" role="separator" aria-orientation="horizontal" aria-label={label} tabIndex={0}
      onKeyDown={key} {...mouse}>
      <i aria-hidden="true" />
    </div>
  );
}

function fit(part, height) {
  const { minHeight, maxHeight } = getComputedStyle(part);
  return Math.round(Math.max(parseFloat(minHeight), Math.min(parseFloat(maxHeight), height)));
}
