import { useRef, useState } from "react";
import { clampPane, parsePane } from "../lib/panes.js";
import { readStored, writeStored } from "../lib/storage.js";

const KEY_STEP = 24;

// A chart height the user can drag, remembered in this browser: [height, props for HeightDivider].
export function useHeight(id, { initial, min, max }) {
  const key = `legalrag.pane.${id}`;
  const [height, setHeight] = useState(() => {
    const stored = parsePane(readStored(key));
    return stored ? clampPane(stored, { min, max }) : initial;
  });
  const change = (h) => setHeight(clampPane(h, { min, max }));
  const save = (h) => writeStored(key, h == null ? null : String(clampPane(h, { min, max })));
  return [height, { height, min, max, change, save, reset: () => { setHeight(initial); save(null); } }];
}

// The draggable border under a row of charts; like PaneDivider, but up and down.
export default function HeightDivider({ label, height, min, max, change, save, reset }) {
  const drag = useRef(null); // {y, height, now} from where the drag began
  const [dragging, setDragging] = useState(false);
  const end = () => {
    if (!drag.current) return;
    if (drag.current.now != null) save(drag.current.now);
    drag.current = null;
    setDragging(false);
  };
  return (
    <div className={`height-divider ${dragging ? "on" : ""}`} role="separator" aria-orientation="horizontal" aria-label={label} tabIndex={0}
      aria-valuemin={min} aria-valuemax={max} aria-valuenow={height} title="Drag to resize, double-click to reset"
      onPointerDown={(e) => {
        if (e.button) return;
        e.preventDefault();
        e.currentTarget.focus({ preventScroll: true });
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = { y: e.pageY, height, now: null };
        setDragging(true);
      }}
      onPointerMove={(e) => {
        const from = drag.current;
        if (!from || (from.now == null && Math.abs(e.pageY - from.y) < 3)) return;
        from.now = from.height + e.pageY - from.y;
        change(from.now);
      }}
      onPointerUp={end} onLostPointerCapture={end} onDoubleClick={reset}
      onKeyDown={(e) => {
        const step = { ArrowUp: -KEY_STEP, ArrowDown: KEY_STEP }[e.key];
        if (!step && e.key !== "Enter") return;
        e.preventDefault();
        if (!step) return reset();
        change(height + step);
        save(height + step);
      }} />
  );
}
