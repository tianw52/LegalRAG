import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { clampPane, paneRange, parsePane } from "../lib/panes.js";
import { readStored, writeStored } from "../lib/storage.js";

const KEY_STEP = 24;
const WIDE = "(min-width: 961px)"; // below this the panes stack or the Ask panel floats (theme.css)

// The draggable border between two panes of a flex row; put it between them.
//
//   id          where the width is remembered in this browser
//   sized       which neighbour gets the width, "prev" or "next"; the other one fills the row
//   min         smallest width of the sized pane; minOther, of the other one
//   stackBelow  row width under which the CSS stacks the panes: no divider there
//
// Until the user drags, the CSS decides the widths.  Arrow keys move it, a double click or
// Enter goes back to the CSS widths.
export default function PaneDivider({ id, label, sized = "next", min = 320, minOther = 480, stackBelow = 0 }) {
  const ref = useRef(null);
  const key = `legalrag.pane.${id}`;
  const want = useRef(undefined);
  if (want.current === undefined) want.current = parsePane(readStored(key));
  const drag = useRef(null); // {x, width} where the drag began
  const [dragging, setDragging] = useState(false);

  const panes = () => {
    const el = ref.current;
    const [pane, other] = sized === "prev"
      ? [el.previousElementSibling, el.nextElementSibling]
      : [el.nextElementSibling, el.previousElementSibling];
    return { el, pane, other, range: paneRange(el.parentElement.clientWidth, min, minOther) };
  };

  const apply = useCallback(() => {
    const { el, pane, other, range } = panes();
    if (!pane || !other) return;
    const beside = window.matchMedia(WIDE).matches && el.parentElement.clientWidth >= stackBelow;
    el.hidden = !beside;
    const width = beside && want.current != null ? clampPane(want.current, range) : null;
    pane.style.flex = width == null ? "" : `0 0 ${width}px`;
    pane.style.maxWidth = width == null ? "" : "none";
    other.style.flex = width == null ? "" : "1 1 0px";
    if (!beside) return;
    el.setAttribute("aria-valuemin", range.min);
    el.setAttribute("aria-valuemax", range.max);
    el.setAttribute("aria-valuenow", width ?? Math.round(pane.getBoundingClientRect().width));
  }, [sized, min, minOther, stackBelow]); // eslint-disable-line react-hooks/exhaustive-deps

  useLayoutEffect(apply); // every render: a neighbour may be a new element

  // A layout effect, so that it stops before the element is gone
  useLayoutEffect(() => {
    const row = ref.current.parentElement;
    const sizes = new ResizeObserver(apply);
    sizes.observe(row);
    window.addEventListener("resize", apply);
    return () => {
      sizes.disconnect();
      window.removeEventListener("resize", apply);
    };
  }, [apply]);

  // The panes outlive the divider when only it goes away (the Ask panel closes)
  useLayoutEffect(() => {
    const { pane, other } = panes();
    return () => {
      for (const p of [pane, other]) {
        if (p) p.style.flex = p.style.maxWidth = "";
      }
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const set = (width) => {
    want.current = width == null ? null : clampPane(width, panes().range);
    apply();
  };
  const save = () => writeStored(key, want.current == null ? null : String(want.current));
  const widthNow = () => panes().pane.getBoundingClientRect().width;
  const towards = sized === "prev" ? 1 : -1; // moving right grows the pane before, shrinks the one after

  const onPointerDown = (e) => {
    if (e.button !== 0) return;
    e.preventDefault(); // no text selection
    e.currentTarget.focus({ preventScroll: true });
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, width: widthNow(), moved: false };
    setDragging(true);
  };
  const onPointerMove = (e) => {
    const from = drag.current;
    if (!from || (!from.moved && Math.abs(e.clientX - from.x) < 3)) return;
    from.moved = true;
    set(from.width + (e.clientX - from.x) * towards);
  };
  const onDragEnd = () => {
    if (!drag.current) return;
    if (drag.current.moved) save();
    drag.current = null;
    setDragging(false);
  };
  const reset = () => {
    set(null);
    save();
  };
  const onKeyDown = (e) => {
    const step = { ArrowLeft: -KEY_STEP, ArrowRight: KEY_STEP }[e.key];
    if (!step && e.key !== "Enter") return;
    e.preventDefault();
    if (!step) return reset();
    set(widthNow() + step * towards);
    save();
  };

  return (
    <div ref={ref} className={`pane-divider sized-${sized} ${dragging ? "on" : ""}`} role="separator" aria-orientation="vertical"
      aria-label={label} tabIndex={0} title="Drag to resize, double-click to reset"
      onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onDragEnd} onLostPointerCapture={onDragEnd}
      onDoubleClick={reset} onKeyDown={onKeyDown} />
  );
}
