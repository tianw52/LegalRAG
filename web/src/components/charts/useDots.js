import { useEffect, useState } from "react";
import { pickDot } from "../../lib/nearby.js";

const TOUCH_REACH = 14;

export function pickAt(e, groups) {
  const box = e.currentTarget.getBoundingClientRect();
  const touch = (e.nativeEvent.pointerType ?? "mouse") === "touch";
  return pickDot(e.clientX - box.left, e.clientY - box.top, groups, touch ? TOUCH_REACH : undefined);
}

export function useHover() {
  const [over, setOver] = useState(null);
  useEffect(() => {
    if (!over) return undefined;
    const escape = (e) => e.key === "Escape" && setOver(null);
    document.addEventListener("keydown", escape);
    return () => document.removeEventListener("keydown", escape);
  }, [over]);
  return [over, setOver];
}

export default function useDots(items, r) {
  const [over, setOver] = useHover();
  const groups = [{ r, reach: 6, items }];
  return {
    hovered: items.find((i) => i.c.doc_id === over),
    setOver,
    onMove: (e) => e.pointerType !== "touch" && setOver(pickAt(e, groups)?.c.doc_id ?? null),
    pick: (e) => pickAt(e, groups)?.c,
  };
}
