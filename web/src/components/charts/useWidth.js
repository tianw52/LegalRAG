// Pixel size of an element, kept current with a ResizeObserver, so SVG charts can
// draw at real size (round dots, readable text) instead of stretching a viewBox.
// Falls back to `initial` before the first measure and where ResizeObserver is
// missing (server render in tests).
import { useEffect, useRef, useState } from "react";

export default function useWidth(initial = 640, initialHeight = 0) {
  const ref = useRef(null);
  const [[width, height], setSize] = useState([initial, initialHeight]);
  useEffect(() => {
    const node = ref.current;
    if (!node || typeof ResizeObserver === "undefined") return undefined;
    const ro = new ResizeObserver(([entry]) => {
      const [w, h] = [Math.round(entry.contentRect.width), Math.round(entry.contentRect.height)];
      if (w > 0) setSize((s) => (s[0] === w && s[1] === h ? s : [w, h]));
    });
    ro.observe(node);
    return () => ro.disconnect();
  }, []);
  return [ref, width, height];
}
