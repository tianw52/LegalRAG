// Pixel width of an element, kept current with a ResizeObserver, so SVG charts can
// draw at real size (round dots, readable text) instead of stretching a viewBox.
// Falls back to `initial` before the first measure and where ResizeObserver is
// missing (server render in tests).
import { useEffect, useRef, useState } from "react";

export default function useWidth(initial = 640) {
  const ref = useRef(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    const node = ref.current;
    if (!node || typeof ResizeObserver === "undefined") return undefined;
    const ro = new ResizeObserver(([entry]) => {
      const w = Math.round(entry.contentRect.width);
      if (w > 0) setWidth(w);
    });
    ro.observe(node);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}
