// The part of the Similar cases map on screen: `home` (what the buttons show) until the user
// moves it.  set(fn) follows the hand; glide(to) moves there in a moment, so the eye can follow.
import { useEffect, useRef, useState } from "react";

const TIME = 260;

export function useMapView(home) {
  const [state, setState] = useState(null); // {view, moved}; null = home
  const frame = useRef(0);
  const view = state?.view || home;
  const latest = useRef(view);
  latest.current = view;
  const put = (next, moved) => {
    if (next) latest.current = next;
    setState(next && { view: next, moved });
  };
  const stop = () => cancelAnimationFrame(frame.current);
  useEffect(() => stop, []);

  const glide = (to, { back = false } = {}) => {
    stop();
    const from = latest.current;
    const start = performance.now();
    if (document.hidden || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return put(back ? null : to, true);
    const step = (now) => {
      const t = Math.min(1, Math.max(0, (now - start) / TIME));
      const e = 1 - (1 - t) ** 3;
      if (t === 1) return put(back ? null : to, true);
      put(Object.fromEntries(Object.keys(to).map((k) => [k, from[k] + (to[k] - from[k]) * e])), !back);
      frame.current = requestAnimationFrame(step);
      return undefined;
    };
    frame.current = requestAnimationFrame(step);
    return undefined;
  };
  return {
    view,
    latest: () => latest.current,
    moved: Boolean(state?.moved),
    set: (fn) => { stop(); put(fn(latest.current), true); },
    glide: (to) => glide(typeof to === "function" ? to(latest.current) : to),
    goHome: (to = home) => glide(to, { back: true }),
  };
}
