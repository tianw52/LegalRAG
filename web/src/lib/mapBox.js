// The part {x, y, w, h} of a drawing that is on screen, moved by hand (components/charts/JurisdictionMap.jsx).
const DEEPEST = 12;
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

// The middle of what is shown stays on the drawing.
const keep = (b, full) => ({
  ...b,
  x: clamp(b.x, full.x - b.w / 2, full.x + full.w - b.w / 2),
  y: clamp(b.y, full.y - b.h / 2, full.y + full.h - b.h / 2),
});

// k < 1 zooms in, around the point `at`; never further out than the whole drawing.
export function zoomBox(b, k, full, at = { x: b.x + b.w / 2, y: b.y + b.h / 2 }) {
  const w = clamp(b.w * k, full.w / DEEPEST, full.w);
  const by = w / b.w;
  if (w === full.w) return full;
  return keep({ x: at.x - (at.x - b.x) * by, y: at.y - (at.y - b.y) * by, w, h: b.h * by }, full);
}

export const panBox = (b, dx, dy, full) => keep({ ...b, x: b.x + dx, y: b.y + dy }, full);

// Where the drawing lands in a W × H element that shows all of the box, centred.
export function fitBox(b, W, H) {
  const scale = Math.min(W / b.w, H / b.h) || 1;
  const [ox, oy] = [(W - b.w * scale) / 2, (H - b.h * scale) / 2];
  return {
    scale,
    toScreen: (x, y) => ({ x: ox + (x - b.x) * scale, y: oy + (y - b.y) * scale }),
    toMap: (px, py) => ({ x: b.x + (px - ox) / scale, y: b.y + (py - oy) / scale }),
  };
}
