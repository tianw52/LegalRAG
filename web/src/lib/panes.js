// Widths of two panes with a draggable border between them (components/PaneDivider.jsx).

// The widths the sized pane may take in a row `total` px wide, leaving the other pane its minimum.
export function paneRange(total, min, minOther) {
  return { min, max: Math.max(min, Math.floor(total - minOther)) };
}

export function clampPane(width, range) {
  return Math.round(Math.min(Math.max(width, range.min), range.max));
}

// A stored width, or null when there is none (or it is not a usable number).
export function parsePane(stored) {
  const n = Number(stored);
  return stored && Number.isFinite(n) && n > 0 ? n : null;
}
