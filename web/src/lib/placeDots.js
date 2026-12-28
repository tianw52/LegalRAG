// The Case Hub's map, closer up: a jurisdiction opens into rows of years, then into one dot for
// each source, oldest first (components/charts/JurisdictionMap.jsx).  Sizes are screen pixels.
import { inSpan, yearColumns } from "./hub.js";

export const DOT = 7;
const PITCH = 2 * DOT + 5;
const PER_LINE = 8;
const ROWS = 6; // at most, for the years of all sources
const CHAR = 8.6;
const GAP = 6;
const NO_YEAR = "No year";

export const WHOLE = 0; // one bubble for each jurisdiction
export const PERIODS = 1;
export const SINGLE = 2;
export const levelAt = (zoom) => (zoom >= 2.2 ? SINGLE : zoom >= 1.45 ? PERIODS : WHOLE);

const periodRadius = (n) => 11 + 2.2 * Math.sqrt(n);
const periodLabel = ({ from, to }) => (from === to ? `${from}` : to - from === 9 ? `${from}s` : `${from}–${to}`);

// Sources in time order as [{label, value, cases}], oldest first; those without a year come last.
export function periodsOf(cases, all = cases) {
  const byYear = cases.filter((c) => c.year).sort((a, b) => a.year - b.year);
  const rows = (yearColumns(all, ROWS)?.columns || []).map((col) => ({
    label: periodLabel(col), value: col.value, cases: byYear.filter((c) => inSpan({ from: c.year, to: c.year }, col.value)),
  }));
  return [...rows, { label: NO_YEAR, value: null, cases: cases.filter((c) => !c.year) }].filter((r) => r.cases.length);
}

// One jurisdiction opened at (x, y): {box, rows: [{label, value, x, y, marks}]}.  A mark is a
// source {c, x, y, r} or, at PERIODS, a bubble of several {group, cases, x, y, r}.
export function openPlace({ x, y, periods, level, groupOf }) {
  const labelW = Math.max(...periods.map((p) => p.label.length)) * CHAR + GAP;
  const rows = periods.map((p) => {
    if (level === SINGLE) {
      const lines = Math.ceil(p.cases.length / PER_LINE);
      return {
        ...p, w: Math.min(p.cases.length, PER_LINE) * PITCH, h: Math.max(24, lines * PITCH + GAP),
        marks: p.cases.map((c, i) => ({ c, r: DOT, x: ((i % PER_LINE) + 0.5) * PITCH, y: (Math.floor(i / PER_LINE) - (lines - 1) / 2) * PITCH })),
      };
    }
    let at = 0;
    const marks = [...new Set(p.cases.map(groupOf))].map((group) => {
      const cases = p.cases.filter((c) => groupOf(c) === group);
      const r = cases.length === 1 ? DOT : periodRadius(cases.length);
      at += 2 * r + 3;
      return { ...(cases.length === 1 ? { c: cases[0] } : { group, cases }), r, x: at - r - 3, y: 0 };
    });
    return { ...p, w: at, h: Math.max(24, 2 * Math.max(...marks.map((m) => m.r)) + 4), marks };
  });
  const w = labelW + Math.max(...rows.map((r) => r.w));
  const h = rows.reduce((s, r) => s + r.h, 0);
  const left = x - w / 2;
  let top = y - h / 2;
  return {
    box: { l: left, r: left + w, t: top, b: top + h },
    rows: rows.map((r) => {
      const cy = top + r.h / 2;
      top += r.h;
      return { label: r.label, value: r.value, x: left, y: cy, marks: r.marks.map((m) => ({ ...m, x: left + labelW + m.x, y: cy + m.y })) };
    }),
  };
}

const overlap = (a, b) => a.l < b.r && b.l < a.r && a.t < b.b && b.t < a.b;

// How far each place opens: `level`, or less where it would cover its neighbour.
// boxes(place, level) → the box it takes; places: ids.  Returns {place: level}.
export function fitLevels(places, level, boxes) {
  const at = Object.fromEntries(places.map((p) => [p, level]));
  const size = (p) => {
    const b = boxes(p, at[p]);
    return (b.r - b.l) * (b.b - b.t);
  };
  for (;;) {
    let step = null;
    for (const [i, p] of places.entries()) {
      for (const q of places.slice(i + 1)) {
        if ((at[p] || at[q]) && overlap(boxes(p, at[p]), boxes(q, at[q]))) {
          step = !at[q] || (at[p] && size(p) >= size(q)) ? p : q;
          break;
        }
      }
      if (step) break;
    }
    if (!step) break;
    at[step] -= 1;
  }
  // A neighbour that closed later can have left room again
  for (const p of places) {
    const free = (l) => places.every((q) => q === p || !overlap(boxes(p, l), boxes(q, at[q])));
    while (at[p] < level && free(at[p] + 1)) at[p] += 1;
  }
  return at;
}
