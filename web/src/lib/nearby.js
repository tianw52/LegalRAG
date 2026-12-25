import { filterCases } from "./cases.js";
import { jurisdictionGroup, placeInText } from "./jurisdiction.js";

export const OUTSIDE = "#B3B1A7"; // a document that is not among the sources

export const SHOW = [
  { value: "near", label: "Near your sources" },
  { value: "all", label: "Whole collection" },
];

const COLLECTION_FILTERS = ["jurisdiction", "court_level", "doc_type", "years"];
const PAD = 0.05;
const MIN_SPAN = 0.22;
const NUDGE = [0, 20, -20, 40, -40, 60, -60];
const FULL = { x0: -0.02, x1: 1.02, y0: -0.02, y1: 1.02 };

export function splitPoints(points, cases, filter, province) {
  const byId = new Map(cases.map((c) => [c.doc_id, c]));
  const kept = new Set(filterCases(cases, filter, { province }).map((c) => c.doc_id));
  const wide = Object.fromEntries(COLLECTION_FILTERS.filter((k) => filter?.[k] != null).map((k) => [k, filter[k]]));
  const mine = [];
  const off = [];
  const rest = [];
  for (const p of points) {
    const c = byId.get(p.doc_id);
    if (c) (kept.has(p.doc_id) ? mine : off).push({ ...c, x: p.x, y: p.y });
    else rest.push({ ...p, doc_type: p.doc_type === "statute" ? "statute" : "case" });
  }
  mine.sort((a, b) => (b.relevance || 0) - (a.relevance || 0));
  return { mine, off, rest: filterCases(rest, wide, { province }) };
}

export function viewBox(show, mine, question) {
  const at = [...mine, ...(question ? [question] : [])];
  if (show === "all" || !at.length) return FULL;
  const box = (k) => {
    const v = at.map((p) => p[k]);
    const lo = Math.min(...v) - PAD;
    const hi = Math.max(...v) + PAD;
    const grow = Math.max(0, MIN_SPAN - (hi - lo)) / 2;
    return [lo - grow, hi + grow];
  };
  const [x0, x1] = box("x");
  const [y0, y1] = box("y");
  return { x0, x1, y0, y1 };
}

// The map moved by hand: zoomed by k around a point, dragged, or brought to a document.  It
// stops at MIN_SIZE and the whole collection, and an edge can be pulled in by a quarter.
const MIN_SIZE = 0.03;
const MAX_SIZE = FULL.x1 - FULL.x0;
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

function side(lo, hi, k, at, shift = 0) {
  const size = clamp((hi - lo) * k, MIN_SIZE, MAX_SIZE);
  const start = clamp(at - ((at - lo) / (hi - lo)) * size + shift, FULL.x0 - size / 4, FULL.x1 - (size * 3) / 4);
  return [start, start + size];
}

export function zoomView(v, k, at = { x: (v.x0 + v.x1) / 2, y: (v.y0 + v.y1) / 2 }) {
  const [x0, x1] = side(v.x0, v.x1, k, at.x);
  const [y0, y1] = side(v.y0, v.y1, k, at.y);
  return { x0, x1, y0, y1 };
}

export function panView(v, dx, dy) {
  const [x0, x1] = side(v.x0, v.x1, 1, v.x0, dx);
  const [y0, y1] = side(v.y0, v.y1, 1, v.y0, dy);
  return { x0, x1, y0, y1 };
}

export const centreOn = (v, p) => panView(v, p.x - (v.x0 + v.x1) / 2, p.y - (v.y0 + v.y1) / 2);

export const inView = (p, v) => p.x >= v.x0 && p.x <= v.x1 && p.y >= v.y0 && p.y <= v.y1;

export function cardLeft(x, width, max = 320) {
  const w = Math.min(max, width);
  return { width: w, left: Math.round(Math.min(Math.max(x - w / 2, 0), width - w)) };
}

export function cardAbove(dotY, need, screen) {
  const below = screen - dotY;
  if (below >= need) return false;
  return dotY >= need || dotY > below;
}

export function pickDot(x, y, groups, reach) {
  let best = null;
  for (const g of groups) {
    for (const p of g.items) {
      const d = Math.hypot(p.px - x, p.py - y);
      const gap = Math.max(0, d - g.r);
      if (gap > (reach ?? g.reach)) continue;
      if (!best || gap < best.gap || (gap === best.gap && g === best.g && d < best.d)) best = { p, g, gap, d };
    }
  }
  return best && best.p;
}

export function placeLabels(items, { width, charW = 6.6, centred = false, taken = [] } = {}) {
  const boxes = [...taken];
  const out = [];
  for (const it of items) {
    const w = it.text.length * charW;
    const mid = Math.min(Math.max(it.x - w / 2, 4), width - w - 4);
    const spots = centred ? NUDGE.map((dy) => [mid, it.y + dy, "middle"])
      : [[it.x + 11, it.y, "start"], [it.x - 11 - w, it.y, "end"], [mid, it.y + 18, "middle"], [mid, it.y - 18, "middle"]];
    for (const [l, y, anchor] of spots) {
      const box = { l, r: l + w, t: y - 8, b: y + 8 };
      if (l >= 0 && box.r <= width && boxes.every((b) => box.r < b.l || box.l > b.r || box.b < b.t || box.t > b.b)) {
        boxes.push(box);
        out.push({ ...it, y, box, anchor, tx: anchor === "start" ? l : anchor === "end" ? l + w : l + w / 2 });
        break;
      }
    }
  }
  return out;
}

export function shortName(c, max = 34) {
  const s = c.case_name || c.citation || "";
  return s.length > max ? `${s.slice(0, max - 1).trimEnd()}…` : s;
}

export function missedNearby(question, points, cases, { province, filtered, k = 3 } = {}) {
  if (!question?.nearest) return [];
  const mine = new Set(cases.map((c) => c.doc_id));
  const byId = new Map(points.map((p) => [p.doc_id, p]));
  const home = placeInText(province);
  const found = question.nearest.filter((n) => !mine.has(n.doc_id) && byId.has(n.doc_id)).map((n) => {
    const p = byId.get(n.doc_id);
    const elsewhere = Boolean(filtered) && jurisdictionGroup(p.jurisdiction, province) === "other";
    const why = elsewhere && p.doc_type === "statute" ? `Law of ${placeInText(p.jurisdiction)}, does not apply in ${home}` : null;
    return { ...p, elsewhere, why };
  });
  return [...found.filter((p) => !p.elsewhere), ...found.filter((p) => p.elsewhere)].slice(0, k);
}
