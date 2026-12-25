// Layout of the bead map (Home, search progress): one bead for each document, packed in rows
// round the middle of its province.  Coordinates are those of lib/canadaMap.js.
//
// A federal case stands in the province it came from (`origin`, card version 4); a federal
// document with no single province goes to the strip below the map: laws, Supreme Court,
// federal courts, tribunals.
import { LAKE_PATH, PROVINCE_PATHS } from "./canadaMap.js";

const PITCH = 5.7; // distance between beads; smaller where a province has too many for its size
const BEAD = 0.42; // radius, as a part of the pitch
const ROW = 0.866;
const STRIP_GAP = 14;

export const STRIP = [
  { key: "laws", label: "Laws", min: 34 },
  { key: "scc", label: "Supreme Court", min: 82 },
  { key: "courts", label: "Federal courts", min: 80 },
  { key: "trib", label: "Tribunals", min: 58 },
];

export const PROVINCE_LABEL_AT = {
  BC: [6, 376], AB: [112, 400], SK: [166, 412], MB: [221, 412], ON: [392, 452], QC: [352, 292], NB: [452, 424],
  NS: [516, 416], PE: [512, 366], NL: [536, 284], YT: [0, 150], NT: [150, 176], NU: [252, 214],
};

export const rings = (path) => path.split("Z").filter((s) => s.trim())
  .map((s) => s.replace(/^M/, "").split("L").map((p) => p.trim().split(/\s+/).map(Number)));

const isLaw = (p) => p.doc_type === "statute";

// Where a document stands: a province code, a part of the federal strip, or null (place not known).
export function beadPlace(p) {
  if (p.jurisdiction !== "federal") return PROVINCE_PATHS[p.jurisdiction] ? p.jurisdiction : null;
  if (PROVINCE_PATHS[p.origin]) return p.origin;
  if (isLaw(p)) return "laws";
  if (p.court_level === "apex" || /^Supreme Court of Canada/.test(p.court || "")) return "scc";
  return p.court_level === "tribunal" || /tribunal|board|commission/i.test(p.court || "") ? "trib" : "courts";
}

const area = (r) => Math.abs(r.reduce((s, [x, y], i) => {
  const [x2, y2] = r[(i + 1) % r.length];
  return s + x * y2 - x2 * y;
}, 0)) / 2;

function inside(ring, x, y) {
  let on = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) on = !on;
  }
  return on;
}

function toEdge(shapes, x, y) {
  let best = Infinity;
  for (const r of shapes) {
    for (let i = 0; i < r.length; i++) {
      const [ax, ay] = r[i];
      const [bx, by] = r[(i + 1) % r.length];
      const dx = bx - ax;
      const dy = by - ay;
      const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
      best = Math.min(best, (ax + t * dx - x) ** 2 + (ay + t * dy - y) ** 2);
    }
  }
  return Math.sqrt(best);
}

const lakes = rings(LAKE_PATH);

// The `n` places nearest the middle of a province, in whole rows from north to south.
function packProvince(code, n) {
  const all = rings(PROVINCE_PATHS[code]).sort((a, b) => area(b) - area(a));
  const land = all.filter((r) => area(r) > 0.12 * area(all[0]));
  const edges = [...land, ...lakes];
  const xs = land.flat().map((p) => p[0]);
  const ys = land.flat().map((p) => p[1]);
  const box = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const onLand = (x, y) => land.some((r) => inside(r, x, y)) && !lakes.some((r) => inside(r, x, y));

  let middle = null;
  const step = Math.max(1, (box[1] - box[0]) / 40);
  for (let x = box[0]; x <= box[1]; x += step) {
    for (let y = box[2]; y <= box[3]; y += step) {
      if (!onLand(x, y)) continue;
      const score = toEdge(edges, x, y) + 0.16 * y; // a little south, where most people live
      if (!middle || score > middle.score) middle = { x, y, score };
    }
  }

  for (let pitch = PITCH; ; pitch *= 0.95) {
    const spots = [];
    const rows = Math.ceil((box[3] - box[2]) / (pitch * ROW));
    const cols = Math.ceil((box[1] - box[0]) / pitch);
    for (let b = -rows; b <= rows; b++) {
      for (let a = -cols; a <= cols; a++) {
        const x = middle.x + (a + 0.5 * Math.abs(b % 2)) * pitch;
        const y = middle.y + b * pitch * ROW;
        if (x < box[0] || x > box[1] || y < box[2] || y > box[3]) continue;
        if (onLand(x, y) && toEdge(edges, x, y) > pitch * 0.5) spots.push({ x, y, b, d: Math.hypot(x - middle.x, y - middle.y) });
      }
    }
    if (spots.length >= n) {
      return { r: pitch * BEAD, spots: spots.sort((p, q) => p.d - q.d).slice(0, n).sort((p, q) => p.b - q.b || p.x - q.x) };
    }
  }
}

// [{…point, place, x, y, r}] on the map, and the strip: {beads, parts: [{key, label, x}], width, height}.
export function layoutBeads(points) {
  const by = {};
  for (const p of points) {
    const place = beadPlace(p);
    if (place) (by[place] ||= []).push(p);
  }
  const order = (p) => (p.jurisdiction === "federal" ? 2 : 0) + (isLaw(p) ? 0 : 1); // the province first, laws first
  const beads = [];
  for (const code of Object.keys(PROVINCE_PATHS)) {
    if (!by[code]) continue;
    const { r, spots } = packProvince(code, by[code].length);
    by[code].slice().sort((a, b) => order(a) - order(b)).forEach((p, i) => beads.push({ ...p, place: code, x: spots[i].x, y: spots[i].y, r }));
  }

  const strip = { beads: [], parts: [] };
  const total = STRIP.reduce((s, k) => s + (by[k.key]?.length || 0), 0);
  const rows = Math.max(8, Math.ceil(Math.sqrt(total / 6)));
  let x = 0;
  for (const { key, label, min } of STRIP) {
    const docs = by[key] || [];
    if (!docs.length) continue;
    strip.parts.push({ key, label, x });
    docs.forEach((p, i) => strip.beads.push({
      ...p, place: key, r: PITCH * BEAD, x: x + (Math.floor(i / rows) + 0.5) * PITCH, y: ((i % rows) + 0.5) * PITCH }));
    x += Math.max(min, Math.ceil(docs.length / rows) * PITCH) + STRIP_GAP;
  }
  return { beads, strip: { ...strip, width: Math.max(0, x - STRIP_GAP), height: rows * PITCH } };
}

// Documents of each jurisdiction, for the Jurisdiction list.
export function countJurisdictions(points) {
  const n = {};
  for (const p of points) n[p.jurisdiction] = (n[p.jurisdiction] || 0) + 1;
  return n;
}
