// Data for the Case profile tab (P1, P3–P6) and the reader's citation panel (P5 B).
// Pure functions over lib/cases.js runCases() items, no React.  Design and the
// reasons behind each chart: docs/proposals/metadata_charts.src.html.
//
// Every function takes the cases already filtered by the shared filter, so the
// charts follow run.filter like Sources and Outcomes.
import { COURT_LEVELS, PARTY_TYPES, partyPair, statutesOf } from "./cases.js";

const byRelevance = (a, b) => (b.relevance ?? -1) - (a.relevance ?? -1);

// P1: cases with a word count, shortest first, and their median length.
export function lengths(cases) {
  const known = cases.filter((c) => c.card?.word_count > 0).sort((a, b) => a.card.word_count - b.card.word_count);
  const median = known.length ? known[Math.floor(known.length / 2)].card.word_count : null;
  return { cases: known, median };
}

// "6.8k words" style short count.
export function shortCount(n) {
  if (n == null) return "";
  return n >= 10000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
}

// Log-scale position (0–1) of a word count on the fixed 300 to 100k axis.
export const LENGTH_TICKS = [300, 1000, 3000, 10000, 30000, 100000];
export function lengthPos(words) {
  const lo = Math.log10(LENGTH_TICKS[0]);
  const hi = Math.log10(LENGTH_TICKS[LENGTH_TICKS.length - 1]);
  const v = Math.log10(Math.min(Math.max(words || 0, LENGTH_TICKS[0]), LENGTH_TICKS[LENGTH_TICKS.length - 1]));
  return (v - lo) / (hi - lo);
}

// P3: one row per court level in hierarchy order (cases only, not statutes), each with
// its cases by relevance.  Levels with no case are left out except the four main ones,
// so the ladder keeps its shape.
const LADDER_ALWAYS = new Set(["apex", "appeal", "superior", "tribunal"]);
export function courtLadder(cases) {
  const decisions = cases.filter((c) => c.doc_type === "case");
  return COURT_LEVELS.map((l) => ({
    value: l.key,
    label: l.key === "unknown" ? "Unknown level" : l.label,
    cases: decisions.filter((c) => c.court_level === l.key).sort(byRelevance),
  })).filter((r) => r.cases.length || LADDER_ALWAYS.has(r.value));
}

// P4: statutes named by at least `min` of the cases, most cases first (ties by label).
// [{key, label, cases}]
export function statutesInCommon(cases, min = 2) {
  const rows = new Map();
  for (const c of cases) {
    for (const s of statutesOf(c)) {
      if (!rows.has(s.key)) rows.set(s.key, { key: s.key, label: s.label, cases: [] });
      const row = rows.get(s.key);
      if (!row.cases.includes(c)) row.cases.push(c);
    }
  }
  return [...rows.values()].filter((r) => r.cases.length >= min)
    .sort((a, b) => b.cases.length - a.cases.length || a.label.localeCompare(b.label));
}

// P5: citation links among these cases (card.cites lists the question's cases a case
// cites).  cites(id) = cases it cites, citedBy(id) = cases citing it; newest first.
export function citationLinks(cases) {
  const byId = new Map(cases.map((c) => [c.doc_id, c]));
  const cites = new Map();
  const citedBy = new Map();
  let count = 0;
  for (const c of cases) {
    for (const t of c.card?.cites || []) {
      const target = byId.get(t);
      if (!target || target === c) continue;
      count += 1;
      if (!cites.has(c.doc_id)) cites.set(c.doc_id, []);
      cites.get(c.doc_id).push(target);
      if (!citedBy.has(t)) citedBy.set(t, []);
      citedBy.get(t).push(c);
    }
  }
  const newest = (list) => (list || []).slice().sort((a, b) => (b.year ?? 0) - (a.year ?? 0));
  return {
    count,
    cites: (id) => newest(cites.get(id)),
    citedBy: (id) => newest(citedBy.get(id)),
  };
}

// P5 A: cases cited by at least one of the others, most cited first (ties by relevance).
// [{case, by: [citing cases]}]
export function mostCited(cases) {
  const links = citationLinks(cases);
  return cases.map((c) => ({ case: c, by: links.citedBy(c.doc_id) }))
    .filter((r) => r.by.length)
    .sort((a, b) => b.by.length - a.by.length || byRelevance(a.case, b.case));
}

// P6: first-named (rows) by second-named (columns) party type, the cases in each cell.
// {types, cells: {"government|individual": [cases]}, max, known}
export function partyGrid(cases) {
  const cells = {};
  let known = 0;
  for (const c of cases) {
    const pair = partyPair(c);
    if (!pair) continue;
    known += 1;
    (cells[pair] ||= []).push(c);
  }
  const max = Math.max(0, ...Object.values(cells).map((l) => l.length));
  return { types: PARTY_TYPES, cells, max, known };
}

// P2: where each retrieved passage sits in its document, 0 (start) to 1 (end).
// [{evidence_id, at, score}]; empty when the card has no char_count (old demo).
export function passagePositions(c, passages) {
  const total = c.card?.char_count;
  if (!total) return [];
  return passages
    .filter((p) => p.doc_id === c.doc_id && p.char_start != null)
    .map((p) => ({ evidence_id: p.evidence_id, at: Math.min(1, p.char_start / total), score: p.rerank_score }));
}
