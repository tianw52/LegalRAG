// Lengths, laws and citations among the cases of one run, for Sources, the Case Hub and the
// reader's citation panel.  Pure functions over lib/cases.js runCases() items, no React.
import { statutesOf } from "./cases.js";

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

// Statutes named by at least `min` of the cases, most cases first (ties by label).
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

// Citation links among these cases (card.cites lists the question's cases a case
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

// Where each retrieved passage sits in its document, 0 (start) to 1 (end).
// [{evidence_id, at, score}]; empty when the card has no char_count (old demo).
export function passagePositions(c, passages) {
  const total = c.card?.char_count;
  if (!total) return [];
  return passages
    .filter((p) => p.doc_id === c.doc_id && p.char_start != null)
    .map((p) => ({ evidence_id: p.evidence_id, at: Math.min(1, p.char_start / total), score: p.rerank_score }));
}
