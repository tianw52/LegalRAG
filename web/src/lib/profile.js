// Laws and citations among the cases of one run, for the Case Hub and the reader.  Pure functions over lib/cases.js runCases() items, no React.
import { statutesOf } from "./cases.js";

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
