// My board: what the user kept from one exploration (run.board), oldest first.
//   {type: "view", ref: view_id}       a chart or map made in the chat, or the legal test
//   {type: "hub", ref: chart, filter}  a Case Hub chart with the filters it had
//   {type: "quote", ref: evidence_id}  a passage
//   {type: "case", ref: doc_id}        a case or a law
import { runCases } from "./cases.js";
import { evidenceIndex } from "./exploration.js";
import { excerpt } from "./excerpt.js";

export const same = (a, b) => a.type === b.type && a.ref === b.ref;
export const isKept = (run, item) => (run.board || []).some((b) => same(b, item));

export function toggleKept(run, item) {
  const board = run.board || [];
  return { ...run, board: isKept(run, item) ? board.filter((b) => !same(b, item)) : [...board, item] };
}

// Kept items with what they show; an item whose source is gone is left out.
export function boardItems(run) {
  const byId = evidenceIndex(run);
  const cases = Object.fromEntries(runCases(run).map((c) => [c.doc_id, c]));
  return (run.board || []).map((b) => {
    if (b.type === "view") return { ...b, view: run.views[b.ref] };
    if (b.type === "quote") return { ...b, passage: byId[b.ref] };
    if (b.type === "case") return { ...b, doc: cases[b.ref] };
    return { ...b, cases: Object.values(cases) };
  }).filter((b) => b.view || b.passage || b.doc || b.cases?.length);
}

const about = (d) => [d.case_name, d.citation !== d.case_name && d.citation, d.court, d.year].filter(Boolean).join(", ");

// The board as plain text, to paste into an email or a document.
export function boardText(run, hubText) {
  const parts = boardItems(run).map((b) => {
    if (b.view) return [b.view.title, ...(b.view.spec?.bars || []).map((x) => `- ${x.label}: ${x.count}`)].join("\n");
    if (b.passage) return `"${excerpt(b.passage.text, 600)}"\n${about(b.passage)}${b.passage.url ? `\n${b.passage.url}` : ""}`;
    if (b.doc) return `${about(b.doc)}${b.doc.url ? `\n${b.doc.url}` : ""}`;
    return hubText(b);
  });
  return [`My question: ${run.question}`, ...parts, "General information, not legal advice. Please check the sources."].join("\n\n");
}
