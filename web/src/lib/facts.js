// The facts the answer turns on (fact_toggle view) and the user's answers to them.
// run.answers[factId] = "yes" | "no" | "unsure" is shared by the Overview, the facts page
// and the legal test (lib/legalTest.js).
import { cleanDetail } from "./outline.js";

export const FACT_KEY = [
  { key: "said", label: "You said" },
  { key: "assumed", label: "Assumed" },
  { key: "unsure", label: "Not sure" },
];

export const FACT_ANSWERS = [
  { value: "yes", label: "Yes" },
  { value: "no", label: "No" },
  { value: "unsure", label: "Not sure" },
];

export function runFacts(run) {
  const names = Object.fromEntries((run?.evidence || []).map((e) => [e.evidence_id, e]));
  return (run?.views?.fact_toggle?.spec?.facts || []).map((f) => ({
    ...f, text: cleanDetail(f.text, names), why_it_matters: cleanDetail(f.why_it_matters, names),
    if_changed: cleanDetail(f.if_changed, names) }));
}

// {value, from, text}: what we take the fact to be, and who says so.
export function factState(fact, answers = {}) {
  const a = answers[fact.id];
  const value = a || (fact.status === "unknown" ? "unsure" : "yes");
  if (value === "unsure") return { value, from: "unsure", text: "Not sure" };
  const from = a || fact.status === "stated" ? "said" : "assumed";
  return { value, from, text: `${from === "said" ? "You said" : "Assumed"} ${value}` };
}

// Facts worth asking about first: the ones nobody has settled.
export function openFacts(facts, answers = {}) {
  return facts.filter((f) => f.status !== "stated" && !answers[f.id])
    .sort((a, b) => (a.status === "unknown" ? 0 : 1) - (b.status === "unknown" ? 0 : 1));
}
