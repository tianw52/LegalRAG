// What-if facts (fact_toggle view) and the user's answers to them.
// run.answers[factId] = "yes" | "no" | "unsure" is shared by the Overview's
// "Help narrow it down" and the What-if toggles.

import { cleanDetail } from "./outline.js";

export const FACT_STATUS = {
  stated: { label: "You said", color: "var(--ink)" },
  assumed: { label: "We assumed", color: "var(--federal)" },
  unknown: { label: "Not mentioned", color: "var(--local)" },
};

export function runFacts(run) {
  const names = Object.fromEntries((run?.evidence || []).map((e) => [e.evidence_id, e]));
  return (run?.views?.fact_toggle?.spec?.facts || []).map((f) => ({
    ...f, text: cleanDetail(f.text, names), why_it_matters: cleanDetail(f.why_it_matters, names),
    if_changed: cleanDetail(f.if_changed, names) }));
}

export function offLabel(facts, answers) {
  const off = facts.filter((f) => factIsOff(f, answers));
  const denied = off.filter((f) => answers[f.id] === "no").length;
  if (off.length && !denied) return "you did not mention";
  if (off.length && denied === off.length) return "you marked as not true";
  return "not true or not mentioned";
}

// Off = "what if this were not true".  Unanswered facts the user never
// mentioned start off, so their consequence is visible.
export function factIsOff(fact, answers) {
  const a = answers[fact.id];
  return a === "no" || ((a == null || a === "unsure") && fact.status === "unknown");
}
