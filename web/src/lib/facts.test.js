import assert from "node:assert/strict";
import { test } from "node:test";
import { factState, openFacts, runFacts } from "./facts.js";

const fact = (id, status) => ({ id, status, text: id });

test("a fact is what the user says, else what the question says, else assumed or open", () => {
  assert.deepEqual(factState(fact("a", "stated")), { value: "yes", from: "said", text: "You said yes" });
  assert.deepEqual(factState(fact("a", "assumed")), { value: "yes", from: "assumed", text: "Assumed yes" });
  assert.equal(factState(fact("a", "unknown")).text, "Not sure");
  assert.equal(factState(fact("a", "assumed"), { a: "no" }).text, "You said no");
  assert.equal(factState(fact("a", "stated"), { a: "unsure" }).from, "unsure");
});

test("facts the question never mentions are asked before assumed ones", () => {
  const facts = [fact("a", "stated"), fact("b", "assumed"), fact("c", "unknown"), fact("d", "unknown")];
  assert.deepEqual(openFacts(facts, { d: "yes" }).map((f) => f.id), ["c", "b"]);
});

test("passage ids are taken out of the fact text", () => {
  const run = { evidence: [{ evidence_id: "e1", case_name: "R v A" }],
    views: { fact_toggle: { spec: { facts: [{ id: "f1", text: "It was locked [e1].", why_it_matters: "", if_changed: "As in [e1]" }] } } } };
  assert.equal(runFacts(run)[0].text, "It was locked.");
  assert.equal(runFacts(run)[0].if_changed, "As in R v A");
});
