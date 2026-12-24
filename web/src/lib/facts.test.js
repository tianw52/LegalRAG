import assert from "node:assert/strict";
import test from "node:test";
import { offLabel, runFacts } from "./facts.js";

test("facts read without inline source ids", () => {
  const fact = { id: "f1", text: "You quit.", status: "stated", why_it_matters: "Courts ask why [e1], [e2]. It decides the case [e1, e3].",
    if_changed: "As seen in [e1], the claim fails.", evidence_ids: ["e1"] };
  const [f] = runFacts({ evidence: [{ evidence_id: "e1", case_name: "Smith v Jones" }], views: { fact_toggle: { spec: { facts: [fact] } } } });
  assert.equal(f.why_it_matters, "Courts ask why. It decides the case.");
  assert.equal(f.if_changed, "As seen in Smith v Jones, the claim fails.");
  assert.deepEqual([f.id, f.text, f.evidence_ids], ["f1", "You quit.", ["e1"]]);
  assert.deepEqual(runFacts(undefined), []);
});

test("the count of facts that are off says why they are off", () => {
  const facts = [{ id: "a", status: "stated" }, { id: "b", status: "unknown" }, { id: "c", status: "unknown" }];
  assert.equal(offLabel(facts, {}), "you did not mention");
  assert.equal(offLabel(facts, { b: "unsure" }), "you did not mention");
  assert.equal(offLabel(facts, { a: "no" }), "not true or not mentioned");
  assert.equal(offLabel(facts, { a: "no", b: "yes", c: "yes" }), "you marked as not true");
  assert.equal(offLabel(facts, { b: "yes", c: "yes" }), "not true or not mentioned");
});
