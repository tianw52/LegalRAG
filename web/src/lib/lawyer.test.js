import assert from "node:assert/strict";
import test from "node:test";
import { legalAid, lawyerPrep, lawyerText } from "./lawyer.js";

const run = {
  question: "Can I get my deposit back?",
  plan: { lawyer_questions: ["Is there a deadline for me?"] },
  answers: { f2: "yes", f3: "unsure" },
  views: {
    fact_toggle: { spec: { facts: [
      { id: "f1", status: "stated", text: "You paid a deposit." },
      { id: "f2", status: "unknown", text: "You left in May." },
      { id: "f3", status: "unknown", text: "You gave your new address in writing." },
    ] } },
    case_landscape: { spec: { documents: [
      { doc_id: "a", case_name: "Doe v. Roe", citation: "2020 BCSC 1", url: "https://canlii.ca/t/x", evidence_ids: ["e1"] }] } },
  },
};

test("facts already given or answered are left out", () => {
  assert.deepEqual(lawyerPrep(run).facts.map((f) => f.id), ["f3"]);
});

test("the text holds the question, the list and the sources", () => {
  const t = lawyerText(run);
  assert.match(t, /^My question: Can I get my deposit back\?/);
  assert.match(t, /- Is there a deadline for me\?/);
  assert.match(t, /- Doe v\. Roe, 2020 BCSC 1, https:\/\/canlii\.ca\/t\/x/);
});

test("an exploration without these parts still works", () => {
  assert.deepEqual(lawyerPrep({ question: "q", views: {}, answers: {} }).questions, []);
  assert.equal(lawyerText({ question: "q", views: {}, answers: {} }), "My question: q");
  assert.equal(legalAid("BC").name, "Legal Aid BC");
  assert.equal(legalAid("NU"), null);
});
