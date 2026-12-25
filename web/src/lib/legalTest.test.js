import assert from "node:assert/strict";
import { test } from "node:test";
import { answerOf, answerPatch, layoutTest, testPath, testTree } from "./legalTest.js";

const q = (id, parent, edge_label, more = {}) => ({ id, parent, edge_label, label: `${id}?`, node_type: "question", evidence_ids: ["e1"], ...more });
const end = (id, parent, edge_label, label = id) => ({ ...q(id, parent, edge_label), label, node_type: "outcome", outcome: "allowed" });
const items = [
  q("q1", null, null, { fact_id: "f1", fact_answer: "no" }),
  q("q2", "q1", "Yes"), end("no1", "q1", "No"), end("yes2", "q2", "Yes"), end("no2", "q2", "No"),
];
const roots = testTree({ items });
const facts = [{ id: "f1", status: "unknown" }];
const ends = (state) => testPath(roots, { facts, ...state }).end.item.id;

test("the path stops at the first open question", () => {
  assert.equal(ends({}), "q1");
  assert.equal(ends({ answers: { f1: "no" } }), "q2");
  assert.equal(ends({ answers: { f1: "no" }, testAnswers: { q2: "No" } }), "no2");
});

test("a fact answers its question, also when the question is worded the other way round", () => {
  assert.equal(answerOf(roots[0], { facts, answers: { f1: "yes" } }), "No");
  assert.equal(ends({ answers: { f1: "yes" } }), "no1");
  assert.deepEqual(answerPatch(roots[0], "Yes", facts), { answers: { f1: "no" } });
  assert.deepEqual(answerPatch(roots[0], null, facts), { answers: { f1: "unsure" } });
});

test("a question without a fact keeps its own answer", () => {
  const q2 = roots[0].children[0];
  assert.deepEqual(answerPatch(q2, "Yes", facts), { testAnswers: { q2: "Yes" } });
  assert.equal(answerOf(roots[0], { facts: [], answers: { f1: "yes" }, testAnswers: { q1: "Yes" } }), "Yes");
});

test("a conclusion that points back to a question leads there", () => {
  const again = testTree({ items: [...items.slice(0, 2), end("no1", "q1", "No", "Go to the question: q2?"), ...items.slice(3)] });
  const { reached, end: at } = testPath(again, { facts, answers: { f1: "yes" } });
  assert.equal(at.item.id, "q2");
  assert.ok(reached.has("no1"));
});

test("the next question is below, everything else to the right, and no two share a place", () => {
  const { cells, cols, rows } = layoutTest(roots);
  const at = Object.fromEntries(cells.map((c) => [c.node.item.id, [c.col, c.row]]));
  assert.deepEqual(at, { q1: [0, 0], q2: [0, 1], no1: [2, 0], yes2: [1, 1], no2: [0, 2] });
  assert.equal(new Set(cells.map((c) => `${c.col},${c.row}`)).size, cells.length);
  assert.deepEqual([cols, rows], [3, 3]);
});
