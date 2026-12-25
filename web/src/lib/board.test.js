import assert from "node:assert/strict";
import { test } from "node:test";
import { boardItems, boardText, isKept, toggleKept } from "./board.js";
import { excerpt } from "./excerpt.js";

const run = {
  question: "Can I appeal?", board: [], evidence: [{ evidence_id: "e1", text: "The appeal is dismissed.", case_name: "A v. B", year: 2010 }],
  views: {
    chat_1: { view_id: "chat_1", title: "Cases by court", spec: { bars: [{ label: "Trial", count: 3 }] } },
    case_landscape: { spec: { documents: [{ doc_id: "d1", case_name: "C v. D", citation: "2011 BCSC 1", doc_type: "case" }] } },
  },
};
const quote = { type: "quote", ref: "e1" };

test("keeping the same thing twice takes it off again", () => {
  const kept = toggleKept(run, quote);
  assert.ok(isKept(kept, quote));
  assert.deepEqual(toggleKept(kept, quote).board, []);
  assert.ok(!isKept({ ...run, board: undefined }, quote)); // a run saved before the board
});

test("the board as text has every item that still exists", () => {
  const full = [quote, { type: "view", ref: "chat_1" }, { type: "case", ref: "d1" }, { type: "hub", ref: "court" }, { type: "quote", ref: "gone" }]
    .reduce(toggleKept, run);
  assert.equal(boardItems(full).length, 4);
  const text = boardText(full, () => "Court\n- Trial: 3");
  for (const part of ["Can I appeal?", '"The appeal is dismissed."\nA v. B, 2010', "Cases by court\n- Trial: 3", "C v. D, 2011 BCSC 1", "Court\n- Trial: 3"]) {
    assert.ok(text.includes(part), part);
  }
});

test("an excerpt starts at a sentence and ends at a word", () => {
  assert.equal(excerpt("of the house. The accused  entered."), "The accused entered.");
  assert.equal(excerpt("One two three four", 10), "One two…");
  assert.equal(excerpt("no sentence here"), "no sentence here");
});
