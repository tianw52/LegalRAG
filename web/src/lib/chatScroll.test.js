import assert from "node:assert/strict";
import test from "node:test";
import { questionPosition, readerMoved } from "./chatScroll.js";

test("a short reply is shown to its end, a long one stays at the question", () => {
  assert.equal(questionPosition({ questionTop: 900, scrollHeight: 1200, clientHeight: 600 }), 600);
  assert.equal(questionPosition({ questionTop: 900, scrollHeight: 2400, clientHeight: 600 }), 900);
  assert.equal(questionPosition({ questionTop: 0, scrollHeight: 300, clientHeight: 600 }), 0);
});

test("scrolling up or down counts as reading", () => {
  const box = { scrollHeight: 2400, clientHeight: 600 };
  assert.equal(readerMoved(900, { ...box, scrollTop: 900 }), false);
  assert.equal(readerMoved(900, { ...box, scrollTop: 700 }), true);
  assert.equal(readerMoved(900, { ...box, scrollTop: 1100 }), true);
});

test("a box that grew or a text that got shorter does not count as reading", () => {
  assert.equal(readerMoved(900, { scrollTop: 780, scrollHeight: 1500, clientHeight: 720 }), false);
});
