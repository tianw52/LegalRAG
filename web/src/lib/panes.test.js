import assert from "node:assert/strict";
import test from "node:test";
import { clampPane, paneRange, parsePane } from "./panes.js";

test("a pane keeps its own minimum and leaves the other pane its minimum", () => {
  const range = paneRange(1200, 320, 480);
  assert.deepEqual(range, { min: 320, max: 720 });
  assert.equal(clampPane(100, range), 320);
  assert.equal(clampPane(500.4, range), 500);
  assert.equal(clampPane(5000, range), 720);
});

test("a row too narrow for both minimums keeps the pane at its minimum", () => {
  assert.deepEqual(paneRange(600, 320, 480), { min: 320, max: 320 });
});

test("only a usable stored width counts", () => {
  assert.equal(parsePane("420"), 420);
  for (const bad of [null, "", "abc", "0", "-5", "Infinity"]) assert.equal(parsePane(bad), null);
});
