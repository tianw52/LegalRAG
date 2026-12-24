import assert from "node:assert/strict";
import { test } from "node:test";
import { heatBlocks, nearParts, spearman } from "./relevance.js";

const rel = [
  { start: 0, end: 100, score: 0.5, level: 0.2 },
  { start: 100, end: 200, score: 0.9, level: 1 },
  { start: 180, end: 280, score: 0.85, level: 0.9 },
  { start: 300, end: 400, score: 0.8, level: 0.8 },
];

test("near parts skip what the sources already show and overlapping picks", () => {
  const parts = nearParts(rel, [{ char_start: 120, char_end: 150 }]);
  assert.deepEqual(parts.map((p) => p.start), [180, 300]);
});

test("near parts keep only the closest quarter of the case", () => {
  assert.deepEqual(nearParts(rel, []).map((p) => p.start), [100, 300]);
});

test("heat blocks place parts by text position and favour close parts", () => {
  const b = heatBlocks(rel, 400);
  assert.equal(b[1].top, 25);
  assert.ok(b[1].opacity > b[3].opacity && b[3].opacity > b[0].opacity);
  assert.deepEqual(heatBlocks(rel, 0), []);
});

test("spearman is 1 for the same order, -1 for the reverse, null when too short", () => {
  assert.equal(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1);
  assert.equal(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1);
  assert.equal(spearman([1, 2], [1, 2]), null);
});
