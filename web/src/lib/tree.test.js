import assert from "node:assert/strict";
import { test } from "node:test";
import { layoutRules, layoutTree } from "./tree.js";

const n = (id, ...children) => ({ item: { id }, children });
const places = (cells) => Object.fromEntries(cells.map((c) => [c.node.item.id, [c.x, c.row]]));
function apart({ cells, width }) {
  for (const a of cells) {
    assert.ok(a.x >= 0 && a.x <= width - 1);
    for (const b of cells) if (a !== b && a.row === b.row) assert.ok(Math.abs(a.x - b.x) >= 1);
  }
}

test("a question is centred above its answers, yes and no side by side", () => {
  const { cells, width, rows } = layoutTree([n("q1", n("q2", n("yes2"), n("no2")), n("no1"))]);
  assert.deepEqual(places(cells), { q1: [1, 0], q2: [0.5, 1], yes2: [0, 2], no2: [1, 2], no1: [1.5, 1] });
  assert.deepEqual([width, rows], [2.5, 3]);
});

test("boxes in a row never touch, also when both branches go on", () => {
  const side = (p) => n(p, n(`${p}1`), n(`${p}2`, n(`${p}3`), n(`${p}4`)));
  apart(layoutTree([n("a", side("b"), side("c"))]));
});

test("a chain with a yes and a no at every step runs straight down", () => {
  const step = (p, next) => n(p, n(`${p}yes`), n(`${p}no`), next);
  const { cells, width } = layoutTree([step("a", step("b", step("c", n("end", n("last")))))]);
  assert.equal(width, 3);
  for (const id of ["a", "b", "c", "end"]) assert.equal(places(cells)[id][0], 1);
});

test("many parts of a rule stand in two rows, the lower ones under the gaps", () => {
  const seven = layoutRules([n("r", ...[1, 2, 3, 4, 5, 6, 7].map((i) => n(`p${i}`)))]);
  assert.equal(seven.width, 4);
  assert.deepEqual(seven.cells.map((c) => c.x), [1.5, 0, 1, 2, 3, 0.5, 1.5, 2.5]);
  apart(seven);
  const nested = layoutRules([n("r", n("p1", n("deep")), ...[2, 3, 4, 5, 6].map((i) => n(`p${i}`)))]);
  assert.deepEqual(places(nested.cells).deep, [2.5, 3]);
  assert.equal(nested.rows, 4);
  apart(nested);
});
