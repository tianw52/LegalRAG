import assert from "node:assert/strict";
import test from "node:test";
import { fitLevels, levelAt, openPlace, PERIODS, periodsOf, SINGLE, WHOLE } from "./placeDots.js";

const src = (id, year, g = "local") => ({ doc_id: id, year, g });
const CASES = [src("d", 2022), src("a", 1996), src("e", null), src("c", 2021, "federal"), src("b", 2016)];
const open = (level, cases = CASES) => openPlace({ x: 200, y: 100, periods: periodsOf(cases), level, groupOf: (c) => c.g });

test("the map opens step by step", () => {
  assert.deepEqual([1, 1.5, 2.25, 8].map(levelAt), [WHOLE, PERIODS, SINGLE, SINGLE]);
});

test("periods run from the oldest to the newest, without a year last", () => {
  const p = periodsOf(CASES);
  assert.deepEqual(p.flatMap((r) => r.cases.map((c) => c.doc_id)), ["a", "b", "c", "d", "e"]);
  assert.deepEqual([p[0].label, p.at(-1).label, p.at(-1).value], ["1995–1999", "No year", null]);
});

test("closest in there is one dot for each source, in time order and apart", () => {
  const many = Array.from({ length: 30 }, (_, i) => src(`m${i}`, 2020 + (i % 3)));
  const { rows, box } = open(SINGLE, many);
  const dots = rows.flatMap((r) => r.marks);
  assert.equal(dots.length, 30);
  assert.ok(dots.every((d, i) => !i || d.c.year >= dots[i - 1].c.year));
  assert.ok(dots.every((d, i) => dots.slice(i + 1).every((e) => Math.hypot(d.x - e.x, d.y - e.y) >= 2 * d.r)));
  assert.ok(dots.every((d) => d.x - d.r >= box.l && d.x + d.r <= box.r && d.y - d.r >= box.t && d.y + d.r <= box.b));
});

test("half way in a period is one bubble for each jurisdiction", () => {
  const two = open(PERIODS, [src("x", 2020), src("y", 2020), src("z", 2020, "federal")]).rows[0].marks;
  assert.equal(two[0].cases.length, 2);
  assert.equal(two[1].c.doc_id, "z");
});

test("a place opens only as far as its neighbours leave room", () => {
  const at = { bc: 0, ab: 50, on: 900 };
  const boxes = (p, level) => ({ l: at[p], r: at[p] + 20 + level * 60, t: 0, b: 20 });
  const got = fitLevels(["bc", "ab", "on"], SINGLE, boxes);
  assert.deepEqual(got, { bc: WHOLE, ab: SINGLE, on: SINGLE });
});
