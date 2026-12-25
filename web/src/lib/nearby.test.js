import assert from "node:assert/strict";
import test from "node:test";
import { cardAbove, cardLeft, centreOn, inView, missedNearby, panView, pickDot, placeLabels, shortName, splitPoints, viewBox, zoomView } from "./nearby.js";

const card = (level) => ({ court_level: level });
const cases = [
  { doc_id: "a", doc_type: "case", jurisdiction: "BC", band: "strong", relevance: 0.9, court_level: "appeal", card: card("appeal"), year: 2020 },
  { doc_id: "b", doc_type: "case", jurisdiction: "federal", band: "weak", relevance: 0.1, court_level: "superior", card: card("superior"), year: 1999 },
];
const points = [
  { doc_id: "b", x: 0.8, y: 0.8, jurisdiction: "federal", court_level: "superior", doc_type: "case", year: 1999 },
  { doc_id: "a", x: 0.2, y: 0.3, jurisdiction: "BC", court_level: "appeal", doc_type: "case", year: 2020 },
  { doc_id: "c", x: 0.25, y: 0.3, jurisdiction: "BC", court_level: "tribunal", doc_type: "case", year: 2015 },
  { doc_id: "s", x: 0.5, y: 0.5, jurisdiction: "ON", court_level: null, doc_type: "statute", year: 2001 },
];

test("a card stays inside the map and goes where the screen has room", () => {
  assert.deepEqual(cardLeft(400, 800), { width: 320, left: 240 });
  assert.deepEqual(cardLeft(10, 800), { width: 320, left: 0 });
  assert.deepEqual(cardLeft(790, 800), { width: 320, left: 480 });
  assert.deepEqual(cardLeft(100, 300), { width: 300, left: 0 });
  assert.equal(cardAbove(300, 200, 800), false);
  assert.equal(cardAbove(700, 200, 800), true);
  assert.equal(cardAbove(150, 200, 300), false);
  assert.equal(cardAbove(190, 200, 300), true);
});

test("sources and the rest of the collection are split, best source first", () => {
  const { mine, off, rest } = splitPoints(points, cases, {}, "BC");
  assert.deepEqual(mine.map((c) => c.doc_id), ["a", "b"]);
  assert.equal(off.length, 0);
  assert.deepEqual(rest.map((c) => c.doc_id), ["c", "s"]);
});

test("a relevance filter keeps the left-out sources and does not touch the collection", () => {
  const { mine, off, rest } = splitPoints(points, cases, { band: "strong" }, "BC");
  assert.deepEqual([mine, off].map((l) => l.map((c) => c.doc_id)), [["a"], ["b"]]);
  assert.equal(rest.length, 2);
});

test("a jurisdiction filter narrows the collection too", () => {
  const { mine, rest } = splitPoints(points, cases, { jurisdiction: "local" }, "BC");
  assert.deepEqual([mine, rest].map((l) => l.map((c) => c.doc_id)), [["a"], ["c"]]);
});

test("the view is the whole map, or a box around the sources that is never too tight", () => {
  assert.equal(viewBox("all", points, null).x1, 1.02);
  const one = viewBox("near", [points[1]], null);
  assert.ok(Math.abs(one.x1 - one.x0 - 0.22) < 1e-9 && inView(points[1], one) && !inView(points[0], one));
  assert.equal(viewBox("mine", [], null).x0, -0.02);
});

test("labels do not cover each other or leave the plot", () => {
  const out = placeLabels([{ x: 10, y: 50, text: "first label" }, { x: 12, y: 52, text: "second" }, { x: 195, y: 90, text: "right edge" }], { width: 200 });
  assert.deepEqual(out.map((l) => [l.text, l.y]), [["first label", 50], ["second", 70], ["right edge", 90]]);
  assert.ok(out[2].box.r <= 195);
  const full = placeLabels([{ x: 50, y: 50, text: "no room" }], { width: 100, taken: [{ l: 0, r: 100, t: 0, b: 100 }] });
  assert.equal(full.length, 0);
  const [mid] = placeLabels([{ x: 2, y: 10, text: "centred" }], { width: 200, centred: true });
  assert.ok(mid.box.l >= 0);
});

test("close documents the search could have found come first; a law from elsewhere says it does not apply", () => {
  const q = { nearest: [{ doc_id: "s" }, { doc_id: "alta" }, { doc_id: "c" }] };
  const all = [...points, { doc_id: "alta", x: 0.4, y: 0.4, jurisdiction: "AB", doc_type: "case" }];
  const bc = missedNearby(q, all, cases, { province: "BC", filtered: true });
  assert.deepEqual(bc.map((p) => [p.doc_id, p.why]), [
    ["c", null],
    ["s", "Law of Ontario, does not apply in British Columbia"],
    ["alta", null],
  ]);
  const open = missedNearby(q, all, cases, { province: "all", filtered: false });
  assert.deepEqual(open.map((p) => [p.doc_id, p.elsewhere]), [["s", false], ["alta", false], ["c", false]]);
});

test("the pointer picks the closest dot, a source before a small dot under it", () => {
  const big = { r: 7, reach: 6, items: [{ id: "a", px: 100, py: 100 }, { id: "b", px: 108, py: 100 }] };
  const small = { r: 3, reach: 5, items: [{ id: "s", px: 118, py: 100 }, { id: "under", px: 100, py: 101 }] };
  const at = (x, y, reach) => pickDot(x, y, [big, small], reach)?.id;
  assert.equal(at(100, 101), "a");
  assert.equal(at(107, 100), "b");
  assert.equal(at(118, 100), "s");
  assert.equal(at(118, 107), "s");
  assert.equal(at(118, 110), undefined);
  assert.equal(at(118, 110, 14), "s");
});

test("documents near the question that were not retrieved, closest first", () => {
  const q = { nearest: [{ doc_id: "a" }, { doc_id: "s" }, { doc_id: "gone" }, { doc_id: "c" }] };
  assert.deepEqual(missedNearby(q, points, cases).map((p) => p.doc_id), ["s", "c"]);
  assert.deepEqual(missedNearby(null, points, cases), []);
  assert.equal(missedNearby(q, points, cases, { k: 1 }).length, 1);
  assert.equal(shortName({ case_name: "x".repeat(50) }).length, 34);
});

const near = (a, b) => Object.keys(b).forEach((k) => assert.ok(Math.abs(a[k] - b[k]) < 1e-9, `${k}: ${a[k]} is not ${b[k]}`));

test("zooming keeps the point under the pointer and has limits", () => {
  const v = { x0: 0.2, x1: 0.6, y0: 0.2, y1: 0.6 };
  near(zoomView(v, 0.5, { x: 0.3, y: 0.6 }), { x0: 0.25, x1: 0.45, y0: 0.4, y1: 0.6 });
  near(zoomView(v, 0.5), { x0: 0.3, x1: 0.5, y0: 0.3, y1: 0.5 });
  const [small, wide] = [zoomView(v, 0.0001), zoomView(v, 1000)].map((z) => z.x1 - z.x0);
  assert.ok(Math.abs(small - 0.03) < 1e-9 && Math.abs(wide - 1.04) < 1e-9);
});

test("dragging moves the map, never off the collection, and a document can be centred", () => {
  const v = { x0: 0.2, x1: 0.6, y0: 0.2, y1: 0.6 };
  near(panView(v, 0.1, -0.1), { x0: 0.3, x1: 0.7, y0: 0.1, y1: 0.5 });
  near(panView(v, 9, 0), { x0: 0.72, x1: 1.12, y0: 0.2, y1: 0.6 });
  near(centreOn(v, { x: 0.5, y: 0.5 }), { x0: 0.3, x1: 0.7, y0: 0.3, y1: 0.7 });
});
