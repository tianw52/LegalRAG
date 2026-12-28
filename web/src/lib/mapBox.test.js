import assert from "node:assert/strict";
import test from "node:test";
import { fitBox, panBox, zoomBox } from "./mapBox.js";

const FULL = { x: 0, y: 0, w: 600, h: 480 };

test("zooming keeps the point under the pointer in place", () => {
  const at = { x: 150, y: 120 };
  const b = zoomBox(FULL, 0.5, FULL, at);
  assert.deepEqual(b, { x: 75, y: 60, w: 300, h: 240 });
  assert.deepEqual(fitBox(b, 600, 480).toScreen(at.x, at.y), fitBox(FULL, 600, 480).toScreen(at.x, at.y));
});

test("zoom stops at the whole drawing and at the deepest level", () => {
  assert.deepEqual(zoomBox({ x: 75, y: 60, w: 300, h: 240 }, 9, FULL), FULL);
  assert.equal(zoomBox(FULL, 0.001, FULL).w, 50);
});

test("the middle of the view stays on the drawing", () => {
  const b = { x: 75, y: 60, w: 300, h: 240 };
  assert.equal(panBox(b, 9999, 0, FULL).x, 450);
  assert.equal(panBox(b, 0, -9999, FULL).y, -120);
});

test("screen and drawing positions convert both ways", () => {
  const f = fitBox({ x: 75, y: 60, w: 300, h: 240 }, 900, 480);
  const p = f.toScreen(200, 100);
  const back = f.toMap(p.x, p.y);
  assert.ok(Math.abs(back.x - 200) < 1e-9 && Math.abs(back.y - 100) < 1e-9);
});
