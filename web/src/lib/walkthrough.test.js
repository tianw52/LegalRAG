import assert from "node:assert/strict";
import test from "node:test";
import { firstTime, homeSteps, litArea, placeCard, scrollFor, showAgain } from "./walkthrough.js";

const DESKTOP = { w: 1440, h: 900 };
const PHONE = { w: 390, h: 844 };
const CARD = { w: 340, h: 180 };
const inside = (p, card, view) => p.x >= 0 && p.y >= 0 && p.x + card.w <= view.w && p.y + card.h <= view.h;
const overlaps = (p, card, lit) => p.x < lit.x + lit.w && lit.x < p.x + card.w && p.y < lit.y + lit.h && lit.y < p.y + card.h;

test("the lit area is padded and stops at the window's edges", () => {
  assert.deepEqual(litArea({ x: 32, y: 100, width: 200, height: 50 }, 12, DESKTOP), { x: 20, y: 88, w: 224, h: 74 });
  assert.deepEqual(litArea({ x: 1384, y: 61, width: 56, height: 2344 }, 0, DESKTOP), { x: 1384, y: 61, w: 56, h: 839 });
});

test("the card goes on the side the step asks for", () => {
  const lit = { x: 20, y: 316, w: 1024, h: 399 };
  const p = placeCard(lit, CARD, DESKTOP, "right");
  assert.equal(p.side, "right");
  assert.ok(inside(p, CARD, DESKTOP) && !overlaps(p, CARD, lit));
});

test("without room on that side it goes above or below, and stays in the window", () => {
  const card = { w: 340, h: 190 };
  for (const [lit, side] of [[{ x: 4, y: 150, w: 382, h: 260 }, "right"], [{ x: 322, y: 776, w: 52, h: 52 }, "left"]]) {
    const p = placeCard(lit, card, PHONE, side);
    assert.ok(["above", "below"].includes(p.side));
    assert.ok(inside(p, card, PHONE) && !overlaps(p, card, lit));
  }
});

test("the arrow points at the lit area", () => {
  const lit = { x: 322, y: 776, w: 52, h: 52 };
  const p = placeCard(lit, CARD, PHONE, "above");
  assert.ok(p.x + p.arrow >= lit.x && p.x + p.arrow <= lit.x + lit.w);
});

test("a section that fills the window gets the card at the bottom, without an arrow", () => {
  const p = placeCard({ x: 0, y: 0, w: 390, h: 844 }, CARD, PHONE, "right");
  assert.equal(p.side, null);
  assert.equal(p.arrow, null);
  assert.ok(inside(p, CARD, PHONE));
});

test("it scrolls only when the section or its card would not be seen", () => {
  assert.equal(scrollFor({ x: 32, y: 150, width: 760, height: 142 }, CARD, DESKTOP), 0);
  assert.equal(scrollFor({ x: 16, y: 1000, width: 358, height: 200 }, CARD, PHONE), 964);
  assert.equal(scrollFor({ x: 1384, y: 61, width: 56, height: 2344 }, CARD, DESKTOP), 0);
  assert.equal(scrollFor({ x: 32, y: -300, width: 760, height: 142 }, CARD, DESKTOP), -336);
});

test("the text about the search area follows the profile", () => {
  const where = (hasProvince) => homeSteps(hasProvince).find((s) => s.id === "where").text;
  assert.match(where(true), /your province/);
  assert.match(where(false), /all of Canada/);
});

test("each part starts by itself once per user, until it is asked for again", () => {
  const kept = new Map();
  globalThis.localStorage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v), removeItem: (k) => kept.delete(k) };
  assert.equal(firstTime("a", "home"), true);
  assert.equal(firstTime("a", "home"), false);
  assert.equal(firstTime("a", "result"), true);
  assert.equal(firstTime("b", "home"), true);
  showAgain("a", "result");
  assert.equal(firstTime("a", "result"), true);
  delete globalThis.localStorage;
});
