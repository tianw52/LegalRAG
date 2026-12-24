import assert from "node:assert/strict";
import test from "node:test";
import { nextOption } from "./listKeys.js";

const list = [{ label: "All" }, { label: "Strong match" }, { label: "Related", disabled: true }, { label: "Weak match" }, { label: "Statutes" }];

test("arrow keys, Home and End skip choices without cases and stop at the ends", () => {
  assert.equal(nextOption(list, 1, "ArrowDown"), 3);
  assert.equal(nextOption(list, 3, "ArrowUp"), 1);
  assert.equal(nextOption(list, 4, "ArrowDown"), 4);
  assert.equal(nextOption(list, 0, "ArrowUp"), 0);
  assert.equal(nextOption(list, 3, "Home"), 0);
  assert.equal(nextOption(list, 0, "End"), 4);
  assert.equal(nextOption([{ label: "x", disabled: true }], 0, "ArrowDown"), -1);
});

test("a letter goes to the next choice that starts with it", () => {
  assert.equal(nextOption(list, 0, "s"), 1);
  assert.equal(nextOption(list, 1, "S"), 4);
  assert.equal(nextOption(list, 4, "s"), 1);
  assert.equal(nextOption(list, 0, "r"), 0);
  assert.equal(nextOption(list, 1, "z"), 1);
});
