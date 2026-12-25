import assert from "node:assert/strict";
import { test } from "node:test";
import { beadPlace, countJurisdictions, layoutBeads } from "./beadMap.js";

const doc = (jurisdiction, more = {}) => ({ doc_id: Math.random().toString(36), jurisdiction, doc_type: "case", ...more });

test("a federal case stands in its province, or in the strip when it has none", () => {
  assert.equal(beadPlace(doc("BC")), "BC");
  assert.equal(beadPlace(doc("federal", { origin: "ON" })), "ON");
  assert.equal(beadPlace(doc("federal", { court: "Supreme Court of Canada" })), "scc");
  assert.equal(beadPlace(doc("federal", { court: "Social Security Tribunal of Canada" })), "trib");
  assert.equal(beadPlace(doc("federal", { court: "Tax Court of Canada" })), "courts");
  assert.equal(beadPlace(doc("federal", { doc_type: "statute" })), "laws");
  assert.equal(beadPlace(doc("unknown")), null);
});

test("every document gets its own place, also in a small province", () => {
  const { beads, strip } = layoutBeads([
    ...Array.from({ length: 300 }, () => doc("PE")), ...Array.from({ length: 30 }, () => doc("QC")),
    ...Array.from({ length: 20 }, () => doc("federal"))]);
  assert.equal(beads.length, 330);
  assert.equal(new Set(beads.map((b) => `${b.x},${b.y}`)).size, 330);
  assert.ok(beads.find((b) => b.place === "PE").r < beads.find((b) => b.place === "QC").r);
  assert.equal(strip.beads.length, 20);
  assert.deepEqual(strip.parts.map((p) => p.key), ["courts"]);
});

test("the province's own documents come before the federal ones", () => {
  const { beads } = layoutBeads([doc("federal", { origin: "BC" }), doc("BC"), doc("BC", { doc_type: "statute" })]);
  assert.deepEqual(beads.map((b) => [b.jurisdiction, b.doc_type]), [["BC", "statute"], ["BC", "case"], ["federal", "case"]]);
});

test("documents are counted by jurisdiction, not by where they stand", () => {
  assert.deepEqual(countJurisdictions([doc("BC"), doc("federal", { origin: "BC" })]), { BC: 1, federal: 1 });
});
