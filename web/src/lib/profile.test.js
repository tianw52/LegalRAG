// Unit tests for lib/profile.js (node --test; no browser, no React).
import assert from "node:assert/strict";
import test from "node:test";
import { runCases } from "./cases.js";
import { citationLinks, statutesInCommon } from "./profile.js";

const doc = (id, card, extra = {}) => ({ doc_id: id, evidence_ids: [`e-${id}`], jurisdiction: "ON", doc_type: "case", card, ...extra });
const run = (documents) => ({ views: { case_landscape: { spec: { documents } } } });
const S = (key) => ({ key, label: key.split("|")[0] });

const CASES = runCases(run([
  doc("a", { court_level: "appeal", word_count: 12000, statutes: [S("CJA|ON"), S("CC|federal")], cites: ["b", "c"] }, { relevance: 0.9, year: 2015 }),
  doc("b", { court_level: "superior", word_count: 800, statutes: [S("CJA|ON")], cites: ["c"] }, { relevance: 0.7, year: 2005 }),
  doc("c", { court_level: "superior", word_count: 3000, statutes: [S("CC|federal")], cites: ["zz"] }, { relevance: 0.8, year: 1999 }),
  doc("s", { word_count: 500, statutes: [S("CJA|ON")] }, { doc_type: "statute", relevance: 0.2 }),
  doc("old", null, { relevance: 0.1 }),
]));

test("statutesInCommon: named by ≥ 2, most cases first", () => {
  assert.deepEqual(statutesInCommon(CASES).map((r) => [r.key, r.cases.length]), [["CJA|ON", 3], ["CC|federal", 2]]);
  assert.deepEqual(statutesInCommon(CASES, 3).map((r) => r.key), ["CJA|ON"]);
});

test("citations: links only within these cases", () => {
  const links = citationLinks(CASES);
  assert.equal(links.count, 3); // a→b, a→c, b→c; c→zz is outside the question
  assert.deepEqual(links.cites("a").map((c) => c.doc_id), ["b", "c"]);
  assert.deepEqual(links.citedBy("c").map((c) => c.doc_id), ["a", "b"]); // newest first
  assert.deepEqual(links.citedBy("a"), []);
  // a filtered list drops links to cases filtered out
  assert.equal(citationLinks(CASES.filter((c) => c.doc_id !== "c")).count, 1);
});
