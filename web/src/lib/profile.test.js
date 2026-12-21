// Unit tests for lib/profile.js (node --test; no browser, no React).
import assert from "node:assert/strict";
import test from "node:test";
import { runCases } from "./cases.js";
import {
  citationLinks, courtLadder, lengthPos, lengths, mostCited, partyGrid, passagePositions, shortCount, statutesInCommon,
} from "./profile.js";

const doc = (id, card, extra = {}) => ({ doc_id: id, evidence_ids: [`e-${id}`], jurisdiction: "ON", doc_type: "case", card, ...extra });
const run = (documents) => ({ views: { case_landscape: { spec: { documents } } } });
const S = (key) => ({ key, label: key.split("|")[0] });
const party = (a, b) => ({ first: { type: a }, second: { type: b } });

const CASES = runCases(run([
  doc("a", { court_level: "appeal", word_count: 12000, statutes: [S("CJA|ON"), S("CC|federal")], cites: ["b", "c"], parties: party("individual", "government") }, { relevance: 0.9, year: 2015 }),
  doc("b", { court_level: "superior", word_count: 800, statutes: [S("CJA|ON")], cites: ["c"], parties: party("individual", "government") }, { relevance: 0.7, year: 2005 }),
  doc("c", { court_level: "superior", word_count: 3000, statutes: [S("CC|federal")], cites: ["zz"], parties: party("organization", "individual") }, { relevance: 0.8, year: 1999 }),
  doc("s", { word_count: 500, statutes: [S("CJA|ON")] }, { doc_type: "statute", relevance: 0.2 }),
  doc("old", null, { relevance: 0.1 }),
]));

test("lengths: known word counts, shortest first, median", () => {
  const { cases, median } = lengths(CASES);
  assert.deepEqual(cases.map((c) => c.doc_id), ["s", "b", "c", "a"]);
  assert.equal(median, 3000);
  assert.equal(lengths([]).median, null);
  assert.equal(shortCount(800), "800");
  assert.equal(shortCount(6810), "6.8k");
  assert.equal(shortCount(41000), "41k");
  assert.equal(lengthPos(300), 0);
  assert.equal(lengthPos(100000), 1);
  assert.equal(lengthPos(50), 0); // clamped
});

test("courtLadder: hierarchy order, decisions only, main levels kept when empty", () => {
  const rows = courtLadder(CASES);
  assert.deepEqual(rows.map((r) => [r.value, r.cases.length]),
    [["apex", 0], ["appeal", 1], ["superior", 2], ["tribunal", 0], ["unknown", 1]]);
  assert.deepEqual(rows[2].cases.map((c) => c.doc_id), ["c", "b"]); // by relevance
});

test("statutesInCommon: named by ≥ 2, most cases first", () => {
  assert.deepEqual(statutesInCommon(CASES).map((r) => [r.key, r.cases.length]), [["CJA|ON", 3], ["CC|federal", 2]]);
  assert.deepEqual(statutesInCommon(CASES, 3).map((r) => r.key), ["CJA|ON"]);
});

test("citations: links only within these cases, most cited first", () => {
  const links = citationLinks(CASES);
  assert.equal(links.count, 3); // a→b, a→c, b→c; c→zz is outside the question
  assert.deepEqual(links.cites("a").map((c) => c.doc_id), ["b", "c"]);
  assert.deepEqual(links.citedBy("c").map((c) => c.doc_id), ["a", "b"]); // newest first
  assert.deepEqual(links.citedBy("a"), []);
  assert.deepEqual(mostCited(CASES).map((r) => [r.case.doc_id, r.by.length]), [["c", 2], ["b", 1]]);
  // a filtered list drops links to cases filtered out
  assert.equal(citationLinks(CASES.filter((c) => c.doc_id !== "c")).count, 1);
});

test("partyGrid counts first v. second party types", () => {
  const g = partyGrid(CASES);
  assert.equal(g.known, 3);
  assert.equal(g.max, 2);
  assert.equal(g.cells["individual|government"].length, 2);
  assert.equal(g.types.length, 4);
});

test("passagePositions: share of the text before each passage", () => {
  const c = { doc_id: "a", card: { char_count: 1000 } };
  const ps = [{ doc_id: "a", evidence_id: "e1", char_start: 250, rerank_score: 0.9 }, { doc_id: "b", evidence_id: "e2", char_start: 1 }];
  assert.deepEqual(passagePositions(c, ps), [{ evidence_id: "e1", at: 0.25, score: 0.9 }]);
  assert.deepEqual(passagePositions({ doc_id: "a", card: {} }, ps), []);
});
