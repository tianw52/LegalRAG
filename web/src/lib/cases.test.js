// Unit tests for lib/cases.js (node --test; no browser, no React).
import assert from "node:assert/strict";
import test from "node:test";
import {
  bandOf, caseColor, colorLegend, facetCounts, facetLabel, filterCases, courtOrPlace, hasOutcomes, outcomeLabel, runCases,
} from "./cases.js";

const doc = (id, extra = {}) => ({ doc_id: id, evidence_ids: ["e1"], jurisdiction: "BC", doc_type: "case", ...extra });
const run = (documents) => ({ views: { case_landscape: { spec: { documents } } } });
const card = (court_level, group, succeeded = "answered", ruling = "Appeal dismissed") =>
  ({ court_level, outcome: { group, succeeded, ruling } });

const CASES = runCases(run([
  doc("a", { jurisdiction: "BC", card: card("appeal", "earlier_decision_reviewed"), band: "strong", used_in_views: true }),
  doc("b", { jurisdiction: "federal", card: card("tribunal", "sent_back", "brought", "Remitted") }),
  doc("c", { jurisdiction: "BC", card: card("superior", "unknown", "unclear", null), band: "weak" }),
  doc("s", { jurisdiction: "federal", doc_type: "statute", card: { court_level: "n/a" } }),
]));

test("runCases fills defaults for old demos and statutes", () => {
  const [old] = runCases(run([doc("x")]));
  assert.equal(old.card, null);
  assert.equal(old.court_level, "unknown");
  assert.equal(old.outcome, null);
  assert.equal(old.used_in_views, false);
  const statute = CASES.find((c) => c.doc_id === "s");
  assert.equal(statute.court_level, null);
  assert.equal(statute.outcome, null);
  assert.deepEqual(runCases({}), []);
});

test("filterCases applies every facet; skip leaves one out", () => {
  assert.deepEqual(filterCases(CASES, { jurisdiction: "local" }, { province: "BC" }).map((c) => c.doc_id), ["a", "c"]);
  assert.deepEqual(filterCases(CASES, { jurisdiction: "local", outcome: "sent_back" }, { province: "BC" }), []);
  assert.equal(filterCases(CASES, { jurisdiction: "local", outcome: "sent_back" }, { province: "BC", skip: "outcome" }).length, 2);
  assert.equal(filterCases(CASES, { court_level: null }).length, 4); // null = no filter
});

test("facetCounts counts under the other filters, in display order, skipping n/a; a value without cases stays, with 0", () => {
  const levels = facetCounts(CASES, "court_level", {});
  assert.deepEqual(levels.map((x) => [x.value, x.count]), [["appeal", 1], ["superior", 1], ["tribunal", 1]]);
  const outcomes = facetCounts(CASES, "outcome", { jurisdiction: "local" }, { province: "BC" });
  assert.deepEqual(outcomes.filter((x) => x.count).map((x) => x.value), ["earlier_decision_reviewed", "unknown"]);
  const juris = facetCounts(CASES, "jurisdiction", { outcome: "sent_back" }, { province: "BC", provinceLabel: "British Columbia" });
  assert.deepEqual(juris.filter((x) => x.count).map((x) => [x.label, x.count]), [["Federal", 1]]);
  assert.deepEqual(juris.map((x) => x.value), facetCounts(CASES, "jurisdiction", {}, { province: "BC" }).map((x) => x.value));
  assert.ok(juris[0].color.startsWith("var("));
});

test("labels, colours and outcome text", () => {
  assert.equal(facetLabel("jurisdiction", "local", "Saskatchewan"), "Your province (SK)");
  assert.equal(facetLabel("jurisdiction", "local"), "Your province");
  assert.equal(facetLabel("jurisdiction", "unknown", "Saskatchewan"), "Court not identified");
  assert.equal(facetLabel("court_level", "apex"), "Supreme Court");
  assert.equal(caseColor(CASES[1], "outcome"), "var(--won-brought)");
  assert.equal(caseColor(CASES[3], "outcome"), "var(--won-unclear)");
  assert.equal(caseColor(CASES[0], "jurisdiction", "BC"), "var(--local)");
  assert.equal(outcomeLabel(CASES[0].outcome), "Appeal dismissed");
  assert.equal(outcomeLabel(CASES[2].outcome), "Outcome unknown");
  assert.equal(outcomeLabel(null), null);
  assert.equal(hasOutcomes(CASES), true);
  assert.equal(hasOutcomes(runCases(run([doc("x")]))), false);
});

test("bandOf mirrors the server rule", () => {
  const bands = { strong: 0.7, related: 0.3 };
  assert.equal(bandOf(0.7, bands), "strong");
  assert.equal(bandOf(0.3, bands), "related");
  assert.equal(bandOf(0.29, bands), "weak");
  assert.equal(bandOf(null, bands), "weak");
  assert.equal(bandOf(0.9, null), null);
});

test("statute filter and its chip label", () => {
  const cs = runCases(run([
    doc("a", { year: 1995, card: { statutes: [{ key: "Human Rights Code|ON", label: "Human Rights Code (ON)" }] } }),
    doc("b", { year: 2010, card: { statutes: ["Criminal Code"] } }), // pre-v3 card: plain names
    doc("c", { year: 2003 }),
  ]));
  const ids = (f) => filterCases(cs, f).map((c) => c.doc_id);
  assert.deepEqual(ids({ statute: "Human Rights Code|ON" }), ["a"]);
  assert.deepEqual(ids({ statute: "Criminal Code" }), ["b"]);
  assert.equal(facetLabel("statute", "Human Rights Code|ON"), "Human Rights Code (ON)");
  assert.equal(facetLabel("statute", "Criminal Code|federal"), "Criminal Code");
});

test("colorLegend lists only the colours present", () => {
  const legend = colorLegend(CASES, "jurisdiction", { province: "BC", provinceLabel: "British Columbia" });
  assert.deepEqual(legend.map((x) => x.label), ["Your province (BC)", "Federal"]);
  assert.deepEqual(colorLegend(CASES, "outcome").map((x) => x.key), ["brought", "answered", "unclear"]);
});

test("courtOrPlace names the court, else the province", () => {
  assert.equal(courtOrPlace({ court: "Supreme Court of Canada", jurisdiction: "federal" }), "Supreme Court of Canada");
  assert.equal(courtOrPlace({ court: null, jurisdiction: "ON" }), "Ontario");
  assert.equal(courtOrPlace({ court: null, jurisdiction: "unknown" }), null);
});

test("weight and no-lawyer facets follow the province and the cards", () => {
  const cases = runCases(run([
    doc("a", { card: { ...card("appeal", "sent_back"), self_represented: true } }),
    doc("b", { jurisdiction: "ON", card: card("appeal", "sent_back") }),
    doc("s", { jurisdiction: "federal", doc_type: "statute", card: { court_level: "n/a" } }),
  ]));
  assert.deepEqual(facetCounts(cases, "weight", {}, { province: "BC" }).map((x) => [x.label, x.count]),
    [["Written law", 1], ["Must be followed", 1], ["Can help", 1]]);
  assert.deepEqual(filterCases(cases, { weight: "must" }, { province: "ON" }).map((c) => c.doc_id), ["b"]);
  assert.deepEqual(facetCounts(cases, "self_rep").map((x) => [x.label, x.count]), [["Someone had no lawyer", 1]]);
  assert.equal(facetLabel("weight", "usual"), "Usually followed");
});
