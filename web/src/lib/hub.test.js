import assert from "node:assert/strict";
import { test } from "node:test";
import { filterCases } from "./cases.js";
import { chartRows, chartText, inSpan, yearColumns } from "./hub.js";

const act = { key: "Trespass Act|BC", label: "Trespass Act (BC)" };
const doc = (doc_id, jurisdiction, more = {}) => ({ doc_id, jurisdiction, doc_type: "case", court: "BC Supreme Court", year: 2011, card: { word_count: 4000, statutes: [act] }, ...more });
const cases = [
  doc("a", "BC"), doc("b", "BC", { year: 2003, card: { word_count: 30000, statutes: [act] } }),
  doc("c", "federal", { court: "Supreme Court of Canada", card: { word_count: 12000, origin: "ON" } }),
  doc("d", "federal", { doc_type: "statute", court: null, card: null }),
];
const opts = { province: "BC" };
const rows = (chart, filter = {}) => chartRows(chart, cases, filter, opts).map((r) => [r.label, r.count]);

test("each source is counted once in court and jurisdiction, and laws have their own row", () => {
  assert.deepEqual(rows("court"), [["BC Supreme Court", 2], ["Supreme Court of Canada", 1], ["No court (law)", 1]]);
  assert.deepEqual(Object.fromEntries(rows("jurisdiction")), { "British Columbia": 2, "Federal, from Ontario": 1, Federal: 1 });
});

test("lengths come in order and laws are ranked by the sources that name them", () => {
  assert.deepEqual(rows("length").map((r) => r[0]), ["Under 5,000 words", "10,000 to 25,000", "Over 25,000"]);
  assert.deepEqual(rows("laws"), [["Trespass Act (BC)", 2]]);
});

test("a filter narrows the other charts but not its own", () => {
  const filter = { years: "2000|2005" };
  assert.equal(filterCases(cases, filter, opts).length, 1);
  assert.deepEqual(rows("court", filter)[0], ["BC Supreme Court", 1]);
  assert.deepEqual(rows("year", filter).filter((r) => r[1]), [["2003", 1], ["2011", 3]]);
});

test("a chart as text names its filters", () => {
  assert.equal(chartText({ ref: "year", filter: { court: "BC Supreme Court" }, cases }, opts), "Year (Court: BC Supreme Court)\n- 2003: 1\n- 2011: 1");
});

test("the year axis takes the finest step that fits the sources", () => {
  const at = (...years) => years.map((year) => ({ year }));
  const steps = (max, ...years) => { const a = yearColumns(at(...years), max); return [a.step, a.from, a.to, a.columns.length]; };
  assert.deepEqual(steps(10, 2019, 2024), [1, 2019, 2024, 6]);
  assert.deepEqual(steps(10, 2008, 2024), [2, 2008, 2025, 9]);
  assert.deepEqual(steps(10, 1985, 2024), [5, 1985, 2024, 8]);
  assert.deepEqual(steps(20, 2008, 2024), [1, 2008, 2024, 17]);
  assert.deepEqual(steps(10, 1890, 2024), [20, 1880, 2039, 8]);
  assert.equal(yearColumns(at(null), 10), null);
});

test("a chosen span lights every column it touches, whatever their step", () => {
  assert.equal(inSpan({ from: 2002, to: 2002 }, "2000|2004"), true);
  assert.equal(inSpan({ from: 2000, to: 2009 }, "2005|2009"), true);
  assert.equal(inSpan({ from: 2010, to: 2014 }, "2005|2009"), false);
  assert.equal(inSpan({ from: 2010, to: 2014 }, undefined), false);
});
