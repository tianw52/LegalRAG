import assert from "node:assert/strict";
import { test } from "node:test";
import { latestSearches, inWhere, whereFor, whereRequest, whereText } from "./where.js";

const law = { jurisdiction: "BC", doc_type: "statute" };
const tax = { jurisdiction: "federal", doc_type: "case" };

test("a search takes the chosen province and federal law", () => {
  const bc = whereFor("BC");
  assert.ok(inWhere(law, bc) && inWhere(tax, bc) && !inWhere({ ...law, jurisdiction: "ON" }, bc));
  assert.ok(!inWhere(tax, { ...bc, federal: false }) && !inWhere(law, { ...bc, laws: false }));
  assert.ok(inWhere({ ...law, jurisdiction: "ON" }, whereFor(null)));
  assert.ok(inWhere({ jurisdiction: "unknown", doc_type: "case" }, bc));
});

test("the request names document types only when one is left out", () => {
  assert.deepEqual(whereRequest(whereFor("BC")), { province: "BC", federal: true, doc_types: null });
  assert.deepEqual(whereRequest({ ...whereFor("BC"), cases: false }).doc_types, ["statute"]);
});

test("the search in words", () => {
  assert.equal(whereText(whereFor("BC")), "British Columbia and federal");
  assert.equal(whereText({ ...whereFor("all"), federal: false, laws: false }), "All provinces, no federal, cases only");
});

test("a repeated search is listed once, and the same question elsewhere says where", () => {
  const run = (id, question, province) => ({ id, question, where: whereFor(province) });
  const list = latestSearches([run("1", "a", "BC"), run("2", "b", "BC"), run("3", "a", "BC"), run("4", "a", "ON")]);
  assert.deepEqual(list.map((x) => [x.run.id, x.place]), [["4", "Ontario and federal"], ["3", "British Columbia and federal"], ["2", null]]);
});
