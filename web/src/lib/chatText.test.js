import assert from "node:assert/strict";
import test from "node:test";
import { chatBlocks, copyText, sourceName } from "./chatText.js";

test("paragraphs and lists", () => {
  assert.deepEqual(chatBlocks("One\ntwo\n\nThree\n* a\n- b\n1. c"), [
    { type: "p", lines: ["One", "two"] }, { type: "p", lines: ["Three"] },
    { type: "list", ordered: false, start: 1, items: ["a", "b"] }, { type: "list", ordered: true, start: 1, items: ["c"] },
  ]);
  assert.deepEqual(chatBlocks(""), []);
});

test("a table and a heading are not shown as raw signs", () => {
  assert.deepEqual(chatBlocks("## The cases\n| Case | Outcome |\n|------|:---:|\n| **Graha** | Lost [e7] |\nAfter."), [
    { type: "h", text: "The cases" },
    { type: "table", head: ["Case", "Outcome"], rows: [["**Graha**", "Lost [e7]"]] },
    { type: "p", lines: ["After."] },
  ]);
});

test("numbered steps keep their numbers across blank lines and sub-items", () => {
  assert.deepEqual(chatBlocks("1. Write\n\n2. File\n- at the registry\n\n3. Attend"), [
    { type: "list", ordered: true, start: 1, items: ["Write", "File"] },
    { type: "list", ordered: false, start: 1, items: ["at the registry"] },
    { type: "list", ordered: true, start: 3, items: ["Attend"] },
  ]);
});

test("a table that is still being written", () => {
  assert.deepEqual(chatBlocks("| Case | Outcome |\n| Gra"), [
    { type: "table", head: ["Case", "Outcome"], rows: [] }, { type: "p", lines: ["| Gra"] },
  ]);
});

test("a source is named once, on one line", () => {
  assert.equal(sourceName({ case_name: "Muscaj v. Urszula", citation: "2018 ONSC 5427" }), "Muscaj v. Urszula, 2018 ONSC 5427");
  assert.equal(sourceName({ case_name: "RSC 1985, c C-46", citation: "RSC 1985, c C-46" }), "RSC 1985, c C-46");
  assert.equal(sourceName({ case_name: "A\n v. B", citation: null }), "A v. B");
  assert.ok(sourceName({ case_name: "Long ".repeat(60), citation: "2013 CHRT 3" }).endsWith("…, 2013 CHRT 3"));
  assert.equal(sourceName(undefined), "");
});

test("a copied answer has no markup and lists its sources", () => {
  const byId = { e1: { case_name: "Graha", citation: "2020 BCCA 1", url: "https://canlii.ca/x" }, e2: { citation: "2001 SCC 59" } };
  assert.equal(copyText("## Result\n**Graha** lost [e2, e1].\n* It was *late* [e1]. [e9]", byId),
    "Result\nGraha lost [e2, e1].\n* It was late [e1]. [e9]\n\nSources\ne2: 2001 SCC 59\ne1: Graha, 2020 BCCA 1 https://canlii.ca/x");
  assert.equal(copyText("No sources here."), "No sources here.");
});
