import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { WEIGHT_LABEL, authorityOf } from "./authority.js";

const cases = JSON.parse(fs.readFileSync(new URL("../../../tests/fixtures/authority_cases.json", import.meta.url), "utf8"));

for (const c of cases) {
  test(`weight: ${c.why}`, () => {
    const a = authorityOf(c.doc, c.province);
    assert.equal(a.key, c.weight);
    assert.equal(a.label, WEIGHT_LABEL[c.weight]);
    assert.ok(a.note.endsWith("."));
  });
}

test("the note names the places", () => {
  assert.match(authorityOf({ court_abbrev: "ONCA", court_level: "appeal", jurisdiction: "ON" }, "BC").note, /British Columbia do not have to follow a decision from Ontario/);
  assert.match(authorityOf({ court_abbrev: "ONCA", jurisdiction: "ON", card: { court_level: "appeal" } }, null).note, /in Ontario must follow/);
});
