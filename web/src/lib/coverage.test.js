import assert from "node:assert/strict";
import test from "node:test";
import { coverageNote } from "./coverage.js";

const documents = { federal: 442, ON: 198, MB: 2, QC: 19, PE: 1 };

test("a province with little law gets a note with its count", () => {
  assert.match(coverageNote("MB", documents), /only 2 documents from Manitoba/);
  assert.match(coverageNote("PE", documents), /only 1 document from Prince Edward Island/);
  assert.match(coverageNote("NT", documents), /from the Northwest Territories/);
  assert.match(coverageNote("NU", documents), /no documents from Nunavut/);
  assert.match(coverageNote("QC", documents), /19 documents.*Civil Code/);
});

test("no note for a well covered province, no province, or an old server", () => {
  assert.equal(coverageNote("ON", documents), null);
  assert.equal(coverageNote("all", documents), null);
  assert.equal(coverageNote("", documents), null);
  assert.equal(coverageNote("MB", undefined), null);
});
