import assert from "node:assert/strict";
import test from "node:test";
import { oldLawOf } from "./oldLaws.js";

const act = (key) => ({ key, label: key.split("|")[0] });
const c = (year, ...keys) => ({ year, card: { statutes: keys.map(act) } });

test("a case under a replaced Act names the new one", () => {
  assert.deepEqual(oldLawOf(c(1986, "Unemployment Insurance Act|federal")),
    { name: "Unemployment Insurance Act", now: "Employment Insurance Act", since: 1996 });
});

test("passing mentions, later cases and other provinces' Acts are not flagged", () => {
  assert.equal(oldLawOf(c(1986, "Criminal Code|federal", "Unemployment Insurance Act|federal")), null);
  assert.equal(oldLawOf(c(2010, "Unemployment Insurance Act|federal")), null);
  assert.equal(oldLawOf(c(2010, "Human Rights Act|NB")), null);
  assert.equal(oldLawOf({ year: 1990, card: null }), null);
});
