import assert from "node:assert/strict";
import test from "node:test";
import { siteOf } from "./links.js";

test("a link is named after the site it opens", () => {
  assert.equal(siteOf("https://www.canlii.org/en/bc/bcsc/doc/2017/x.html"), "CanLII");
  assert.equal(siteOf("https://canlii.ca/t/hv5wb"), "CanLII");
  assert.equal(siteOf("https://www.bccourts.ca/jdb-txt/x.htm"), "bccourts.ca");
  assert.equal(siteOf("https://plus.lexis.com/x"), "Lexis (paid)");
  assert.equal(siteOf("https://notcanlii.org/x"), "notcanlii.org");
});

test("something that is not a web address gives no link", () => {
  assert.equal(siteOf("2011 BCSC 1"), null);
  assert.equal(siteOf("javascript:alert(1)"), null);
  assert.equal(siteOf(null), null);
});
