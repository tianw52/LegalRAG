import assert from "node:assert/strict";
import test from "node:test";
import { PROVINCE_PATHS } from "./canadaMap.js";
import { PROVINCE_TILES } from "./jurisdiction.js";
import { placeCounts, placeGroup, placeNote, placeOf, placeTitle } from "./places.js";

test("the Supreme Court is its own place, by code or by level", () => {
  assert.equal(placeOf({ court_abbrev: "SCC", jurisdiction: "federal" }), "scc");
  assert.equal(placeOf({ court_level: "apex", jurisdiction: "federal" }), "scc");
  assert.equal(placeOf({ court_abbrev: "TCC", jurisdiction: "federal" }), "federal");
  assert.equal(placeOf({ jurisdiction: null }), "unknown");
});

test("placeCounts adds up to all documents", () => {
  const n = placeCounts([{ jurisdiction: "BC" }, { jurisdiction: "BC" }, { jurisdiction: "federal", court_abbrev: "SCC" }, {}]);
  assert.deepEqual(n, { BC: 2, scc: 1, unknown: 1 });
});

test("titles, colour groups and notes", () => {
  assert.equal(placeTitle("ON"), "Ontario");
  assert.equal(placeGroup("scc", "BC"), "federal");
  assert.equal(placeGroup("ON", "BC"), "other");
  assert.match(placeNote("BC", "BC"), /your province's court of appeal/);
  assert.match(placeNote("ON", "BC"), /do not have to follow/);
  assert.match(placeNote("ON", ""), /other provinces/);
});

test("the map has an outline for every province and territory", () => {
  assert.deepEqual(Object.keys(PROVINCE_PATHS).sort(), PROVINCE_TILES.map((t) => t.code).sort());
  for (const d of Object.values(PROVINCE_PATHS)) assert.match(d, /^(M[\d. L]+Z)+$/);
});
