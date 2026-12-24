import { execSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const [provinces, lakes] = process.argv.slice(2);
if (!lakes) throw new Error("usage: node scripts/canada_map.mjs <provinces.geojson> <lakes.geojson>");

const WIDTH = 560;
const PAD = { left: 2, top: 2, right: 40, bottom: 2 };
const MIN_AREA = 2.5;
const LAKES = ["Great Bear Lake", "Great Slave Lake", "Lake Athabasca", "Lake Winnipeg", "Lake Manitoba", "Lake Winnipegosis", "Reindeer Lake"];
const PROJECTION = "+proj=lcc +lat_1=49 +lat_2=77 +lat_0=63.390675 +lon_0=-91.866667";

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "canada-map-"));
function shapes(input, filter, field, keep) {
  const out = path.join(tmp, "out.geojson");
  execSync(`npx --yes mapshaper@0.6.102 "${input}" -filter "${filter}" -filter-fields ${field} -proj "${PROJECTION}" -simplify weighted ${keep}% keep-shapes -clean -o force "${out}"`, { stdio: ["ignore", "ignore", "inherit"] });
  return JSON.parse(fs.readFileSync(out, "utf8")).features.map((f) => ({
    name: f.properties[field],
    polygons: f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates,
  }));
}

const land = shapes(provinces, "adm0_a3=='CAN'", "postal", 8);
const water = shapes(lakes, `${JSON.stringify(LAKES).replaceAll('"', "'")}.includes(name)`, "name", 12);
fs.rmSync(tmp, { recursive: true });

const points = land.flatMap((f) => f.polygons.flat(2));
const range = (i) => points.reduce(([lo, hi], p) => [Math.min(lo, p[i]), Math.max(hi, p[i])], [Infinity, -Infinity]);
const [west, east] = range(0);
const [south, north] = range(1);
const scale = WIDTH / (east - west);
const toMap = ([x, y]) => [(x - west) * scale + PAD.left, (north - y) * scale + PAD.top];
const area = (ring) => Math.abs(ring.reduce((sum, [x, y], i) => {
  const [nx, ny] = ring[(i + 1) % ring.length];
  return sum + x * ny - nx * y;
}, 0) / 2);
const pathOf = ({ polygons }) => polygons
  .map((rings) => rings.map((ring) => ring.slice(0, -1).map(toMap)))
  .filter(([outer]) => area(outer) > MIN_AREA)
  .flatMap((rings) => rings.filter((ring) => area(ring) > MIN_AREA))
  .map((ring) => `M${ring.map(([x, y]) => `${+x.toFixed(1)} ${+y.toFixed(1)}`).join("L")}Z`)
  .join("");

const height = Math.ceil((north - south) * scale + PAD.top + PAD.bottom);
fs.writeFileSync(new URL("../src/lib/canadaMap.js", import.meta.url), `export const MAP_WIDTH = ${WIDTH + PAD.left + PAD.right};
export const MAP_HEIGHT = ${height};
export const PROVINCE_PATHS = {
${land.sort((a, b) => a.name.localeCompare(b.name)).map((f) => `  ${f.name}: "${pathOf(f)}",`).join("\n")}
};
export const LAKE_PATH = "${water.map(pathOf).join("")}";
`);
