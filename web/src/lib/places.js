import { jurisdictionGroup, placeName } from "./jurisdiction.js";

export const SCC = "scc";

export function placeOf(c) {
  if (c.court_abbrev === "SCC" || c.court_level === "apex") return SCC;
  return c.jurisdiction || "unknown";
}

export function placeCounts(docs) {
  const n = {};
  for (const d of docs) n[placeOf(d)] = (n[placeOf(d)] || 0) + 1;
  return n;
}

export function placeTitle(place) {
  if (place === SCC) return "Supreme Court of Canada";
  if (place === "federal") return "Federal courts and laws";
  return placeName(place) || "Court not identified";
}

export const placeGroup = (place, province) => jurisdictionGroup(place === SCC ? "federal" : place, province);

export function placeNote(place, province) {
  if (place === SCC) return "Its decisions must be followed by every other court in Canada.";
  if (place === "federal") return "These cover federal subjects, such as tax, immigration and employment insurance, in every province.";
  if (place === "unknown") return "The source does not say which court decided it.";
  if (place === province) return "Decisions of your province's court of appeal must be followed by its lower courts.";
  return province && province !== "all"
    ? "Courts in your province can find these decisions persuasive, but do not have to follow them. Laws from there do not apply in your province."
    : "Courts in other provinces can find these decisions persuasive, but do not have to follow them.";
}
