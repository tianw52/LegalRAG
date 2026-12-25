// The Case Hub's charts: each compares the sources by one thing, and a click filters them all.
import { facetCounts, facetLabel, FACET_TITLE, filterCases, statutesOf } from "./cases.js";
import { statutesInCommon } from "./profile.js";

export const CHARTS = {
  year: { title: "Year", facet: "decade" },
  jurisdiction: { title: "Jurisdiction", facet: "place" },
  court: { title: "Court", facet: "court" },
  outcome: { title: "Outcome", facet: "succeeded" },
  length: { title: "Length", facet: "length" },
  laws: { title: "Laws in common", facet: "statute" },
};

// Rows of one bar chart: [{value, label, count}].  Counts follow the other filters.
export function chartRows(chart, cases, filter, { province, provinceLabel, facet = CHARTS[chart].facet } = {}) {
  const opts = { province, provinceLabel };
  if (chart === "laws") {
    const others = filterCases(cases, filter, { province, skip: "statute" });
    return statutesInCommon(cases).map((s) => ({
      value: s.key, label: s.label, count: others.filter((c) => statutesOf(c).some((x) => x.key === s.key)).length,
    })).sort((a, b) => b.count - a.count);
  }
  const rows = facetCounts(cases, facet, filter, opts);
  return chart === "court" ? rows.sort((a, b) => (a.value === "law") - (b.value === "law") || b.count - a.count) : rows;
}

// A kept chart as text: its title, the filters it had, one line for each bar.
export function chartText({ ref, filter = {}, cases }, opts) {
  const on = Object.entries(filter).map(([k, v]) => `${FACET_TITLE[k]}: ${facetLabel(k, v, opts.provinceLabel)}`);
  const rows = chartRows(ref, cases, filter, opts).filter((r) => r.count);
  return [`${CHARTS[ref].title}${on.length ? ` (${on.join(", ")})` : ""}`, ...rows.map((r) => `- ${r.label}: ${r.count}`)].join("\n");
}
