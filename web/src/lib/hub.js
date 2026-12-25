// The Case Hub's charts: each compares the sources by one thing, and a click filters them all.
import { facetCounts, facetLabel, FACET_TITLE, filterCases, statutesOf, yearsOf } from "./cases.js";
import { statutesInCommon } from "./profile.js";

export const CHARTS = {
  year: { title: "Year", facet: "years" },
  jurisdiction: { title: "Jurisdiction", facet: "place" },
  court: { title: "Court", facet: "court" },
  outcome: { title: "Outcome", facet: "succeeded" },
  length: { title: "Length", facet: "length" },
  laws: { title: "Laws in common", facet: "statute" },
};

const STEPS = [1, 2, 5, 10, 20, 50];
const TEXT_COLUMNS = 10;

// The year axis: the finest step that covers the sources' years in at most `max` columns.
// {step, from, to, columns: [{value: "2000|2004", from, to}]}; null without a year.
export function yearColumns(cases, max) {
  const years = cases.map((c) => c.year).filter(Boolean);
  if (!years.length) return null;
  const [first, last] = [Math.min(...years), Math.max(...years)];
  const fit = (step) => {
    const from = Math.floor(first / step) * step;
    return { step, from, n: Math.floor((last - from) / step) + 1 };
  };
  const { step, from, n } = STEPS.map(fit).find((a) => a.n <= max) || fit(STEPS[STEPS.length - 1]);
  const columns = Array.from({ length: n }, (_, i) => {
    const [a, b] = [from + i * step, from + (i + 1) * step - 1];
    return { value: `${a}|${b}`, from: a, to: b };
  });
  return { step, from, to: from + n * step - 1, columns };
}

// Is a column inside the chosen span?  The chosen one can come from a chart with other steps.
export function inSpan({ from, to }, value) {
  if (!value) return false;
  const [a, b] = yearsOf(value);
  return from <= b && to >= a;
}

// Rows of one bar chart: [{value, label, count}].  Counts follow the other filters.
export function chartRows(chart, cases, filter, { province, provinceLabel, facet = CHARTS[chart].facet } = {}) {
  const opts = { province, provinceLabel };
  if (chart === "laws") {
    const others = filterCases(cases, filter, { province, skip: "statute" });
    return statutesInCommon(cases).map((s) => ({
      value: s.key, label: s.label, count: others.filter((c) => statutesOf(c).some((x) => x.key === s.key)).length,
    })).sort((a, b) => b.count - a.count);
  }
  if (chart === "year") {
    const others = filterCases(cases, filter, { province, skip: "years" });
    return (yearColumns(cases, TEXT_COLUMNS)?.columns || []).map((c) => ({
      value: c.value, label: facetLabel("years", c.value), count: others.filter((x) => inSpan({ from: x.year, to: x.year }, c.value)).length,
    }));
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
