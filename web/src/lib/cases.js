// The cases of one run, their facets, filters and colours.  Pure functions,
// no React; shared by Overview, Similar cases, Sources, Case Hub and My board.
//
// Data: the server's case_landscape view (legalrag/explore/views.py).  Each
// document carries relevance (best passage score), band (strong / related /
// weak, from the question's own scores), card (case cards index, or null),
// used_in_views (kept by the case judge) and judge_rank.  Old demos lack these;
// runCases() fills safe defaults so every tab still renders.
//
// Filters are one value per facet: {jurisdiction: "local", court_level: "appeal", …}.
// The statute filter ("Human Rights Code|ON") comes from the Case Hub's "Laws in common".
// Design: docs/case_views_implementation.md §5–§7.
import { GROUP_COLOR, GROUP_LABEL, GROUP_ORDER, groupLabel, jurisdictionGroup, placeName } from "./jurisdiction.js";
import { WEIGHTS, WEIGHT_LABEL, authorityOf } from "./authority.js";
import { runDocuments } from "./stats.js";

export const BANDS = [
  { key: "strong", label: "Strong match" },
  { key: "related", label: "Related" },
  { key: "weak", label: "Weak match" },
];

// High-level outcome groups (§5); the court's own words are in outcome.ruling.
export const OUTCOME_GROUPS = [
  { key: "responsibility_decided", label: "Responsibility decided", chart: "#0072B2" },
  { key: "earlier_decision_reviewed", label: "Earlier decision reviewed", chart: "#E69F00" },
  { key: "sent_back", label: "Sent back", chart: "#009E73" },
  { key: "penalty_or_remedy_set", label: "Penalty or remedy set", chart: "#CC79A7" },
  { key: "procedural_ruling", label: "Procedural ruling", chart: "#56B4E9" },
  { key: "unknown", label: "Unknown", chart: "#CFCEC7" },
];

// Who the result favours, relative to the side that brought the case.  The only outcome colours
// (theme.css --won-*); fg = count text on the colour (ink ≥ 4.5:1 on teal and amber, white on purple).
export const SUCCEEDED = [
  { key: "brought", label: "Won by the side that brought it", color: "var(--won-brought)" },
  { key: "answered", label: "Won by the other side", color: "var(--won-answered)" },
  { key: "partly", label: "Partly won", color: "var(--won-partly)", fg: "var(--white)" },
  { key: "unclear", label: "Unclear", color: "var(--won-unclear)" },
];

export const COURT_LEVELS = [
  { key: "apex", label: "Supreme Court", chart: "#0072B2" },
  { key: "appeal", label: "Appeal courts", chart: "#56B4E9" },
  { key: "superior", label: "Superior courts", chart: "#009E73" },
  { key: "provincial", label: "Provincial courts", chart: "#E69F00" },
  { key: "tribunal", label: "Tribunals", chart: "#CC79A7" },
  { key: "other", label: "Other", chart: "#77766F" },
  { key: "unknown", label: "Unknown", chart: "#CFCEC7" },
];

export const DOC_TYPES = [
  { key: "case", label: "Cases" },
  { key: "statute", label: "Statutes" },
];

const labelOf = (list) => Object.fromEntries(list.map((x) => [x.key, x.label]));
const SUCCEEDED_COLOR = Object.fromEntries(SUCCEEDED.map((s) => [s.key, s.color]));

// Documents of a run with defaults for anything an old demo or a missing cards index lacks.
export function runCases(run) {
  return runDocuments(run).map((d) => {
    const isStatute = d.doc_type === "statute";
    return {
      ...d,
      doc_type: isStatute ? "statute" : "case",
      relevance: d.relevance ?? null,
      band: d.band ?? null,
      card: d.card ?? null,
      used_in_views: Boolean(d.used_in_views),
      court_level: isStatute ? null : d.court_level || d.card?.court_level || "unknown",
      outcome: isStatute ? null : d.card?.outcome || null,
    };
  });
}

// Facet value of one case; null = the facet doesn't apply (e.g. outcome of a statute).
const FACETS = {
  jurisdiction: (c, province) => jurisdictionGroup(c.jurisdiction, province),
  court_level: (c) => c.court_level,
  outcome: (c) => c.outcome?.group || null,
  succeeded: (c) => (c.doc_type === "statute" ? "none" : outcomeSegment(c)), // who succeeded, or "unknown" when the outcome wasn't extracted
  band: (c) => c.band,
  doc_type: (c) => c.doc_type,
  weight: (c, province) => authorityOf(c, province).key,
  self_rep: (c) => (c.card?.self_represented ? "yes" : null),
  court: (c) => (c.doc_type === "statute" ? LAW : c.court || c.court_abbrev || "Court not identified"),
  place: (c, province) => `${jurisdictionGroup(c.jurisdiction, province)}|${standsIn(c)}`,
  length: (c) => (c.card?.word_count ? LENGTHS.find((l) => c.card.word_count < l.below).key : null),
};

const LAW = "law";
export const LENGTHS = [
  { key: "short", label: "Under 5,000 words", below: 5000 },
  { key: "medium", label: "5,000 to 10,000", below: 10000 },
  { key: "long", label: "10,000 to 25,000", below: 25000 },
  { key: "longest", label: "Over 25,000", below: Infinity },
];

// Where a document stands on a map: a federal case in the province it came from, when known.
export function standsIn(c) {
  return (c.jurisdiction === "federal" && c.card?.origin) || c.jurisdiction || "unknown";
}

function placeLabel(value) {
  const [group, code] = value.split("|");
  if (group !== "federal") return placeName(code) || GROUP_LABEL.unknown;
  return code === "federal" ? GROUP_LABEL.federal : `${GROUP_LABEL.federal}, from ${placeName(code)}`;
}

// Filters that aren't "facet value equals": a case names many statutes, a span holds many years.
const MATCH = {
  statute: (c, v) => statutesOf(c).some((s) => s.key === v),
  years: (c, v) => { const [from, to] = yearsOf(v); return c.year >= from && c.year <= to; },
};

// A span of years as a filter value: "2000|2004".
export const yearsOf = (value) => String(value).split("|").map(Number);

export function facetValue(c, key, province) {
  return FACETS[key] ? FACETS[key](c, province) : null;
}

// Statutes a case names, most cited first, as [{key, label}].  Cards before v3 sent
// plain names (the top 5); they become their own key.
export function statutesOf(c) {
  return (c.card?.statutes || []).map((s) => (typeof s === "string" ? { key: s, label: s } : s));
}

// Display name of a statute key, same rule as case_cards.py statute_label().
export function statuteLabel(key) {
  const [name, j] = String(key).split("|");
  return j && j !== "federal" && j !== "?" ? `${name} (${j})` : name;
}

// Display label of a facet value ("Appeal courts", "Sent back", "Your province (SK)", …).
export function facetLabel(key, value, provinceLabel) {
  const labels = {
    jurisdiction: (v) => groupLabel(v, provinceLabel) || GROUP_LABEL[v],
    court_level: (v) => labelOf(COURT_LEVELS)[v],
    outcome: (v) => labelOf(OUTCOME_GROUPS)[v],
    succeeded: (v) => (v === "none" ? "No outcome (law)" : labelOf(OUTCOME_SEGMENTS)[v]),
    court: (v) => (v === LAW ? "No court (law)" : v),
    place: placeLabel,
    length: (v) => labelOf(LENGTHS)[v],
    band: (v) => labelOf(BANDS)[v],
    doc_type: (v) => labelOf(DOC_TYPES)[v],
    weight: (v) => WEIGHT_LABEL[v],
    self_rep: () => "Someone had no lawyer",
    years: (v) => [...new Set(yearsOf(v))].join(" to "),
    statute: statuteLabel,
  };
  return labels[key]?.(value) ?? String(value);
}

export const FACET_TITLE = {
  jurisdiction: "Jurisdiction",
  court_level: "Court level",
  outcome: "Outcome",
  succeeded: "Outcome",
  band: "Relevance",
  doc_type: "Type",
  weight: "Weight in court",
  self_rep: "Without a lawyer",
  years: "Year",
  statute: "Statute",
  court: "Court",
  place: "Jurisdiction",
  length: "Length",
};

// Cases matching every active filter; `skip` ignores one facet (so its own counts stay visible).
export function filterCases(cases, filter = {}, { province, skip } = {}) {
  const active = Object.entries(filter).filter(([k, v]) => k !== skip && v != null);
  return cases.filter((c) => active.every(([k, v]) => (MATCH[k] ? MATCH[k](c, v) : facetValue(c, k, province) === v)));
}

// [{value, label, count, color?}] for one facet, counted under the other filters, in display order.
export function facetCounts(cases, key, filter = {}, { province, provinceLabel } = {}) {
  const counts = new Map(cases.map((c) => facetValue(c, key, province)).filter((v) => v != null).map((v) => [v, 0]));
  for (const c of filterCases(cases, filter, { province, skip: key })) {
    const v = facetValue(c, key, province);
    if (v != null) counts.set(v, (counts.get(v) || 0) + 1);
  }
  const order = {
    jurisdiction: GROUP_ORDER,
    court_level: COURT_LEVELS.map((x) => x.key),
    outcome: OUTCOME_GROUPS.map((x) => x.key),
    succeeded: [...OUTCOME_SEGMENTS.map((x) => x.key), "none"],
    length: LENGTHS.map((x) => x.key),
    band: BANDS.map((x) => x.key),
    doc_type: DOC_TYPES.map((x) => x.key),
    weight: WEIGHTS.map((x) => x.key),
  }[key] || [...counts.keys()].sort((a, b) => (a > b ? 1 : -1));
  return order
    .filter((v) => counts.has(v))
    .map((v) => ({
      value: v,
      label: facetLabel(key, v, provinceLabel),
      count: counts.get(v),
      color: key === "jurisdiction" ? GROUP_COLOR[v] : key === "succeeded" ? SEGMENT_COLOR()[v] : undefined,
    }));
}

// Band of any score under the question's thresholds ({strong, related} from case_landscape);
// same rule as legalrag/explore/cases.py.  null when the run has no bands (old demo).
export function bandOf(score, bands) {
  if (!bands) return null;
  const s = score || 0;
  return s >= bands.strong ? "strong" : s >= bands.related ? "related" : "weak";
}

export function withReachableStrong(run) {
  const view = run.views?.case_landscape;
  const bands = view?.spec?.relevance_bands;
  const best = Math.max(0, ...runDocuments(run).map((d) => d.relevance || 0));
  if (!bands || !best || bands.strong <= best) return run;
  const fixed = { ...bands, strong: (bands.related + best) / 2 };
  const documents = view.spec.documents.map((d) => ({ ...d, band: bandOf(d.relevance, fixed) }));
  const spec = { ...view.spec, relevance_bands: fixed, documents };
  return { ...run, views: { ...run.views, case_landscape: { ...view, spec } } };
}

export function runBands(run) {
  return run?.views?.case_landscape?.spec?.relevance_bands || null;
}

export function hasOutcomes(cases) {
  return cases.some((c) => c.outcome);
}

// Dot / bar colour: jurisdiction group by default, or who succeeded when colouring by outcome.
export function caseColor(c, colorBy, province) {
  if (colorBy === "outcome") {
    return c.outcome ? SUCCEEDED_COLOR[c.outcome.succeeded] || SUCCEEDED_COLOR.unclear : "var(--won-unclear)";
  }
  return GROUP_COLOR[jurisdictionGroup(c.jurisdiction, province)];
}

export const courtOrPlace = (c) => c.court || placeName(c.jurisdiction);

// Legend of caseColor() for these cases: only the colours that appear, in display order.
export function colorLegend(cases, colorBy, { province, provinceLabel } = {}) {
  if (colorBy === "outcome") {
    const present = new Set(cases.map((c) => c.outcome?.succeeded || "unclear"));
    return SUCCEEDED.filter((s) => present.has(s.key)).map(({ key, label, color }) => ({ key, label, color }));
  }
  const present = new Set(cases.map((c) => jurisdictionGroup(c.jurisdiction, province)));
  return GROUP_ORDER.filter((g) => present.has(g))
    .map((g) => ({ key: g, label: groupLabel(g, provinceLabel) || GROUP_LABEL[g], color: GROUP_COLOR[g] }));
}

// Chip text: the court's own words, else the group; null when there is no outcome data.
export function outcomeLabel(outcome) {
  if (!outcome) return null;
  if (outcome.group === "unknown") return "Outcome unknown";
  return outcome.ruling || labelOf(OUTCOME_GROUPS)[outcome.group] || "Outcome unknown";
}

// Who succeeded, plus cases whose outcome couldn't be extracted.
export const OUTCOME_SEGMENTS = [
  ...SUCCEEDED,
  { key: "unknown", label: "Outcome unknown", color: "var(--tile-empty)" },
];

// Segment of one case (null for statutes and cases without outcome data).
export function outcomeSegment(c) {
  if (!c.outcome) return null;
  return c.outcome.group === "unknown" ? "unknown" : c.outcome.succeeded || "unclear";
}

const SEGMENT_COLOR = () => Object.fromEntries(OUTCOME_SEGMENTS.map((s) => [s.key, s.color]));
