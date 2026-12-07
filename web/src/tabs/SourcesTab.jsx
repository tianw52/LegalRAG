// Sources: every retrieved case and statute (design: "Cases hub" canvas,
// docs/case_views_implementation.md step 4).
//
//   left    facets (jurisdiction, court level, outcome, type); counts follow the other filters
//   centre  relevance strip + case list (pipeline order, relevance or year), weak cases faded
//   right   CaseReader: the focused case's card, outcome and full text
//
// Filters live on the run (run.filter, run.colorBy) so the Outcomes and Timeline
// tabs share them.  Relevance = best passage score; bands are the question's own
// (lib/cases.js).  Old demos without cards or bands still render.
import { useState } from "react";
import CaseReader from "../components/CaseReader.jsx";
import FacetList from "../components/FacetList.jsx";
import FilterBar from "../components/FilterBar.jsx";
import Meta from "../components/Meta.jsx";
import OutcomeChip from "../components/OutcomeChip.jsx";
import RelevanceStrip from "../components/charts/RelevanceStrip.jsx";
import { Pending, Segmented, TabHead } from "../components/primitives.jsx";
import {
  COURT_LEVELS, FACET_TITLE, caseColor, facetCounts, filterCases, hasOutcomes, runBands, runCases,
} from "../lib/cases.js";
import { runPassages } from "../lib/stats.js";

const FACETS = ["jurisdiction", "court_level", "outcome", "doc_type"];
const LEVEL = Object.fromEntries(COURT_LEVELS.map((l) => [l.key, l.label]));
const ORDERS = [
  { value: "pipeline", label: "Most useful" },
  { value: "relevance", label: "Relevance" },
  { value: "year", label: "Newest" },
];
const SORT = {
  pipeline: () => 0, // server order: cases used in the views first, then by rank
  relevance: (a, b) => (b.relevance ?? -1) - (a.relevance ?? -1),
  year: (a, b) => (b.year ?? 0) - (a.year ?? 0),
};

export default function SourcesTab({
  run, province, provinceLabel, focusId, setFocusId, filter, setFilter, colorBy, setColorBy,
}) {
  const [order, setOrder] = useState("pipeline");
  const cases = runCases(run);
  const passages = runPassages(run);
  const bands = runBands(run);
  const topic = run.plan?.topic || "Sources";

  if (!passages.length) {
    return <><TabHead title={topic} /><section className="band"><Pending label="Retrieving sources…" /></section></>;
  }

  const outcomes = hasOutcomes(cases);
  const facets = FACETS.filter((k) => k !== "outcome" || outcomes);
  const opts = { province, provinceLabel };
  const shown = filterCases(cases, filter, opts).slice().sort(SORT[order]);
  const focus = passages.find((p) => p.evidence_id === focusId) || passages.find((p) => p.doc_id === shown[0]?.doc_id) || passages[0];
  const focusCase = cases.find((c) => c.doc_id === focus?.doc_id);
  const strong = cases.filter((c) => c.band === "strong").length;
  const colorFor = (c) => caseColor(c, colorBy, province);
  const judged = Boolean(run.views.case_landscape?.spec?.judged);

  return (
    <>
      <TabHead title={topic}>
        <Meta className="lbl" items={[
          `Shown ${shown.length} of ${cases.length}`,
          bands && `${strong} strong ${strong === 1 ? "match" : "matches"}`,
          `${passages.length} passages`,
        ]} />
      </TabHead>
      <FilterBar filter={filter} onFilter={setFilter} provinceLabel={provinceLabel}
        colorBy={colorBy} onColorBy={outcomes ? setColorBy : null} />
      <div className="sources">
        <aside className="src-filters" aria-label="Filters">
          {facets.map((k) => (
            <FacetList key={k} title={FACET_TITLE[k]} items={facetCounts(cases, k, filter, opts)}
              selected={filter[k] ?? null} onSelect={(v) => setFilter({ ...filter, [k]: v })} />
          ))}
          <p className="small muted">Counts update with the other filters.</p>
        </aside>

        <section className="src-docs">
          <div className="src-docs-head">
            <div className="row baseline">
              <h2 className="lbl grow">Relevance (best passage score)</h2>
              {bands && (
                <span className="small muted">
                  Dashed lines: strong from {bands.strong.toFixed(2)}, related from {bands.related.toFixed(2)} for this question
                </span>
              )}
            </div>
            <RelevanceStrip cases={shown} bands={bands} selectedId={focus?.doc_id} colorFor={colorFor}
              onSelect={(c) => setFocusId(c.evidence_ids[0])} />
            <div className="row baseline src-order">
              <span className="lbl grow">Order</span>
              <Segmented label="Order cases by" options={ORDERS} value={order} onChange={setOrder} />
            </div>
          </div>
          {shown.length === 0 ? (
            <p className="src-empty muted">No case matches these filters. <button type="button" className="link" onClick={() => setFilter({})}>Clear filters</button></p>
          ) : (
            <ul className="rows doc-list">
              {shown.map((c) => (
                <CaseRow key={c.doc_id} c={c} on={focus?.doc_id === c.doc_id} focusId={focus?.evidence_id}
                  color={colorFor(c)} setFocusId={setFocusId} judged={judged} />
              ))}
            </ul>
          )}
        </section>

        <CaseReader focus={focus} caseInfo={focusCase} bands={bands} province={province}
          passages={passages.filter((p) => p.doc_id === focus?.doc_id)} />
      </div>
    </>
  );
}

function CaseRow({ c, on, focusId, color, setFocusId, judged }) {
  const level = c.doc_type === "case" && c.court_level && c.court_level !== "unknown" ? LEVEL[c.court_level] : null;
  return (
    <li className={`${on ? "open" : ""} ${c.band === "weak" ? "weak" : ""}`}>
      <button type="button" className="rowlink doc-row" aria-expanded={on} onClick={() => setFocusId(c.evidence_ids[0])}>
        <span className="doc-line">
          <i className="dot big" style={{ background: color }} />
          <span className="doc-name">{c.case_name || c.citation}</span>
          {judged && !c.used_in_views && (
            <span className="case-tag muted" title="Judged not relevant to the question, so the summary, Fact Breakdown and maps don't use it">
              Not in views
            </span>
          )}
        </span>
        <span className="doc-line sub">
          {c.relevance != null && (
            <span className="inline" title="Relevance: the score of this case's best passage (0 to 1)">
              <span className={`rel-bar band-${c.band || "none"}`}>
                <i style={{ width: `${Math.round(c.relevance * 100)}%` }} />
              </span>
              <span className="rel-score mono">{c.relevance.toFixed(2)}</span>
            </span>
          )}
          <Meta mono className="small muted" items={[
            c.doc_type === "statute" && "Statute", c.citation, c.court_abbrev || c.court, level, c.year,
            `${c.evidence_ids.length} ${c.evidence_ids.length === 1 ? "passage" : "passages"}`,
          ]} />
        </span>
        {c.outcome && <span className="doc-line sub"><OutcomeChip outcome={c.outcome} /></span>}
      </button>
      {on && c.evidence_ids.length > 1 && (
        <div className="ev-chips" role="group" aria-label="Passages in this document">
          {c.evidence_ids.map((id) => (
            <button key={id} type="button" className={`ev ${id === focusId ? "on" : ""}`} aria-pressed={id === focusId}
              onClick={() => setFocusId(id)}>
              {id}
            </button>
          ))}
        </div>
      )}
    </li>
  );
}
