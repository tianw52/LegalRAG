// Timeline: relevance over time (P7, docs/proposals/metadata_charts.src.html).
//
//   head   oldest, newest, how many since the recent cut-off
//   main   year × relevance scatter, one dot per case, the question's band lines;
//          drag across years to filter all views (filter "years"), click a dot to select it
//   below  the selected case (open its passages in Sources)
//
// Follows the shared filters and "Colour by" (run.filter, run.colorBy), like Sources and
// Outcomes.  Uses the year, not decision_date: exact dates are known for at most 9 cases
// per question.
import { useState } from "react";
import ColorLegend from "../components/ColorLegend.jsx";
import FilterBar from "../components/FilterBar.jsx";
import Meta from "../components/Meta.jsx";
import YearRelevance from "../components/charts/YearRelevance.jsx";
import { SourceLinks, TabHead } from "../components/primitives.jsx";
import { caseColor, colorLegend, filterCases, hasOutcomes, runBands, runCases } from "../lib/cases.js";
import { yearSpan } from "../lib/stats.js";

export default function TimelineTab({
  run, province, provinceLabel, openEvidence, onLook, filter, setFilter, colorBy, setColorBy,
}) {
  const [sel, setSel] = useState(null);
  const all = runCases(run);
  const opts = { province, provinceLabel };
  const shown = filterCases(all, filter, opts);
  const dated = shown.filter((c) => c.year);
  const span = yearSpan(dated);
  const bands = runBands(run);
  const topic = run.plan?.topic || "Timeline";
  const outcomes = hasOutcomes(all);
  const colorFor = (c) => caseColor(c, outcomes ? colorBy : "jurisdiction", province);
  const head = (
    <FilterBar filter={filter} onFilter={setFilter} provinceLabel={provinceLabel}
      colorBy={colorBy} onColorBy={outcomes ? setColorBy : null} />
  );

  if (!span) {
    return (
      <>
        <TabHead title={topic} />
        {head}
        <section className="band"><p className="muted">{all.length ? "No dated sources match these filters." : "No dated sources yet."}</p></section>
      </>
    );
  }

  const selDoc = dated.find((c) => c.doc_id === sel);
  const undated = shown.length - dated.length;
  function select(c) {
    setSel(c?.doc_id ?? null);
    if (c) onLook(c.case_name || c.citation, c.year);
  }

  return (
    <>
      <TabHead title={topic}>
        <dl className="head-stats">
          <div><dt className="lbl">Oldest</dt><dd className="disp h-m">{span.min}</dd></div>
          <div><dt className="lbl">Newest</dt><dd className="disp h-m">{span.max}</dd></div>
          <div><dt className="lbl">Since {span.recentFrom}</dt><dd className="disp h-m">{span.recent}/{span.total}</dd></div>
        </dl>
      </TabHead>
      {head}
      <section className="timeline">
        <div className="row baseline">
          <h2 className="lbl grow">Relevance over time</h2>
          <span className="small muted">Drag across years to filter all views</span>
        </div>
        <YearRelevance cases={dated} bands={bands} selectedId={sel} colorFor={colorFor}
          onSelect={select} onYears={(v) => setFilter({ ...filter, years: v })} />
        <ColorLegend items={colorLegend(dated, outcomes ? colorBy : "jurisdiction", opts)}
          note={[
            "Relevance = best passage score (0 to 1)",
            bands && "dashed lines: this question's strong and related thresholds",
            undated > 0 && `${undated} without a year not shown`,
          ].filter(Boolean).join("; ")} />
      </section>
      {selDoc && (
        <section className="selected-doc" aria-live="polite">
          <span className="disp h-xl" style={{ color: colorFor(selDoc) }}>{selDoc.year}</span>
          <div className="grow">
            <div className="h-doc">{selDoc.case_name || selDoc.citation}</div>
            <Meta mono className="small muted" items={[
              selDoc.citation, selDoc.court, selDoc.relevance != null && `relevance ${selDoc.relevance.toFixed(2)}`,
            ]} />
          </div>
          <SourceLinks ids={selDoc.evidence_ids} onOpen={openEvidence} />
          <button type="button" className="btn primary small" onClick={() => openEvidence(selDoc.evidence_ids[0])}>Read passages</button>
        </section>
      )}
    </>
  );
}
