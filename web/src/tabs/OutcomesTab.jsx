// Outcomes: how the courts decided the retrieved cases (design: "Outcome breakdown"
// canvas, docs/case_views_implementation.md step 5).
//
//   title band  totals per outcome group
//   main        "Outcome by" (outcome group, court level, jurisdiction, decade): one bar
//               per row, bar length = number of cases, segments = who succeeded
//               (plus "Outcome unknown")
//   side        the clicked segment's cases, "Show these in Sources", "Ask about them"
//
// Follows the shared filter (run.filter).  Statutes have no outcome and aren't counted;
// a run without outcome data (old demo, cards index missing) says so instead.
import { useState } from "react";
import FilterBar from "../components/FilterBar.jsx";
import Meta from "../components/Meta.jsx";
import OutcomeChip from "../components/OutcomeChip.jsx";
import StackedBar from "../components/charts/StackedBar.jsx";
import { Pending, Segmented, TabHead } from "../components/primitives.jsx";
import {
  OUTCOME_GROUPS, OUTCOME_SEGMENTS, facetLabel, filterCases, hasOutcomes, outcomeRows, outcomeSegment,
  runCases, segmentFilter,
} from "../lib/cases.js";
import { runPassages } from "../lib/stats.js";

const SPLITS = [
  { value: "outcome", label: "Outcome group" },
  { value: "court_level", label: "Court level" },
  { value: "jurisdiction", label: "Jurisdiction" },
  { value: "decade", label: "Decade" },
];
const SEGMENT_LABEL = Object.fromEntries(OUTCOME_SEGMENTS.map((s) => [s.key, s.label]));

export default function OutcomesTab({
  run, province, provinceLabel, filter, setFilter, setTab, openEvidence, onLook, onAsk,
}) {
  const [split, setSplit] = useState("outcome");
  const [pick, setPick] = useState(null); // {row, segment}
  const topic = run.plan?.topic || "Outcomes";
  const all = runCases(run);
  const opts = { province, provinceLabel };

  if (!runPassages(run).length) {
    return <><TabHead title={topic} /><section className="band"><Pending label="Retrieving sources…" /></section></>;
  }
  if (!hasOutcomes(all)) {
    return (
      <>
        <TabHead title={topic} />
        <section className="band">
          <p className="lead">No outcome data for this exploration.</p>
          <p className="muted">Outcomes come from the case cards, which this run didn't load (an older example, or the cards index is missing).</p>
        </section>
      </>
    );
  }

  const cases = filterCases(all, filter, opts);
  const counted = cases.filter((c) => outcomeSegment(c));
  const statutes = cases.filter((c) => c.doc_type === "statute").length;
  const rows = outcomeRows(cases, split, opts);
  const scale = Math.max(1, ...rows.map((r) => r.n));
  const totals = OUTCOME_GROUPS.map((g) => ({ ...g, n: counted.filter((c) => c.outcome.group === g.key).length }))
    .filter((g) => g.n);

  const picked = pick && rows.find((r) => r.value === pick.row) ? pick : null;
  const pickFilter = picked && segmentFilter(split, picked.row, picked.segment);
  const pickCases = picked ? filterCases(counted, pickFilter, opts) : [];
  const pickTitle = picked && facetLabel(split, picked.row, provinceLabel);
  const pickSub = picked && `${SEGMENT_LABEL[picked.segment]}: ${pickCases.length} ${pickCases.length === 1 ? "case" : "cases"}`;

  function choose(row, segment) {
    const same = picked && picked.row === row && picked.segment === segment;
    setPick(same ? null : { row, segment });
  }
  function askAbout() {
    const ids = pickCases.map((c) => c.evidence_ids[0]).slice(0, 12).join(", ");
    onLook(`${pickTitle}, ${pickSub}`, ids);
    onAsk();
  }

  return (
    <>
      <TabHead title={topic}>
        <Meta className="lbl" items={[`${counted.length} cases with an outcome`, statutes > 0 && `${statutes} statutes not counted`]} />
      </TabHead>
      <FilterBar filter={filter} onFilter={setFilter} provinceLabel={provinceLabel} />
      <section className="outcome-totals" aria-label="Cases per outcome group">
        <span className="lbl">How the courts decided</span>
        <ul>
          {totals.map((g) => (
            <li key={g.key}><span className="disp outcome-total-n">{g.n}</span><span className="small">{g.label}</span></li>
          ))}
        </ul>
      </section>

      <div className="outcomes">
        <section className="outcomes-main">
          <div className="row wrap baseline outcomes-controls">
            <span className="lbl">Outcome by</span>
            <Segmented label="Outcome by" options={SPLITS} value={split} onChange={(v) => { setSplit(v); setPick(null); }} />
          </div>
          <div className="legend outcomes-legend" aria-label="Segment colours">
            {OUTCOME_SEGMENTS.map((s) => (
              <span key={s.key}><i className="dot" style={{ background: s.color }} />{s.label}</span>
            ))}
          </div>
          {rows.length === 0 ? (
            <p className="muted">No case with an outcome matches the filters.</p>
          ) : (
            <ul className="outcome-rows">
              {rows.map((r) => (
                <li key={r.value} className="outcome-row">
                  <span className="outcome-row-label">{r.label}</span>
                  <StackedBar segments={r.segments} scale={scale} label={r.label} height={18}
                    selected={picked?.row === r.value ? picked.segment : null}
                    onSegment={(seg) => choose(r.value, seg)} />
                </li>
              ))}
            </ul>
          )}
          <p className="small muted">
            Bar length is the number of cases, not a percentage, so small groups look small. These are the
            retrieved cases, not a sample of how courts usually decide. Who succeeded is relative to the side
            that brought the case.
          </p>
        </section>

        <aside className="outcomes-side" aria-live="polite">
          {!picked ? (
            <p className="muted">Click a bar segment to see its cases.</p>
          ) : (
            <>
              <span className="lbl">Selected</span>
              <h2 className="reader-title">{pickTitle}</h2>
              <p className="small muted">{pickSub}</p>
              <ul className="rows outcome-picks">
                {pickCases.map((c) => (
                  <li key={c.doc_id}>
                    <button type="button" className="rowlink outcome-pick" onClick={() => openEvidence(c.evidence_ids[0])}>
                      <span className="case-title"><span className="clip">{c.case_name || c.citation}</span></span>
                      <Meta mono className="small muted" items={[c.citation, c.court_abbrev || c.court, c.year]} />
                      <OutcomeChip outcome={c.outcome} compact />
                    </button>
                  </li>
                ))}
              </ul>
              <div className="row wrap">
                <button type="button" className="btn primary small" onClick={() => { setFilter({ ...filter, ...pickFilter }); setTab("sources"); }}>
                  Show these in Sources →
                </button>
                <button type="button" className="btn ghost small" onClick={askAbout}>Ask about them</button>
              </div>
            </>
          )}
        </aside>
      </div>
    </>
  );
}
