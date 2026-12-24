// Outcomes: how the courts decided the retrieved cases.  Layout follows the
// "Outcome breakdown" canvas (docs/case_views_implementation.md step 5):
//
//   head   "How the courts decided" / OUTCOMES, totals per segment (who succeeded,
//          outcome unknown) with their colour
//   main   "Outcome by" toggle (outcome group, court level, jurisdiction, decade);
//          rows of label | bar | n=…, bar length = number of cases, segments show
//          their counts; note; colour legend
//   side   the selected segment: its cases (open in Sources), "Filter all views to
//          these N", "Ask about them".  The largest segment is selected at first.
//
// Follows the shared filter (run.filter).  Statutes have no outcome and aren't counted;
// a run without outcome data (old demo, cards index missing) says so instead.
import { useState } from "react";
import FilterBar from "../components/FilterBar.jsx";
import Meta from "../components/Meta.jsx";
import StackedBar from "../components/charts/StackedBar.jsx";
import { Pending, TabHead } from "../components/primitives.jsx";
import {
  OUTCOME_SEGMENTS, facetLabel, filterCases, hasOutcomes, outcomeRows, outcomeSegment, runCases, segmentFilter,
} from "../lib/cases.js";
import { runPassages } from "../lib/stats.js";

const SPLITS = [
  { value: "outcome", label: "Outcome group" },
  { value: "court_level", label: "Court level" },
  { value: "jurisdiction", label: "Jurisdiction" },
  { value: "decade", label: "Decade" },
];
const SEGMENT = Object.fromEntries(OUTCOME_SEGMENTS.map((s) => [s.key, s]));

// The largest segment of the largest row: the canvas always shows a selection.
function defaultPick(rows) {
  let best = null;
  for (const r of rows) {
    for (const s of r.segments) if (!best || s.value > best.n) best = { row: r.value, segment: s.key, n: s.value };
  }
  return best && best.n > 0 ? { row: best.row, segment: best.segment } : null;
}

export default function OutcomesTab({
  run, province, provinceLabel, filter, setFilter, setTab, openEvidence, onLook, onAsk,
}) {
  const [split, setSplit] = useState("outcome");
  const [chosen, setChosen] = useState(null); // {row, segment}
  const all = runCases(run);
  const opts = { province, provinceLabel };

  if (!runPassages(run).length) {
    return <><TabHead title="Outcomes" /><section className="band"><Pending label="Retrieving sources…" /></section></>;
  }
  if (!hasOutcomes(all)) {
    return (
      <>
        <TabHead title="Outcomes" />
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
  const totals = OUTCOME_SEGMENTS.filter((s) => all.some((c) => outcomeSegment(c) === s.key))
    .map((s) => ({ ...s, n: counted.filter((c) => outcomeSegment(c) === s.key).length }));

  const valid = chosen && rows.some((r) => r.value === chosen.row && r.segments.some((s) => s.key === chosen.segment && s.value));
  const pick = valid ? chosen : defaultPick(rows);
  const pickFilter = pick && segmentFilter(split, pick.row, pick.segment);
  const pickCases = pick ? filterCases(counted, pickFilter, opts) : [];
  const pickTitle = pick && facetLabel(split, pick.row, provinceLabel);
  const n = pickCases.length;
  const pickSub = pick && `${SEGMENT[pick.segment].label}: ${n} ${n === 1 ? "case" : "cases"}`;
  const question = `What do these ${n} cases have in common?`;

  function askAbout() {
    onLook(`${pickTitle}, ${pickSub}`, pickCases.map((c) => c.evidence_ids[0]).slice(0, 12).join(", "));
    onAsk();
  }

  return (
    <>
      <section className="outcomes-head">
        <div className="outcomes-head-title">
          <span className="lbl">How the courts decided</span>
          <h1 className="disp">Outcomes</h1>
        </div>
        <dl className="outcome-totals">
          {totals.map((t) => (
            <div key={t.key}>
              <dt className="lbl"><i className="dot" style={{ background: t.color }} />{t.label}</dt>
              <dd className="disp">{t.n}</dd>
            </div>
          ))}
        </dl>
      </section>
      <FilterBar filter={filter} onFilter={setFilter} cases={all} province={province} provinceLabel={provinceLabel} />

      <div className="outcomes">
        <section className="outcomes-main">
          <div className="outcomes-controls">
            <h2 className="lbl">Outcome by</h2>
            <span className="split-toggle" role="group" aria-label="Outcome by">
              {SPLITS.map((s) => (
                <button key={s.value} type="button" className={split === s.value ? "on" : ""} aria-pressed={split === s.value}
                  onClick={() => { setSplit(s.value); setChosen(null); }}>
                  {s.label}
                </button>
              ))}
            </span>
          </div>
          {rows.length === 0 ? (
            <p className="muted">No case with an outcome matches the filters.</p>
          ) : (
            <ul className="outcome-rows">
              {rows.map((r) => (
                <li key={r.value} className="outcome-row">
                  <span className="outcome-row-label">{r.label}</span>
                  <StackedBar segments={r.segments} scale={scale} label={r.label}
                    selected={pick?.row === r.value ? pick.segment : null}
                    onSegment={(seg) => setChosen({ row: r.value, segment: seg })} />
                  <span className="mono outcome-row-n">n={r.n}</span>
                </li>
              ))}
            </ul>
          )}
          <div className="mono outcomes-note">
            <span>Bar length = number of cases (not %), so small groups look small.</span>
            <span>Who succeeded is relative to the side that brought the case.</span>
            {statutes > 0 && <span>{statutes} {statutes === 1 ? "statute" : "statutes"} not counted (no outcome).</span>}
          </div>
          <div className="mono outcomes-legend" aria-label="Colours">
            {OUTCOME_SEGMENTS.map((s) => <span key={s.key}><i style={{ background: s.color }} />{s.label}</span>)}
          </div>
        </section>

        <aside className="outcomes-side" aria-live="polite">
          <span className="lbl">Selected</span>
          {!pick ? (
            <p className="muted">No cases to show.</p>
          ) : (
            <>
              <div className="outcomes-side-title">
                <i style={{ background: SEGMENT[pick.segment].color }} />
                <span className="disp">{pickTitle}</span>
              </div>
              <span className="mono small muted">{pickSub}</span>
              <ul className="outcome-picks">
                {pickCases.map((c) => (
                  <li key={c.doc_id}>
                    <button type="button" className="outcome-pick" onClick={() => openEvidence(c.evidence_ids[0])}>
                      <span className="outcome-pick-name">{c.case_name || c.citation}</span>
                      <Meta mono className="small muted" items={[c.citation, c.court_abbrev || c.court, c.year, c.outcome?.ruling]} />
                    </button>
                  </li>
                ))}
              </ul>
              <button type="button" className="link mono small" style={{ alignSelf: "flex-start" }}
                onClick={() => { setFilter({ ...filter, ...pickFilter }); setTab("sources"); }}>
                Filter all views to these {n} →
              </button>
              <button type="button" className="outcomes-ask" onClick={askAbout}>
                <span className="lbl">Ask about them</span>
                <span className="small">“{question}”</span>
              </button>
            </>
          )}
        </aside>
      </div>
    </>
  );
}
