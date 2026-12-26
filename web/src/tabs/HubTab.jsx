import { useMemo, useState } from "react";
import HeightDivider, { useHeight } from "../components/HeightDivider.jsx";
import HubChart from "../components/HubChart.jsx";
import KeepButton from "../components/KeepButton.jsx";
import Legend from "../components/Legend.jsx";
import PaneDivider from "../components/PaneDivider.jsx";
import { Pending } from "../components/primitives.jsx";
import { FACET_TITLE, caseColor, colorLegend, courtOrPlace, facetLabel, filterCases, outcomeLabel, runCases } from "../lib/cases.js";
import { CHARTS } from "../lib/hub.js";

const SPLITS = [{ value: "succeeded", label: "Who won" }, { value: "outcome", label: "What was decided" }];

// Case Hub: the sources compared by year, jurisdiction, court, outcome, length and law.
// Clicking a bar, a bubble or a year narrows every chart (run.filter, shared with Sources).
export default function HubTab(props) {
  const { run, province, provinceLabel, filter, setFilter, nav, setTab, openEvidence, onLook, onAsk, isKept, onKeep } = props;
  const all = useMemo(() => runCases(run), [run.views]); // eslint-disable-line react-hooks/exhaustive-deps
  const [split, setSplit] = useState("succeeded");
  const [picked, setPicked] = useState(null);
  const [height, sizing] = useHeight("hub-height", { initial: 350, min: 200, max: 800 });
  if (!all.length) return <section className="band">{run.done ? <p>No sources to compare.</p> : <Pending label="Finding sources…" />}</section>;

  const opts = { province, provinceLabel };
  const cases = filterCases(all, filter, opts);
  const active = Object.entries(filter);
  const colorFor = (c) => caseColor(c, "jurisdiction", province);
  const current = cases.find((c) => c.doc_id === picked) || cases[0];
  const big = CHARTS[nav.big] ? nav.big : null;
  const grow = (id) => setTab("hub", { big: id });
  const select = (c) => {
    setPicked(c.doc_id);
    onLook(c.case_name || c.citation, c.evidence_ids[0]);
  };
  const chart = (id, more = { height }) => (
    <HubChart chart={id} all={all} cases={cases} filter={filter} setFilter={setFilter} {...opts} colorFor={colorFor}
      selectedId={current?.doc_id} onSelect={select} {...more} />
  );
  const keep = (id) => <KeepButton item={{ type: "hub", ref: id, filter }} isKept={isKept} onKeep={onKeep} className="link" />;
  const card = (id, { wide, body, act } = {}) => (
    <section key={id} className={`hub-card ${wide ? "wide" : ""}`} aria-label={CHARTS[id].title}>
      <header>
        <h2 className="h-sub">{CHARTS[id].title}</h2>
        {act}
        {keep(id)}
        {wide && (
          <button type="button" className="icon-btn" aria-label={`Enlarge ${CHARTS[id].title}`} onClick={() => grow(id)}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7" /></svg>
          </button>
        )}
      </header>
      {body || chart(id)}
      {id === "jurisdiction" && <p className="small muted">Zoom in for the years, then for each source, oldest first. Federal cases sit in the province where they began, when we know it.</p>}
    </section>
  );

  return (
    <div className="hub">
      <div className="hub-head">
        <h1><b className="disp h-xl">{cases.length}</b> {active.length ? `of ${all.length} sources` : `source${all.length === 1 ? "" : "s"} compared`}</h1>
        {active.map(([k, v]) => (
          <button key={k} type="button" className="pill on" aria-label={`Remove filter ${FACET_TITLE[k]}: ${facetLabel(k, v, provinceLabel)}`}
            onClick={() => setFilter({ ...filter, [k]: null })}>{facetLabel(k, v, provinceLabel)} ×</button>
        ))}
        {active.length ? <button type="button" className="link" onClick={() => setFilter({})}>Clear</button>
          : <span className="muted">Click any bar, jurisdiction or year to narrow every chart.</span>}
        <Legend items={[...colorLegend(all, "jurisdiction", opts).map((l) => ({ ...l, mark: "swatch" })), { label: "Case" }, all.some((c) => c.doc_type === "statute") && { label: "Law", mark: "law" }]} />
        {big && <button type="button" className="pill" onClick={() => grow(null)}>Back to all charts</button>}
      </div>
      {!cases.length ? (
        <p>No source has all of these. <button type="button" className="link" onClick={() => setFilter({})}>Clear the filters</button></p>
      ) : big ? (
        <section className="hub-card big" aria-label={CHARTS[big].title}>
          <header>
            <h2 className="h-sub">{CHARTS[big].title}</h2>
            {big === "jurisdiction" && <span className="muted">Zoom in for the years, then for each source, oldest first.</span>}
            {keep(big)}
          </header>
          {chart(big, { height: 520, names: true })}
        </section>
      ) : (
        <div className="hub-charts">
          <div className="hub-pair">
            {card("year", { wide: true })}
            <PaneDivider id="hub" label="Resize the Year and Jurisdiction charts" min={300} minOther={324} stackBelow={640} />
            {card("jurisdiction", { wide: true, body: chart("jurisdiction", { height: height - 34 }) })}
          </div>
          <HeightDivider label="Resize the height of the Year and Jurisdiction charts" {...sizing} />
          <div className="hub-grid">
            {card("court")}
            {card("outcome", {
              body: chart("outcome", { facet: split }),
              act: (
                <span className="mini-switch" role="group" aria-label="Outcome by">
                  {SPLITS.map((s) => <button key={s.value} type="button" aria-pressed={split === s.value} onClick={() => setSplit(s.value)}>{s.label}</button>)}
                </span>
              ),
            })}
            {card("length")}
            {card("laws")}
          </div>
        </div>
      )}
      {current && (
        <div className="hub-bar" aria-live="polite">
          <i className={`dot big ${current.doc_type === "statute" ? "sq" : ""}`} style={{ background: colorFor(current) }} />
          <b className="clip">{current.case_name || current.citation}</b>
          <span className="clip">{[current.doc_type === "statute" ? "Law" : courtOrPlace(current), current.year].filter(Boolean).join(", ")}</span>
          {current.outcome && <span className="clip">{outcomeLabel(current.outcome)}</span>}
          <span className="hub-bar-act">
            <KeepButton item={{ type: "case", ref: current.doc_id }} isKept={isKept} onKeep={onKeep} />
            <button type="button" className="pill" onClick={() => { onLook(current.case_name || current.citation, current.evidence_ids[0]); onAsk(); }}>Ask</button>
            <button type="button" className="btn primary" onClick={() => openEvidence(current.evidence_ids[0])}>Read</button>
          </span>
        </div>
      )}
    </div>
  );
}
