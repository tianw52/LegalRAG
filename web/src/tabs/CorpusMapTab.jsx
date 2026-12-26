import { useEffect, useMemo, useState } from "react";
import Legend from "../components/Legend.jsx";
import FilterBar from "../components/FilterBar.jsx";
import KeepButton from "../components/KeepButton.jsx";
import PaneDivider from "../components/PaneDivider.jsx";
import NearbyMap from "../components/charts/NearbyMap.jsx";
import { Pending } from "../components/primitives.jsx";
import { caseColor, colorLegend, hasOutcomes, runCases } from "../lib/cases.js";
import { placeInText } from "../lib/jurisdiction.js";
import { siteOf } from "../lib/links.js";
import { useNearQuestion } from "../lib/useNearQuestion.js";
import { OUTSIDE, SHOW, centreOn, inView, missedNearby, splitPoints, viewBox } from "../lib/nearby.js";
import { useMapView } from "../lib/useMapView.js";

const NONE = [];

function DotCard({ doc, leftOut, openEvidence, isKept, onKeep, onAsk }) {
  return (
    <>
      <div className="map-card-name">{doc.case_name || doc.citation}</div>
      <span className="muted">{[doc.doc_type === "statute" ? "Law" : doc.court, doc.year].filter(Boolean).join(", ")}</span>
      {!doc.evidence_ids && <span>Not in your sources</span>}
      {leftOut && <span>Your source, hidden by the filters</span>}
      <div className="map-card-row">
        {doc.evidence_ids ? (
          <>
            <button type="button" className="btn primary" onClick={() => openEvidence(doc.evidence_ids[0])}>Read</button>
            <KeepButton item={{ type: "case", ref: doc.doc_id }} isKept={isKept} onKeep={onKeep} />
          </>
        ) : siteOf(doc.url) && <a className="pill" href={doc.url} target="_blank" rel="noreferrer">Open on {siteOf(doc.url)} ↗</a>}
        <button type="button" className="link" onClick={onAsk}>Ask about it</button>
      </div>
    </>
  );
}

// Similar cases: the whole collection as a map, close dots are about similar things.  Beside
// it, the documents near the question that the search left out, and the sources by match.
export default function CorpusMapTab({
  run, province, provinceLabel, openEvidence, onLook, onAsk, filter, setFilter, colorBy, setColorBy, nav, isKept, onKeep,
}) {
  const { map, failed, question } = useNearQuestion(run);
  const [show, setShow] = useState("near");
  const [showOthers, setShowOthers] = useState(true);
  const [help, setHelp] = useState(false);
  const [find, setFind] = useState("");
  const [sel, setSel] = useState(nav.doc || null);
  const opts = { province, provinceLabel };

  const cases = useMemo(() => runCases(run), [run.views]); // eslint-disable-line react-hooks/exhaustive-deps
  const points = map?.points || NONE;
  const { mine, off, rest } = useMemo(() => splitPoints(points, cases, filter, province), [points, cases, filter, province]);
  const filtered = Boolean(run.query?.jurisdictions?.length);
  const missed = useMemo(() => missedNearby(question, points, cases, { province, filtered, k: 4 }), [question, points, cases, province, filtered]);
  const matches = useMemo(() => {
    const q = find.trim().toLowerCase();
    return q.length < 2 ? [] : points.filter((p) => `${p.case_name || ""} ${p.citation || ""}`.toLowerCase().includes(q)).slice(0, 6);
  }, [find, points]);
  const view = useMapView(useMemo(() => viewBox(show, mine, question), [show, mine, question]));
  const home = placeInText(province);
  const outcomes = hasOutcomes(cases);
  const by = outcomes ? colorBy : "jurisdiction";
  const colorFor = (c) => caseColor(c, by, province);
  const legend = [
    ...colorLegend(cases, by, opts).map((l) => ({ ...l, mark: "swatch" })),
    { label: "Case" },
    { label: "Law", mark: "law" },
    cases.some((c) => c.band === "weak") && { label: "Weak match", color: "var(--ink)", mark: "faded" },
    showOthers && { label: "Not in your sources", color: OUTSIDE, mark: "small" },
    question && { label: "Your question", mark: "question" },
  ];

  function select(c) {
    setSel(c?.doc_id ?? null);
    if (c) onLook(c.case_name || c.citation, c.evidence_ids?.[0] || c.year);
  }
  function showOnMap(p) {
    setShowOthers(true);
    setFind("");
    if (!inView(p, view.view)) view.glide((now) => centreOn(now, p));
    select(p);
  }
  useEffect(() => { // opened for one document: go to it
    const p = nav.doc && points.find((x) => x.doc_id === nav.doc);
    if (p) showOnMap(p);
  }, [points, nav.doc]); // eslint-disable-line react-hooks/exhaustive-deps

  if (failed) {
    return <section className="band"><p>The map is not available right now. Your sources are in the Sources tab.</p></section>;
  }
  if (!map) return <section className="band"><Pending label="Loading the map…" /></section>;

  const row = (p, why) => (
    <li key={p.doc_id}>
      <button type="button" className={`rowlink ${sel === p.doc_id ? "on" : ""}`} aria-pressed={sel === p.doc_id} onClick={() => showOnMap(p)}>
        <i className={`dot big ${p.doc_type === "statute" ? "sq" : ""}`} style={{ background: p.evidence_ids ? colorFor(p) : OUTSIDE }} />
        <span className="row-text"><b>{p.case_name || p.citation}</b><span className="muted">{why}</span></span>
      </button>
    </li>
  );
  const isShown = (value) => show === value && !view.moved; // neither once the map was moved by hand
  const about = (p) => [p.doc_type === "statute" ? "Law" : p.court, p.year].filter(Boolean).join(", ");

  return (
    <div className="similar">
      <div className="similar-main">
        <div className="similar-tools">
          <div role="group" aria-label="Show" className="toggles">
            {SHOW.map((o) => (
              <button key={o.value} type="button" className={`pill ${isShown(o.value) ? "on" : ""}`} aria-pressed={isShown(o.value)}
                onClick={() => { setShow(o.value); view.goHome(viewBox(o.value, mine, question)); }}>{o.label}</button>
            ))}
          </div>
          <div className="finder">
            <input className="field" type="search" aria-label="Find a case" placeholder="Find a case" value={find} onChange={(e) => setFind(e.target.value)} />
            {find.trim().length > 1 && (
              <ul className="rows finder-list">
                {matches.length ? matches.map((p) => row(p, about(p))) : <li><p className="muted">No case or law with that name.</p></li>}
              </ul>
            )}
          </div>
          <button type="button" className="link" aria-expanded={help} onClick={() => setHelp(!help)}>How to read this</button>
        </div>
        <FilterBar filter={filter} onFilter={setFilter} cases={cases} province={province} provinceLabel={provinceLabel}
          colorBy={colorBy} onColorBy={outcomes ? setColorBy : null} />
        {help && (
          <p className="map-note">
            Dots close together are about similar things. Grey names are the main law of an area. Direction and empty space mean nothing. Drag to move, scroll or pinch to zoom, and click a dot to see what it is.
          </p>
        )}
        {!mine.length && <p className="muted">No sources match these filters.</p>}
        <div className="nearby">
          <NearbyMap mine={mine} off={off} rest={rest} landmarks={map.landmarks} question={question} map={view} named={show === "near"} showOthers={showOthers}
            colorFor={colorFor} selectedId={sel} onSelect={select}
            card={(c) => <DotCard doc={c} leftOut={off.some((o) => o.doc_id === c.doc_id)} openEvidence={openEvidence} isKept={isKept} onKeep={onKeep} onAsk={onAsk} />} />
        </div>
        <Legend items={legend}>
          <label className="tick-box">
            <input type="checkbox" checked={showOthers} onChange={(e) => setShowOthers(e.target.checked)} />
            Show other documents
          </label>
        </Legend>
      </div>
      <PaneDivider id="similar" label="Resize the list of cases" min={280} minOther={480} stackBelow={960} />
      <aside className="similar-side">
        {missed.length > 0 && (
          <section>
            <h2 className="h-sub">Similar, not in your sources</h2>
            <p className="small muted">They matched your question less well.</p>
            <ul className="rows">{missed.map((p) => row(p, p.why || about(p)))}</ul>
            {missed.some((p) => p.elsewhere && p.doc_type !== "statute")
              && <p className="small muted">Courts in {home} do not have to follow decisions from other provinces, but they can be persuasive.</p>}
          </section>
        )}
        <section>
          <h2 className="h-sub">Your sources, best match first</h2>
          <ul className="rows">{mine.map((p) => row(p, about(p)))}</ul>
        </section>
      </aside>
    </div>
  );
}
