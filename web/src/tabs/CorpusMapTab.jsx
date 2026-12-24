import { useEffect, useMemo, useState } from "react";
import { api } from "../api.js";
import ColorLegend from "../components/ColorLegend.jsx";
import FilterBar from "../components/FilterBar.jsx";
import Meta from "../components/Meta.jsx";
import NearbyMap from "../components/charts/NearbyMap.jsx";
import { Pending, Segmented, SourceLinks, TabHead } from "../components/primitives.jsx";
import { caseColor, colorLegend, hasOutcomes, runCases } from "../lib/cases.js";
import { placeInText } from "../lib/jurisdiction.js";
import { siteOf } from "../lib/links.js";
import { SHOW, inView, missedNearby, splitPoints, viewBox } from "../lib/nearby.js";

function DotCard({ doc, leftOut, openEvidence }) {
  return (
    <>
      <div className="map-card-name">{doc.case_name || doc.citation}</div>
      <Meta mono className="small muted" items={[
        doc.citation !== doc.case_name && doc.citation, doc.court, doc.year,
        doc.evidence_ids ? doc.relevance != null && `relevance ${doc.relevance.toFixed(2)}` : "not among your sources",
        leftOut && "left out by the filters",
      ]} />
      {doc.evidence_ids ? (
        <div className="map-card-row">
          <button type="button" className="btn primary small" onClick={() => openEvidence(doc.evidence_ids[0])}>Read passages</button>
          <SourceLinks ids={doc.evidence_ids} onOpen={openEvidence} />
        </div>
      ) : siteOf(doc.url) && (
        <div className="map-card-row">
          <a className="btn small" href={doc.url} target="_blank" rel="noreferrer">Open on {siteOf(doc.url)}</a>
        </div>
      )}
    </>
  );
}

export default function CorpusMapTab({
  run, province, provinceLabel, openEvidence, onLook, filter, setFilter, colorBy, setColorBy,
}) {
  const [map, setMap] = useState(null);
  const [question, setQuestion] = useState(null);
  const [failed, setFailed] = useState(false);
  const [show, setShow] = useState("all");
  const [showOthers, setShowOthers] = useState(true);
  const [sel, setSel] = useState(null);
  const ask = run.query?.reformulated || run.question;
  const opts = { province, provinceLabel };

  useEffect(() => {
    api.corpusMap().then(setMap).catch(() => setFailed(true));
  }, []);
  useEffect(() => {
    let live = true;
    if (ask) api.locateQuestion(ask).then((r) => live && setQuestion(r)).catch(() => live && setQuestion(null));
    return () => { live = false; };
  }, [ask]);

  const cases = useMemo(() => runCases(run), [run.views]); // eslint-disable-line react-hooks/exhaustive-deps
  const { mine, off, rest } = useMemo(
    () => splitPoints(map?.points || [], cases, filter, province), [map, cases, filter, province]);
  const filtered = Boolean(run.query?.jurisdictions?.length);
  const missed = useMemo(
    () => missedNearby(question, map?.points || [], cases, { province, filtered }), [question, map, cases, province, filtered]);
  const home = placeInText(province);
  const outcomes = hasOutcomes(cases);
  const by = outcomes ? colorBy : "jurisdiction";
  const colorFor = (c) => caseColor(c, by, province);
  const total = mine.length + off.length;
  const weak = cases.find((c) => c.band === "weak");
  const legend = [
    ...colorLegend(cases, by, opts),
    weak && { key: "weak", label: "Weak match", color: colorFor(weak), mark: "faded" },
    { key: "rest", label: "Other documents", color: "#B3B1A7", mark: "small", hidden: !showOthers },
    { key: "area", label: "Area: the law most documents there mention", mark: "none", hidden: !showOthers },
  ].filter(Boolean);

  function select(c) {
    setSel(c?.doc_id ?? null);
    if (c) onLook(c.case_name || c.citation, c.year);
  }
  function showOnMap(p) {
    setShowOthers(true);
    if (!inView(p, viewBox(show, mine, question))) setShow("all");
    select(p);
  }

  if (failed) {
    return (
      <>
        <TabHead title="Similar cases" />
        <section className="band"><p className="muted">The map is not available on this server. The other tabs show the same sources.</p></section>
      </>
    );
  }

  return (
    <>
      <TabHead title="Similar cases">
        {map && (
          <dl className="head-stats">
            <div><dt className="lbl">Your sources</dt><dd className="disp h-m">{mine.length === total ? total : `${mine.length}/${total}`}</dd></div>
            <div><dt className="lbl">In the collection</dt><dd className="disp h-m">{map.points.length.toLocaleString()}</dd></div>
          </dl>
        )}
      </TabHead>
      <FilterBar filter={filter} onFilter={setFilter} cases={cases} province={province} provinceLabel={provinceLabel}
        colorBy={colorBy} onColorBy={outcomes ? setColorBy : null} />
      <section className="timeline nearby">
        <p className="map-note">
          Each dot is a decision or a law. Dots close together are about similar things; direction and empty space mean
          nothing. Click a dot to see what it is.
        </p>
        <div className="nearby-show">
          <Segmented label="Show" options={SHOW} value={show} onChange={setShow} />
          <label className="tick-box">
            <input type="checkbox" checked={showOthers} onChange={(e) => setShowOthers(e.target.checked)} />
            Show other documents
          </label>
        </div>
        <ColorLegend title={by === "outcome" ? "Your sources, by who succeeded" : "Your sources"} items={legend} />
        {!map && <Pending label="Loading the map…" />}
        {map && !mine.length && <p className="muted">No sources match these filters.</p>}
        {map && (
          <NearbyMap mine={mine} off={off} rest={rest} landmarks={map.landmarks} question={question} show={show} showOthers={showOthers}
            colorFor={colorFor} selectedId={sel} onSelect={select} card={(c) => <DotCard doc={c} leftOut={off.some((o) => o.doc_id === c.doc_id)} openEvidence={openEvidence} />} />
        )}
      </section>
      {missed.length > 0 && (
        <section className="band nearby-missed">
          <h2 className="lbl band-label">Similar, but not in your sources</h2>
          <div className="band-body">
            <p className="map-note">
              Your search covered {filtered ? `${home} and federal law` : "all of Canada"}.
              {missed.some((p) => p.elsewhere && p.doc_type !== "statute")
                && ` Courts in ${home} do not have to follow decisions from other provinces, but those decisions can show how similar facts were judged.`}
            </p>
            <ul>
              {missed.map((p) => (
                <li key={p.doc_id}>
                  <div className="missed-name">
                    <button type="button" className="link" title="Show on the map" onClick={() => showOnMap(p)}>{p.case_name || p.citation}</button>
                  </div>
                  <span className="missed-why">{p.why}</span>
                  <Meta mono className="small muted"
                    items={[p.citation !== p.case_name && p.citation, p.court, !p.citation?.includes(p.year) && p.year]} />
                </li>
              ))}
            </ul>
          </div>
        </section>
      )}
    </>
  );
}
