import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api.js";
import CanadaMap from "../components/charts/CanadaMap.jsx";
import ProvinceBoxes from "../components/charts/ProvinceBoxes.jsx";
import ColorLegend from "../components/ColorLegend.jsx";
import FilterBar from "../components/FilterBar.jsx";
import Meta from "../components/Meta.jsx";
import { Segmented, SourceLinks, TabHead } from "../components/primitives.jsx";
import { caseColor, colorLegend, filterCases, runCases } from "../lib/cases.js";
import { PROVINCE_PATHS } from "../lib/canadaMap.js";
import { GROUP_COLOR } from "../lib/jurisdiction.js";
import { SCC, placeCounts, placeGroup, placeNote, placeOf, placeTitle } from "../lib/places.js";

const SHAPES = [
  { value: "map", label: "Map" },
  { value: "boxes", label: "Boxes" },
];

function Place({ place, code, count, of, province, on, onPick }) {
  const colors = count ? { background: GROUP_COLOR[placeGroup(place, province)], color: "var(--white)" } : null;
  return (
    <button type="button" className={`place ${on ? "on" : ""}`} style={colors} disabled={!count} aria-pressed={on} onClick={onPick}>
      <span className="place-code">{code}</span>
      <span className="disp place-n">{count}</span>
      {of != null && <span className="place-of">of {of} in the collection</span>}
    </button>
  );
}

export default function CaseMapTab({ run, province, provinceLabel, openEvidence, onLook, filter, setFilter }) {
  const [points, setPoints] = useState(null);
  const [picked, setPicked] = useState(null);
  const [over, setOver] = useState(null);
  const [shape, setShape] = useState("map");
  const mapRef = useRef(null);
  const casesRef = useRef(null);
  useEffect(() => {
    api.corpusMap().then((m) => setPoints(m.points)).catch(() => {});
  }, []);

  const all = useMemo(() => runCases(run), [run.views]); // eslint-disable-line react-hooks/exhaustive-deps
  const cases = useMemo(() => filterCases(all, filter, { province }), [all, filter, province]);
  const counts = useMemo(() => placeCounts(cases), [cases]);
  const totals = useMemo(() => points && placeCounts(points), [points]);
  const place = counts[picked] ? picked : null;
  const shown = cases.filter((c) => !place || placeOf(c) === place).sort((a, b) => (b.relevance || 0) - (a.relevance || 0));

  const pick = (p) => {
    setPicked(place === p ? null : p);
    if (place !== p) onLook(placeTitle(p), `${counts[p]} sources`);
  };
  const goTo = (ref) => {
    ref.current.scrollIntoView({ block: "start" });
    ref.current.focus({ preventScroll: true });
  };
  const Provinces = shape === "map" ? CanadaMap : ProvinceBoxes;
  const describe = (p) => `${placeTitle(p)}: ${counts[p] || "none"} of your sources${totals ? `, ${totals[p] || "none"} in the collection` : ""}`;
  const box = (p, code) => (
    <Place place={p} code={code} count={counts[p] || 0} of={totals ? totals[p] || 0 : null} province={province}
      on={place === p} onPick={() => pick(p)} />
  );

  return (
    <>
      <TabHead title="Case map">
        <dl className="head-stats">
          <div><dt className="lbl">Your sources</dt><dd className="disp h-m">{cases.length === all.length ? all.length : `${cases.length}/${all.length}`}</dd></div>
          <div><dt className="lbl">Places</dt><dd className="disp h-m">{Object.keys(counts).length}</dd></div>
        </dl>
      </TabHead>
      <FilterBar filter={filter} onFilter={setFilter} cases={all} province={province} provinceLabel={provinceLabel} />
      <div className="place-split">
        <section ref={mapRef} tabIndex={-1} className="place-map">
          <p className="map-note">Where your sources come from. Each number counts your sources from that place; click one to see only its cases.</p>
          <Segmented label="Show provinces as" options={SHAPES} value={shape} onChange={setShape} />
          <div className="places-national">
            {box(SCC, "Supreme Court of Canada")}
            {box("federal", "Federal courts and laws")}
            {counts.unknown > 0 && box("unknown", "Court not identified")}
          </div>
          <Provinces counts={counts} totals={totals} province={province} picked={place} over={over} onPick={pick} onOver={setOver} describe={describe} />
          <p className="map-caption">{over ? describe(over) : place && PROVINCE_PATHS[place] ? describe(place) : "Point to a province, or tap it, to see how much the collection has from there."}</p>
          <ColorLegend items={colorLegend(cases, "jurisdiction", { province, provinceLabel })} />
          {place && (
            <button type="button" className="btn primary place-see" onClick={() => goTo(casesRef)}>
              See {shown.length} {shown.length === 1 ? "source" : "sources"}: {placeTitle(place)} ↓
            </button>
          )}
        </section>
        <section ref={casesRef} tabIndex={-1} className="place-cases" aria-live="polite">
          <button type="button" className="link small place-back" onClick={() => goTo(mapRef)}>↑ Back to the map</button>
          <div className="place-cases-head">
            <h2 className="lbl">{place ? placeTitle(place) : "All your sources"}</h2>
            {place && <button type="button" className="link small" onClick={() => setPicked(null)}>Show all</button>}
          </div>
          {place && <p className="map-note">{placeNote(place, province)}</p>}
          {!shown.length && <p className="muted">No sources match these filters.</p>}
          <ul>
            {shown.map((c) => (
              <li key={c.doc_id}>
                <i className="dot" style={{ background: caseColor(c, "jurisdiction", province) }} />
                <div className="grow">
                  <button type="button" className="link" onClick={() => openEvidence(c.evidence_ids[0])}>{c.case_name || c.citation}</button>
                  <Meta mono className="small muted" items={[
                    c.citation !== c.case_name && c.citation, c.court || placeTitle(placeOf(c)), c.year,
                    c.relevance != null && `relevance ${c.relevance.toFixed(2)}`,
                  ]} />
                </div>
                <SourceLinks ids={c.evidence_ids} onOpen={openEvidence} />
              </li>
            ))}
          </ul>
        </section>
      </div>
    </>
  );
}
