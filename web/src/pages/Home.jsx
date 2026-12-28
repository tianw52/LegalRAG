import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api.js";
import Legend from "../components/Legend.jsx";
import BeadMap from "../components/map/BeadMap.jsx";
import SplitLine from "../components/SplitLine.jsx";
import { Segmented } from "../components/primitives.jsx";
import { countJurisdictions } from "../lib/beadMap.js";
import { GROUP_COLOR, GROUP_LABEL, PROVINCE_TILES, placeName } from "../lib/jurisdiction.js";
import { runDocuments } from "../lib/stats.js";
import { useCorpusMap } from "../lib/useCorpusMap.js";
import { inWhere, searchable, latestSearches } from "../lib/where.js";

const MIN_QUESTION = 3;
const TALL = 320; // px: from here on the question area counts as expanded

// Home: the map with the choice of where to search on top, the question below.  The map shows
// every document of the collection; the lit ones are those the search will cover.  The line
// between the two moves, and "Expand" gives the question most of the page.
//   ask  {question, where}, kept in App so "Change search" can bring a question back here
export default function Home({ header, ask, setAsk, runs, province, onExplore, onExample, onOpenRun }) {
  const [examples, setExamples] = useState([]);
  const [list, setList] = useState(runs.length ? "runs" : "examples");
  const [askHeight, setAskHeight] = useState(null); // px; null: as high as the question needs
  const askRef = useRef(null);
  const { map, failed } = useCorpusMap();
  const { question, where } = ask;
  const tall = askHeight >= TALL;
  const expand = () => setAskHeight(Math.round(Math.max(TALL, window.innerHeight * 0.6, askRef.current.offsetHeight)));
  const setWhere = (patch) => setAsk({ ...ask, where: { ...where, ...patch } });

  useEffect(() => {
    api.examples(province).then(setExamples).catch(() => setExamples([]));
  }, [province]);

  const points = map?.points;
  const counts = useMemo(() => (points ? countJurisdictions(points) : null), [points]);
  const found = useMemo(() => points?.filter((p) => inWhere(p, where)).length, [points, where]);
  const ready = question.trim().length >= MIN_QUESTION && searchable(where);

  function submit(e) {
    e.preventDefault();
    if (ready) onExplore(question.trim(), where);
  }
  const provinces = PROVINCE_TILES.map((t) => ({ code: t.code, name: t.name, n: counts?.[t.code] }))
    .filter((p) => p.n !== undefined || !counts || p.code === where.province)
    .sort((a, b) => a.name.localeCompare(b.name));

  return (
    <div className="page home">
      {header}
      <main className="home-main">
        <section className="home-map" aria-label="Where to search">
          <div className="where">
            <h1 className="disp h-xl">What does Canadian law say?</h1>
            <label htmlFor="where" className="h-sub">Where to search</label>
            <select id="where" value={where.province} onChange={(e) => setWhere({ province: e.target.value })}>
              <option value="all">All of Canada</option>
              {provinces.map((p) => (
                <option key={p.code} value={p.code}>{p.name}{p.n != null ? `, ${p.n} document${p.n === 1 ? "" : "s"}` : ""}</option>
              ))}
            </select>
            <div role="group" aria-label="What to include" className="toggles">
              {[["federal", "Federal"], ["cases", "Cases"], ["laws", "Laws"]].map(([key, label]) => (
                <button key={key} type="button" className={`pill ${where[key] ? "on" : ""}`} aria-pressed={where[key]}
                  onClick={() => setWhere({ [key]: !where[key] })}>{label}</button>
              ))}
            </div>
            {!searchable(where) ? <p role="status">Choose cases, laws or both.</p> : points && (
              <p role="status"><b className="disp big-n">{found.toLocaleString()}</b> of {points.length.toLocaleString()} documents will be searched.</p>
            )}
          </div>
          {points && (
            <>
              <BeadMap points={points} where={where}
                onProvince={(code) => counts[code] && setWhere({ province: code === where.province ? "all" : code })}
                onFederal={() => setWhere({ federal: !where.federal })} />
              <Legend className="map-key" items={[
                { label: "Each mark is one document", mark: "none" },
                { label: placeName(where.province) || "Provinces", color: GROUP_COLOR.local, mark: "swatch" },
                { label: `${GROUP_LABEL.federal}, applies everywhere`, color: GROUP_COLOR.federal, mark: "swatch" },
                { label: "Not searched", color: "#CBC9C0", mark: "swatch" },
                { label: "Case" },
                { label: "Law", mark: "law" },
              ]} />
            </>
          )}
          {failed && <p className="muted map-off-note">The map is not available right now. You can still search.</p>}
        </section>
        <SplitLine below={askRef} label="Size of the question area" onResize={setAskHeight} />
        <section ref={askRef} className={`home-ask ${tall ? "tall" : ""}`} aria-label="Your question"
          style={askHeight ? { "--ask-height": `${askHeight}px` } : undefined}>
          <form onSubmit={submit} className="ask-box">
            <div className="ask-row">
              <label htmlFor="q">Your question</label>
              <button type="button" className="link" aria-expanded={tall}
                onClick={() => (tall ? setAskHeight(null) : expand())}>{tall ? "Shrink" : "Expand"}</button>
            </div>
            <textarea id="q" rows={2} value={question} onChange={(e) => setAsk({ ...ask, question: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
              }}
              placeholder="Someone keeps coming into my home after I told them to leave" />
            <div className="ask-row">
              <span className="muted">{question.trim() && question.trim().length < MIN_QUESTION ? "Add a few more words." : "Leave out names and addresses."}</span>
              <button type="submit" className="btn primary" disabled={!ready}>Search</button>
            </div>
          </form>
          <div className="home-list">
            {runs.length > 0 ? (
              <Segmented label="Show" value={list} onChange={setList}
                options={[{ value: "runs", label: "Your searches" }, { value: "examples", label: "Examples" }]} />
            ) : examples.length > 0 && <h2 className="h-sub">Or try one</h2>}
            {runs.length > 0 && list === "runs" ? (
              <ul className="rows">
                {latestSearches(runs).map(({ run: r, place }) => (
                  <li key={r.id}>
                    <button type="button" className="rowlink run-row" onClick={() => onOpenRun(r.id)}>
                      <span className="row-text"><span className="clip" title={r.question}>{r.question}</span>{place && <span className="muted">{place}</span>}</span>
                      <span className="muted">{r.done ? `${runDocuments(r).length} sources` : "Searching"}</span>
                    </button>
                  </li>
                ))}
              </ul>
            ) : (
              <ul className="rows">
                {examples.map((ex) => (
                  <li key={ex.query_id}>
                    <button type="button" className="rowlink" onClick={() => onExample(ex)}>
                      <span className="row-text clip" title={ex.text}>{ex.text}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
