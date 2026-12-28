import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api.js";
import Legend from "../components/Legend.jsx";
import BeadMap from "../components/map/BeadMap.jsx";
import SplitLine from "../components/SplitLine.jsx";
import Walkthrough from "../components/Walkthrough.jsx";
import { Segmented } from "../components/primitives.jsx";
import { countJurisdictions } from "../lib/beadMap.js";
import { GROUP_COLOR, GROUP_LABEL, PROVINCE_TILES, placeName } from "../lib/jurisdiction.js";
import { runDocuments } from "../lib/stats.js";
import { useCorpusMap } from "../lib/useCorpusMap.js";
import { firstTime, homeSteps } from "../lib/walkthrough.js";
import { inWhere, searchable, latestSearches } from "../lib/where.js";

const MIN_QUESTION = 3;

// Home: the map with the choice of where to search on top, the question below.  The map shows
// every document of the collection; the lit ones are those the search will cover.  The line
// between the two moves, and the corner of the text box sizes the question.
//   guide  the walkthrough's part 1 is open; onGuideEnd(example) goes on with that example's result
//   ask  {question, where}, kept in App so "Change search" can bring a question back here
export default function Home({ header, userId, hasProvince, guide, onGuide, onGuideEnd, ask, setAsk, runs, province, onExplore, onExample, onOpenRun }) {
  const [examples, setExamples] = useState([]);
  const [loaded, setLoaded] = useState(false); // the examples, or that there are none
  const [list, setList] = useState(runs.length ? "runs" : "examples");
  const askRef = useRef(null);
  const textRef = useRef(null);
  const { map, failed } = useCorpusMap();
  const { question, where } = ask;
  // The line sizes the text box, like the corner of the box; without a height it fits the text
  const resizeAsk = (height) => {
    const text = textRef.current;
    text.style.height = height == null ? "" : `${text.offsetHeight + height - askRef.current.offsetHeight}px`;
  };
  const setWhere = (patch) => setAsk({ ...ask, where: { ...where, ...patch } });

  useEffect(() => {
    api.examples(province).then(setExamples).catch(() => setExamples([])).finally(() => setLoaded(true));
  }, [province]);
  useEffect(() => {
    if (loaded && firstTime(userId)) onGuide();
  }, [loaded, userId]); // eslint-disable-line react-hooks/exhaustive-deps
  const prepared = examples.find((ex) => ex.demo); // the walkthrough goes on with its result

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
          <div className="where" data-guide="where">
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
        <SplitLine below={askRef} label="Size of the question area" onResize={resizeAsk} />
        <section ref={askRef} className="home-ask" aria-label="Your question">
          <form onSubmit={submit} className="ask-box" data-guide="ask">
            <SplitLine corner below={askRef} onResize={resizeAsk} />
            <label htmlFor="q">Your question</label>
            <textarea ref={textRef} id="q" rows={2} value={question} onChange={(e) => setAsk({ ...ask, question: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
              }}
              placeholder="Someone keeps coming into my home after I told them to leave" />
            <div className="ask-row">
              <span className="muted">{question.trim() && question.trim().length < MIN_QUESTION ? "Add a few more words." : "Leave out names and addresses."}</span>
              <button type="submit" className="btn primary" disabled={!ready}>Search</button>
            </div>
          </form>
          <div className="home-list" data-guide={prepared ? "examples" : undefined}>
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
      {guide && loaded && (
        <Walkthrough steps={homeSteps(hasProvince)} onStep={(id) => id === "examples" && setList("examples")}
          onClose={() => onGuideEnd(prepared)} />
      )}
    </div>
  );
}
