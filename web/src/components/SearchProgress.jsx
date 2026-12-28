import { useMemo } from "react";
import { runDocuments } from "../lib/stats.js";
import { TABS } from "../lib/tabs.js";
import { useCorpusMap } from "../lib/useCorpusMap.js";
import { GROUP_COLOR, GROUP_LABEL, placeName } from "../lib/jurisdiction.js";
import { inWhere, whereOf } from "../lib/where.js";
import Legend from "./Legend.jsx";
import PaneDivider from "./PaneDivider.jsx";
import BeadMap from "./map/BeadMap.jsx";

const STATUS = { done: "Done", running: "Working", queued: "Next", failed: "Not available" };
const EARLY = TABS.filter((t) => ["sources", "map", "hub"].includes(t.id));

// The Overview until the short answer is there: how far the search is (out of 100%), what can
// be opened already, and the documents it searches, then keeps, on the map.
export default function SearchProgress({ run, progress, onOpen }) {
  const { map } = useCorpusMap();
  const where = whereOf(run);
  const docs = runDocuments(run);
  const found = useMemo(() => (docs.length ? new Set(docs.map((d) => d.doc_id)) : null), [run.views.case_landscape]); // eslint-disable-line react-hooks/exhaustive-deps
  const searched = useMemo(() => map?.points.filter((p) => inWhere(p, where)).length, [map, run.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const ready = EARLY.filter((t) => progress.ready[t.id]);
  return (
    <section className="searching">
      <div className="searching-side" aria-live="polite">
        <h1 className="disp h-xl">{progress.running[0]?.label || "Starting"}</h1>
        <div className="pct">
          <b className="disp">{progress.pct}%</b>
          <span className="pct-track" aria-hidden="true"><i style={{ width: `${progress.pct}%` }} /></span>
        </div>
        <ol className="stage-list">
          {progress.stages.map((s) => (
            <li key={s.id} className={s.status}>
              <i aria-hidden="true" />
              <span>{s.label}</span>
              <span className="muted">{STATUS[s.status]}</span>
            </li>
          ))}
        </ol>
        <p>
          {found ? <><b className="disp big-n">{docs.length}</b> sources kept{searched ? ` of ${searched.toLocaleString()} documents` : ""}.</>
            : searched ? <><b className="disp big-n">{searched.toLocaleString()}</b> documents being compared.</> : null}
        </p>
        {ready.length > 0 && (
          <div className="ready">
            <h2 className="h-sub">Ready to open</h2>
            <div className="toggles">
              {ready.map((t) => <button key={t.id} type="button" className="pill" onClick={() => onOpen(t.id)}>{t.label}</button>)}
            </div>
          </div>
        )}
        {map && (
          <Legend items={[
            { label: placeName(where.province) || "Provinces", color: GROUP_COLOR.local, mark: "swatch" },
            where.federal && { label: GROUP_LABEL.federal, color: GROUP_COLOR.federal, mark: "swatch" },
            { label: found ? "Not kept" : "Not searched", color: "#CBC9C0", mark: "swatch" },
            { label: "Case" },
            { label: "Law", mark: "law" },
          ]} />
        )}
      </div>
      {map && <PaneDivider id="home" label="Resize the progress column" sized="prev" min={340} minOther={400} stackBelow={912} />}
      {map && <div className="searching-map"><BeadMap points={map.points} where={where} found={found} /></div>}
    </section>
  );
}
