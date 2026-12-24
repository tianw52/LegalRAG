import { useMemo, useState } from "react";
import DemoViz from "../components/DemoViz.jsx";
import SourceRows from "../components/SourceRows.jsx";
import { Pending, Segmented, TabHead } from "../components/primitives.jsx";
import { evidenceIndex } from "../lib/exploration.js";
import { cleanDetail, isOutline, leftOut, sourcesOf } from "../lib/outline.js";
import { useKept } from "../lib/useKept.js";

// Agent-chosen relation maps (0–3, decided by the planner), one at a time.
export default function RelationsTab({ run, openEvidence, onLook, chatOpen }) {
  const planned = run.plan?.views || [];
  const built = run.viewOrder.map((id) => run.views[id]).filter((v) => v.source === "agent");
  const [current, setCurrent] = useKept(run.plan, "map", null);
  const [selection, setSelection] = useState(null);
  const evidenceById = useMemo(() => evidenceIndex(run), [run.evidence]); // eslint-disable-line react-hooks/exhaustive-deps
  const topic = run.plan?.topic || "Relations";

  if (!run.plan) {
    return (
      <>
        <TabHead title={topic} />
        <section className="band"><Pending label={run.done ? "No plan was produced." : "Deciding which maps would help…"} /></section>
      </>
    );
  }
  if (!planned.length) {
    return (
      <>
        <TabHead title={topic} />
        <section className="band">
          <h2 className="lbl band-label">Relations</h2>
          <div className="band-body">
            <p className="lead">No extra maps for this question.</p>
            <p className="muted">{cleanDetail(run.plan.extra_views_reason, evidenceById)}</p>
          </div>
        </section>
      </>
    );
  }

  const options = planned.map((pv, i) => ({ value: `adhoc_${i}`, label: pv.title }));
  const activeId = current && options.some((o) => o.value === current) ? current : options[0].value;
  const index = Number(activeId.split("_")[1]);
  const view = built.find((v) => v.view_id === activeId);
  const error = run.viewErrors?.[activeId];
  const list = view && isOutline(view.spec);
  const why = cleanDetail(planned[index]?.why_useful || planned[index]?.focus, evidenceById);
  const hidden = list ? leftOut(view.spec.items) : view?.audit?.unbacked_items || 0;

  return (
    <>
      <TabHead title={topic}>
        {options.length > 1 && (
          <Segmented
            label="Map"
            options={options}
            value={activeId}
            onChange={(v) => {
              setCurrent(v);
              setSelection(null);
            }}
          />
        )}
        <span className="lbl">Chosen for this question</span>
      </TabHead>
      <div className="split">
        <section className="split-main wide">
          {options.length === 1 && <h2 className="disp h-m">{planned[0].title}</h2>}
          <p className="muted">{cleanDetail(planned[index]?.purpose, evidenceById)}</p>
          {list && why && <p className="muted map-why"><b>Why this map</b> {why}</p>}
          {view ? (
            <DemoViz
              spec={view.spec}
              evidenceById={evidenceById}
              onOpen={openEvidence}
              chatOpen={chatOpen}
              onSelect={(s) => {
                setSelection(s);
                if (s) onLook(s.label);
              }}
            />
          ) : error ? (
            <p className="error small">This map couldn't be built: {error}</p>
          ) : (
            <Pending label="Building this map…" />
          )}
          {hidden > 0 && (
            <p className="small muted">{hidden} item{hidden > 1 ? "s" : ""} not backed by a retrieved source {hidden > 1 ? "were" : "was"} hidden.</p>
          )}
        </section>
        {!list && (
          <aside className="split-side right" aria-live="polite">
            <div className="side-stay">
              {selection ? (
                <>
                  <span className="lbl">Selected</span>
                  <span className="disp h-s">{selection.label}</span>
                  {selection.detail && <p className="muted">{selection.detail}</p>}
                  <SourceRows sources={sourcesOf(selection.evidenceIds, evidenceById)} onOpen={openEvidence} />
                </>
              ) : (
                <>
                  <span className="lbl">Why this map</span>
                  <p className="muted">{why}</p>
                  <p className="small muted">Click any item to see the passages behind it.</p>
                </>
              )}
            </div>
          </aside>
        )}
      </div>
    </>
  );
}
