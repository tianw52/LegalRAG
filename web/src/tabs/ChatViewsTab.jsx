import { useMemo, useState } from "react";
import DemoViz from "../components/DemoViz.jsx";
import SourceRows from "../components/SourceRows.jsx";
import StatsChart from "../components/StatsChart.jsx";
import VegaChart from "../components/VegaChart.jsx";
import { Segmented, SourceLinks, TabHead } from "../components/primitives.jsx";
import { chatViews, evidenceIndex } from "../lib/exploration.js";
import { isOutline, sourcesOf } from "../lib/outline.js";

const CHART_PART = { heatmap: "cell", timeline: "dot", share: "part", line: "point", point: "dot", tick: "line" };

export default function ChatViewsTab({ run, openEvidence, onLook, chatOpen, focusView, setFocusView }) {
  const items = chatViews(run);
  const evidenceById = useMemo(() => evidenceIndex(run), [run.evidence]); // eslint-disable-line react-hooks/exhaustive-deps
  const [selection, setSelection] = useState(null);

  if (!items.length) {
    return (
      <>
        <TabHead title="From chat" />
        <section className="band">
          <div className="band-body">
            <p className="lead">No graphs from the chat yet.</p>
            <p className="muted">Ask the chat to compare cases, show the steps, or count cases by court or year.</p>
          </div>
        </section>
      </>
    );
  }

  const active = items.find((v) => v.view_id === focusView) || items[items.length - 1];
  const hidden = active.audit?.unbacked_items || 0;
  const chart = active.renderer === "vega" || active.kind === "stats_chart";
  const list = !chart && isOutline(active.spec);
  const pick = (id) => {
    setFocusView(id);
    setSelection(null);
  };

  return (
    <>
      <TabHead title="From chat">
        {items.length > 1 && (
          <Segmented label="Graph" options={items.map((v) => ({ value: v.view_id, label: v.title }))} value={active.view_id} onChange={pick} />
        )}
        <span className="lbl">Made in the chat</span>
      </TabHead>
      <div className="split">
        <section className="split-main wide">
          <h2 className="disp h-m">{active.title}</h2>
          {active.description && <p className="muted">{active.description}</p>}
          {active.renderer === "vega" ? (
            <VegaChart
              key={active.view_id}
              spec={active.spec}
              onSelect={(row) => {
                setSelection({ label: row.label, detail: row.citations.join("; "), evidenceIds: row.evidence_ids });
                onLook(`${active.title}, ${row.label}`);
              }}
            />
          ) : active.kind === "stats_chart" ? (
            <StatsChart
              spec={active.spec}
              selected={selection?.label}
              onSelect={(b) => {
                setSelection(b ? { label: b.label, detail: b.citations.join("; "), evidenceIds: b.evidence_ids } : null);
                if (b) onLook(`${active.title}, ${b.label}`);
              }}
            />
          ) : (
            <DemoViz
              key={active.view_id}
              spec={active.spec}
              evidenceById={evidenceById}
              onOpen={openEvidence}
              chatOpen={chatOpen}
              onSelect={(s) => {
                setSelection(s);
                if (s) onLook(s.label);
              }}
            />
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
                  {chart ? <SourceLinks ids={selection.evidenceIds} onOpen={openEvidence} />
                    : <SourceRows sources={sourcesOf(selection.evidenceIds, evidenceById)} onOpen={openEvidence} />}
                </>
              ) : (
                <>
                  <span className="lbl">How to read it</span>
                  <p className="small muted">Click any {active.kind === "stats_chart" ? CHART_PART[active.spec?.chart] || "bar" : "item"} to see the passages behind it.</p>
                </>
              )}
            </div>
          </aside>
        )}
      </div>
    </>
  );
}
