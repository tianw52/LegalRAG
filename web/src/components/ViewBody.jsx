import DemoViz from "./DemoViz.jsx";
import StatsChart from "./StatsChart.jsx";
import VegaChart from "./VegaChart.jsx";

// Draws any chart or map a view holds.  onSelect receives {label, detail, evidenceIds} or null.
export default function ViewBody({ view, evidenceById, selected, onSelect, onOpen, chatOpen }) {
  const pick = (b) => onSelect?.(b ? { label: b.label, detail: b.citations.join("; "), evidenceIds: b.evidence_ids } : null);
  if (view.renderer === "vega") return <VegaChart key={view.view_id} spec={view.spec} onSelect={pick} />;
  if (view.kind === "stats_chart") return <StatsChart spec={view.spec} selected={selected?.label} onSelect={pick} />;
  return <DemoViz key={view.view_id} spec={view.spec} evidenceById={evidenceById} onSelect={onSelect} onOpen={onOpen} chatOpen={chatOpen} />;
}
