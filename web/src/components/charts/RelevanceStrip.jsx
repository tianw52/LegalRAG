// One bar per case, in list order; bar height = relevance (best passage score,
// 0–1) against a score axis on the left.  Dashed lines mark the question's band
// thresholds, weak cases are faded, and the selected case shows its score.
// Clicking a bar selects that case.  cases: lib/cases.js runCases() items.
import ChartTip, { CaseTip, relevanceText } from "./ChartTip.jsx";
import { useHover } from "./useDots.js";
import useWidth from "./useWidth.js";

const W = 600;
const H = 96;
const MAX_BAR = 30;
const REACH = 24;
const PAD = 6; // top padding so a 1.0 bar and its label stay inside
const AXIS = [1, 0.5, 0];

// Same mapping for the SVG (viewBox units) and the HTML axis (percent of height).
const y = (score) => H - Math.max(2, (score || 0) * (H - PAD));
const pct = (score) => `${(y(score) / H) * 100}%`;

export default function RelevanceStrip({ cases, bands, selectedId, onSelect, colorFor }) {
  const [ref, width] = useWidth(W);
  const [over, setOver] = useHover();
  if (!cases.length) return null;
  const step = W / cases.length;
  const bar = Math.min(MAX_BAR, Math.max(1, step * 0.6));
  const selIndex = cases.findIndex((c) => c.doc_id === selectedId);
  const sel = cases[selIndex];
  const middle = (i) => ((i + 0.5) / cases.length) * width;
  const overIndex = cases.findIndex((c) => c.doc_id === over);
  const hovered = cases[overIndex];
  const barAt = (e) => {
    const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
    const i = Math.min(cases.length - 1, Math.max(0, Math.floor((x / width) * cases.length)));
    return Math.abs(x - middle(i)) <= REACH ? cases[i] : null;
  };
  function click(e) {
    const c = barAt(e);
    if (c) onSelect(c);
  }
  return (
    <div className="relevance-strip-wrap">
      <div className="relevance-axis" aria-hidden="true">
        {AXIS.map((v) => <span key={v} className="mono" style={{ top: pct(v) }}>{v.toFixed(1)}</span>)}
      </div>
      <div className="relevance-plot" ref={ref}>
        <svg className={`relevance-strip ${hovered ? "over" : ""}`} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img"
          onPointerMove={(e) => e.pointerType !== "touch" && setOver(barAt(e)?.doc_id ?? null)}
          onPointerLeave={() => setOver(null)} onClick={click}
          aria-label={`Relevance of ${cases.length} cases, scores from 0 to 1`}>
          {AXIS.map((v) => <line key={v} x1="0" x2={W} y1={y(v)} y2={y(v)} className="grid-line" />)}
          {bands && ["strong", "related"].map((b) => (
            <line key={b} x1="0" x2={W} y1={y(bands[b])} y2={y(bands[b])} className={`band-line ${b}`} />
          ))}
          {cases.map((c, i) => (
            <rect key={c.doc_id} x={i * step + (step - bar) / 2} width={bar} y={y(c.relevance)}
              height={H - y(c.relevance)} fill={colorFor(c)}
              className={`tick ${c.band === "weak" ? "weak" : ""} ${c.doc_id === selectedId ? "on" : ""} ${c === hovered ? "near" : ""}`} />
          ))}
        </svg>
        {sel?.relevance != null && (
          <span className="relevance-sel mono" style={{ left: `${((selIndex + 0.5) / cases.length) * 100}%`, top: pct(sel.relevance) }}>
            {sel.relevance.toFixed(2)}
          </span>
        )}
        {hovered && (
          <ChartTip key={over} x={middle(overIndex)} y={H} top={y(hovered.relevance)} width={width} height={H}>
            <CaseTip c={hovered} color={colorFor(hovered)}>{relevanceText(hovered)}</CaseTip>
          </ChartTip>
        )}
      </div>
    </div>
  );
}
