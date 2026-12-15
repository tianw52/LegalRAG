// One bar per case, in list order; bar height = relevance (best passage score,
// 0–1) against a score axis on the left.  Dashed lines mark the question's band
// thresholds, weak cases are faded, and the selected case shows its score.
// Clicking a bar selects that case.  cases: lib/cases.js runCases() items.
const W = 600;
const H = 96;
const PAD = 6; // top padding so a 1.0 bar and its label stay inside
const AXIS = [1, 0.5, 0];

// Same mapping for the SVG (viewBox units) and the HTML axis (percent of height).
const y = (score) => H - Math.max(2, (score || 0) * (H - PAD));
const pct = (score) => `${(y(score) / H) * 100}%`;

export default function RelevanceStrip({ cases, bands, selectedId, onSelect, colorFor }) {
  if (!cases.length) return null;
  const step = W / cases.length;
  const selIndex = cases.findIndex((c) => c.doc_id === selectedId);
  const sel = cases[selIndex];
  return (
    <div className="relevance-strip-wrap">
      <div className="relevance-axis" aria-hidden="true">
        {AXIS.map((v) => <span key={v} className="mono" style={{ top: pct(v) }}>{v.toFixed(1)}</span>)}
      </div>
      <div className="relevance-plot">
        <svg className="relevance-strip" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img"
          aria-label={`Relevance of ${cases.length} cases, scores from 0 to 1`}>
          {AXIS.map((v) => <line key={v} x1="0" x2={W} y1={y(v)} y2={y(v)} className="grid-line" />)}
          {bands && ["strong", "related"].map((b) => (
            <line key={b} x1="0" x2={W} y1={y(bands[b])} y2={y(bands[b])} className={`band-line ${b}`} />
          ))}
          {cases.map((c, i) => (
            <rect key={c.doc_id} x={i * step + step * 0.2} width={Math.max(1, step * 0.6)} y={y(c.relevance)}
              height={H - y(c.relevance)} fill={colorFor ? colorFor(c) : "var(--ink)"}
              className={`tick ${c.band === "weak" ? "weak" : ""} ${c.doc_id === selectedId ? "on" : ""}`}
              onClick={onSelect ? () => onSelect(c) : undefined}>
              <title>{`${c.case_name || c.citation}: ${c.relevance != null ? c.relevance.toFixed(2) : "no score"}`}</title>
            </rect>
          ))}
        </svg>
        {sel?.relevance != null && (
          <span className="relevance-sel mono" style={{ left: `${((selIndex + 0.5) / cases.length) * 100}%`, top: pct(sel.relevance) }}>
            {sel.relevance.toFixed(2)}
          </span>
        )}
      </div>
    </div>
  );
}
