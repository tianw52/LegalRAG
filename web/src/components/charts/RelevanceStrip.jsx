// One tick per case, in list order; tick height = relevance (best passage score),
// dashed lines at the question's band thresholds, weak cases faded.  Clicking a
// tick selects that case.  cases: lib/cases.js runCases() items.
const W = 600;
const H = 56;

export default function RelevanceStrip({ cases, bands, selectedId, onSelect, colorFor }) {
  if (!cases.length) return null;
  const step = W / cases.length;
  const y = (score) => H - Math.max(2, (score || 0) * (H - 4));
  return (
    <svg className="relevance-strip" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img"
      aria-label={`Relevance of ${cases.length} cases, most relevant first`}>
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
  );
}
