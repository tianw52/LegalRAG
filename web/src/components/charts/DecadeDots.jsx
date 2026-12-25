import { useMemo } from "react";
import { facetValue } from "../../lib/cases.js";
import { shortName } from "../../lib/nearby.js";
import ChartDot from "./ChartDot.jsx";
import ChartTip, { CaseTip, relevanceText } from "./ChartTip.jsx";
import useDots from "./useDots.js";
import useWidth from "./useWidth.js";

const FOOT = 48; // decade name and count
const LEFT = 62;
const LINE = 21; // one named source

// With names each source needs a line of its own: push close ones apart, inside the chart.
function spreadDown(placed, bottom) {
  placed.forEach((p, i) => { if (i) p.py = Math.max(p.py, placed[i - 1].py + LINE); });
  for (let i = placed.length - 1, max = bottom; i >= 0; i -= 1, max -= LINE) placed[i].py = Math.min(placed[i].py, max);
}

// One column for each decade that has sources, one dot for each source, better matches higher.
// A column filters to its decade; a dot selects its source.  `cases` are the ones that pass
// the filters, `all` keeps the columns in place while filtering.
export default function DecadeDots({ cases, all, height, names, selectedDecade, onDecade, selectedId, onSelect, colorFor }) {
  const [ref, width] = useWidth(520);
  const decades = useMemo(() => [...new Set(all.map((c) => facetValue(c, "decade")).filter((d) => d != null))].sort((a, b) => a - b), [all]);
  const colW = (width - LEFT) / Math.max(1, decades.length);
  const r = names ? 9 : 8;
  const top = 14;
  const span = height - FOOT - top - 2 * r;
  const items = useMemo(() => {
    const keep = new Set(cases.map((c) => c.doc_id));
    const scores = all.map((c) => c.relevance ?? 0);
    const [lo, hi] = [Math.min(...scores), Math.max(...scores)];
    return decades.flatMap((d, col) => {
      const placed = [];
      const inCol = all.filter((c) => facetValue(c, "decade") === d).sort((a, b) => (b.relevance ?? 0) - (a.relevance ?? 0));
      const mid = LEFT + (col + 0.5) * colW;
      for (const c of inCol) {
        const py = top + r + (1 - ((c.relevance ?? 0) - lo) / (hi - lo || 1)) * span;
        if (names) {
          placed.push({ c, px: mid - colW * 0.38, py });
          continue;
        }
        const free = (x) => placed.every((p) => Math.hypot(p.px - x, p.py - py) > 2 * r + 2);
        const steps = [0, 1, -1, 2, -2, 3, -3].map((k) => (k * (2 * r + 3)) / colW);
        const px = mid + colW * (steps.find((s) => Math.abs(s) < 0.45 && free(mid + s * colW)) ?? steps[0]);
        placed.push({ c, px, py });
      }
      if (names) spreadDown(placed, height - FOOT - r);
      return placed.filter((p) => keep.has(p.c.doc_id));
    });
  }, [cases, all, decades, colW, span, r, names]);
  const { hovered, setOver, onMove, pick } = useDots(items, r);

  return (
    <div ref={ref} className="chart-box">
      <svg width={width} height={height} className={`decades ${hovered ? "over" : ""}`} role="group" aria-label="Sources by decade and match"
        onPointerMove={onMove} onPointerLeave={() => setOver(null)}
        onClick={(e) => { const c = pick(e); if (c) onSelect(c); }}>
        {decades.map((d, i) => {
          const n = items.filter((it) => facetValue(it.c, "decade") === d).length;
          const on = selectedDecade === d;
          const toggle = () => onDecade(on ? null : d);
          return (
            <g key={d} className={`decade ${on ? "on" : ""}`} role="button" tabIndex={0} aria-pressed={on} aria-label={`${d}s: ${n} source${n === 1 ? "" : "s"}`}
              onClick={(e) => { if (!pick({ currentTarget: e.currentTarget.ownerSVGElement, clientX: e.clientX, clientY: e.clientY, nativeEvent: e.nativeEvent })) toggle(); }}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } }}>
              <rect x={LEFT + i * colW + 2} y="0" width={Math.max(4, colW - 4)} height={height} />
              <text x={LEFT + (i + 0.5) * colW} y={height - 27}>{colW < 48 ? `'${String(d).slice(2)}` : `${d}s`}</text>
              <text x={LEFT + (i + 0.5) * colW} y={height - 9} className="n">{n}</text>
            </g>
          );
        })}
        <text x="0" y={top + r + 4} className="axis">Strong</text>
        <text x="0" y={height - FOOT - 4} className="axis">Weak</text>
        {[...items].reverse().map(({ c, px, py }) => (
          <ChartDot key={c.doc_id} x={px} y={py} r={r} color={colorFor(c)} square={c.doc_type === "statute"} pressed={selectedId === c.doc_id}
            className={`${selectedId === c.doc_id ? "on" : ""} ${hovered?.c === c ? "near" : ""}`} label={`${c.case_name || c.citation}, ${c.year}`}
            onFocus={() => setOver(c.doc_id)} onBlur={() => setOver(null)} onPick={() => onSelect(c)} />
        ))}
        {names && items.map(({ c, px, py }) => (
          <text key={c.doc_id} x={px + r + 5} y={py + 5} className="map-name">{shortName(c, Math.max(8, Math.floor((colW * 0.8 - 2 * r) / 7.4)))}</text>
        ))}
      </svg>
      {hovered && (
        <ChartTip x={hovered.px} y={hovered.py} width={width} height={height}>
          <CaseTip c={hovered.c} color={colorFor(hovered.c)}>{relevanceText(hovered.c)}</CaseTip>
        </ChartTip>
      )}
    </div>
  );
}
