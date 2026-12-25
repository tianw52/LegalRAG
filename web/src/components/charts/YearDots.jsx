import { useMemo } from "react";
import { facetLabel } from "../../lib/cases.js";
import { inSpan, yearColumns } from "../../lib/hub.js";
import { placeLabels, shortName } from "../../lib/nearby.js";
import ChartDot from "./ChartDot.jsx";
import ChartTip, { CaseTip, relevanceText } from "./ChartTip.jsx";
import useDots from "./useDots.js";
import useWidth from "./useWidth.js";

const FOOT = 50; // years and counts
const LEFT = 62;
const COLUMN = 46; // the narrowest column with a readable year

// The sources over the years, better matches higher.  The columns follow the years found: one
// year each when they are close, up to 50 when they are far apart (lib/hub.js yearColumns).
// A column filters to its years; a dot selects its source.  `cases` are the ones that pass
// the filters, `all` keeps the columns in place while filtering.
export default function YearDots({ cases, all, height, names, selected, onYears, selectedId, onSelect, colorFor }) {
  const [ref, width] = useWidth(520);
  const plot = width - LEFT;
  const axis = useMemo(() => yearColumns(all, Math.max(1, Math.floor(plot / COLUMN))), [all, plot]);
  const r = names ? 9 : 8;
  const top = 8 + r;
  const base = height - FOOT;
  const items = useMemo(() => {
    if (!axis) return [];
    const keep = new Set(cases.map((c) => c.doc_id));
    const scores = all.map((c) => c.relevance ?? 0);
    const [lo, hi] = [Math.min(...scores), Math.max(...scores)];
    const perYear = plot / (axis.to - axis.from + 1);
    const colW = perYear * axis.step;
    const placed = [];
    for (const c of all.filter((x) => x.year).sort((a, b) => (b.relevance ?? 0) - (a.relevance ?? 0))) {
      const left = LEFT + Math.floor((c.year - axis.from) / axis.step) * colW;
      const x = LEFT + (c.year - axis.from + 0.5) * perYear;
      const y = top + (1 - ((c.relevance ?? 0) - lo) / (hi - lo || 1)) * (base - r - 6 - top);
      placed.push({ c, ...freeSpot(placed, x, y, { r, x0: left + r + 1, x1: left + colW - r - 1, y0: top, y1: base - r - 2 }) });
    }
    return placed.filter((p) => keep.has(p.c.doc_id));
  }, [cases, all, axis, plot, base, top, r]);
  const { hovered, setOver, onMove, pick } = useDots(items, r);
  if (!axis) return <p className="muted">The sources have no years.</p>;

  const colW = plot / axis.columns.length;
  const labels = !names ? [] : placeLabels(items.map(({ c, px, py }) => ({ x: px + 1, y: py, text: shortName(c), id: c.doc_id })), {
    width, charW: 7, taken: items.map(({ px, py }) => ({ l: px - r, r: px + r, t: py - r, b: py + r })),
  });
  return (
    <div ref={ref} className="chart-box">
      <svg width={width} height={height} className={`years ${hovered ? "over" : ""}`} role="group" aria-label="Sources by year and match"
        onPointerMove={onMove} onPointerLeave={() => setOver(null)}
        onClick={(e) => { const c = pick(e); if (c) onSelect(c); }}>
        {axis.columns.map((col, i) => {
          const n = items.filter((it) => inSpan({ from: it.c.year, to: it.c.year }, col.value)).length;
          const on = inSpan(col, selected);
          const toggle = () => onYears(selected === col.value ? null : col.value);
          const x = LEFT + i * colW;
          return (
            <g key={col.value} className={`year-col ${on ? "on" : ""}`} role="button" tabIndex={0} aria-pressed={on}
              aria-label={`${facetLabel("years", col.value)}: ${n} source${n === 1 ? "" : "s"}`}
              onClick={(e) => { if (!pick({ currentTarget: e.currentTarget.ownerSVGElement, clientX: e.clientX, clientY: e.clientY, nativeEvent: e.nativeEvent })) toggle(); }}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } }}>
              <rect x={x} y="0" width={colW} height={height} />
              <line x1={x} x2={x} y1="0" y2={base + 5} />
              <text x={axis.step === 1 ? x + colW / 2 : x} y={base + 20}>{col.from}</text>
              {n > 0 && <text x={x + colW / 2} y={height - 5} className="n">{n}</text>}
            </g>
          );
        })}
        <line x1={LEFT} x2={width} y1={base} y2={base} className="year-base" />
        <text x="0" y={top + 4} className="axis">Strong</text>
        <text x="0" y={base - 6} className="axis">Weak</text>
        <text x="0" y={height - 5} className="axis">Sources</text>
        {[...items].reverse().map(({ c, px, py }) => (
          <ChartDot key={c.doc_id} x={px} y={py} r={r} color={colorFor(c)} square={c.doc_type === "statute"} pressed={selectedId === c.doc_id}
            className={`${selectedId === c.doc_id ? "on" : ""} ${hovered?.c === c ? "near" : ""}`} label={`${c.case_name || c.citation}, ${c.year}`}
            onFocus={() => setOver(c.doc_id)} onBlur={() => setOver(null)} onPick={() => onSelect(c)} />
        ))}
        {labels.map((l) => <text key={l.id} x={l.tx} y={l.y + 5} textAnchor={l.anchor} className="map-name">{l.text}</text>)}
      </svg>
      {hovered && (
        <ChartTip x={hovered.px} y={hovered.py} width={width} height={height}>
          <CaseTip c={hovered.c} color={colorFor(hovered.c)}>{relevanceText(hovered.c)}</CaseTip>
        </ChartTip>
      )}
    </div>
  );
}

// The closest place to (x, y) that no other dot covers, inside the dot's own column.
function freeSpot(placed, x, y, { r, x0, x1, y0, y1 }) {
  const step = r + 2;
  const bound = (v, lo, hi) => (lo > hi ? (lo + hi) / 2 : Math.min(Math.max(v, lo), hi));
  const spots = [];
  for (let i = -6; i <= 6; i += 1) {
    for (let j = -6; j <= 6; j += 1) {
      const [px, py] = [bound(x + i * step, x0, x1), bound(y + j * step, y0, y1)];
      spots.push({ px, py, far: Math.hypot(px - x, py - y) });
    }
  }
  spots.sort((a, b) => a.far - b.far);
  return spots.find((s) => placed.every((p) => Math.hypot(p.px - s.px, p.py - s.py) > 2 * r + 1)) || spots[0];
}
