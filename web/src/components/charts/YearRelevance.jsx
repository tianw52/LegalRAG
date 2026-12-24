// P7: relevance over time.  A scatter, one dot per case: year across, relevance (best
// passage score, 0–1) up; dashed lines are the question's strong and related thresholds;
// weak cases are faded.  Dot colour follows "Colour by".
//
// Clicking a dot selects it.  Dragging across the plot selects a span of years and calls
// onYears("1990-2005") (a shared filter); the parent clears it.
import { useRef, useState } from "react";
import { courtOrPlace } from "../../lib/cases.js";
import ChartDot from "./ChartDot.jsx";
import ChartTip, { CaseTip, relevanceText } from "./ChartTip.jsx";
import useDots from "./useDots.js";
import useWidth from "./useWidth.js";

const H = 280;
const M = { left: 40, right: 16, top: 14, bottom: 34 };
const R = 6;

export default function YearRelevance({ cases, bands, selectedId, colorFor, onSelect, onYears }) {
  const [ref, W] = useWidth(720);
  const [drag, setDrag] = useState(null); // {from, to} in px while dragging
  const moved = useRef(false);

  const years = cases.map((c) => c.year);
  const y0 = Math.min(...years) - 1;
  const y1 = Math.max(...years) + 1;
  const plotW = W - M.left - M.right;
  const x = (yr) => M.left + ((yr - y0) / Math.max(1, y1 - y0)) * plotW;
  const yearAt = (px) => y0 + ((px - M.left) / plotW) * (y1 - y0);
  const y = (v) => M.top + (1 - (v || 0)) * (H - M.top - M.bottom);
  const { hovered, setOver, onMove, pick } = useDots(cases.map((c) => ({ c, px: x(c.year), py: y(c.relevance) })), R);
  const span = y1 - y0;
  const step = span > 60 ? 20 : span > 30 ? 10 : span > 12 ? 5 : span > 5 ? 2 : 1;
  const ticks = [];
  for (let t = Math.ceil(y0 / step) * step; t <= y1; t += step) ticks.push(t);

  const localX = (e) => e.clientX - e.currentTarget.getBoundingClientRect().left;
  function down(e) {
    if (e.button !== 0) return;
    moved.current = false;
    const px = localX(e);
    setDrag({ from: px, to: px });
    e.currentTarget.setPointerCapture?.(e.pointerId);
  }
  function move(e) {
    if (!drag) {
      onMove(e);
      return;
    }
    const px = localX(e);
    if (Math.abs(px - drag.from) > 6) {
      moved.current = true;
      setOver(null);
    }
    setDrag({ ...drag, to: px });
  }
  function up() {
    if (drag && moved.current) {
      const a = Math.ceil(yearAt(Math.min(drag.from, drag.to)));
      const b = Math.floor(yearAt(Math.max(drag.from, drag.to)));
      if (b >= a) onYears(`${a}-${b}`);
    }
    setDrag(null);
  }
  const toggle = (c) => onSelect(c.doc_id === selectedId ? null : c);
  function click(e) {
    const c = moved.current ? null : pick(e);
    if (c) toggle(c);
  }

  return (
    <div ref={ref} className="chart-box">
      <svg width={W} height={H} role="group" className={`year-relevance ${hovered ? "over" : ""}`}
        aria-label={`Relevance of ${cases.length} cases by year, ${Math.min(...years)} to ${Math.max(...years)}`}
        onPointerDown={down} onPointerMove={move} onPointerUp={up} onClick={click}
        onPointerLeave={() => {
          setDrag(null);
          setOver(null);
        }}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={M.left} x2={W - M.right} y1={y(v)} y2={y(v)} className="grid-line" />
            <text x={M.left - 8} y={y(v) + 4} textAnchor="end" className="axis-text">{v.toFixed(1)}</text>
          </g>
        ))}
        <line x1={M.left} x2={W - M.right} y1={H - M.bottom} y2={H - M.bottom} className="axis-line" />
        {ticks.map((t) => (
          <text key={t} x={x(t)} y={H - M.bottom + 20} textAnchor="middle" className="axis-text">{t}</text>
        ))}
        {bands && ["strong", "related"].map((b) => (
          <g key={b}>
            <line x1={M.left} x2={W - M.right} y1={y(bands[b])} y2={y(bands[b])} className="band-line" />
            <text x={W - M.right} y={y(bands[b]) - 5} textAnchor="end" className="axis-text">
              {b} from {bands[b].toFixed(2)}
            </text>
          </g>
        ))}
        {drag && moved.current && (
          <rect x={Math.min(drag.from, drag.to)} width={Math.abs(drag.to - drag.from)} y={M.top}
            height={H - M.top - M.bottom} className="brush" />
        )}
        {cases.map((c) => {
          const on = c.doc_id === selectedId;
          const label = `${[c.case_name || c.citation, courtOrPlace(c), c.year].filter(Boolean).join(", ")}: relevance ${c.relevance != null ? c.relevance.toFixed(2) : "n/a"}`;
          return (
            <ChartDot key={c.doc_id} x={x(c.year)} y={y(c.relevance)} r={R} color={colorFor(c)} label={label} pressed={on}
              className={`${c.band === "weak" ? "weak" : ""} ${on ? "on" : ""} ${hovered?.c === c ? "near" : ""}`}
              onFocus={() => setOver(c.doc_id)} onBlur={() => setOver(null)} onPick={() => toggle(c)} />
          );
        })}
      </svg>
      {hovered && (
        <ChartTip key={hovered.c.doc_id} x={hovered.px} y={hovered.py} width={W} height={H}>
          <CaseTip c={hovered.c} color={colorFor(hovered.c)}>{relevanceText(hovered.c)}</CaseTip>
        </ChartTip>
      )}
    </div>
  );
}
