// P1: length of each decision.  One dot per case on a log scale of words (300 to
// 100k), dots that would overlap stacked upward; a dashed tick marks the median.
// Not a histogram: 8 to 27 cases per question is too few for bins.
// Clicking a dot (or Enter on it) opens the case.
import { LENGTH_TICKS, lengthPos, shortCount } from "../../lib/profile.js";
import useWidth from "./useWidth.js";

const R = 5; // dot radius (10px marker)
const GAP = 2 * R + 2; // closest two dots can sit on one level
const PAD = 16;

export default function LengthStrip({ cases, median, colorFor, onOpen }) {
  const [ref, W] = useWidth();
  const x = (words) => PAD + lengthPos(words) * (W - 2 * PAD);
  const placed = [];
  for (const c of cases) { // shortest first, so stacks grow left to right
    const cx = x(c.card.word_count);
    let level = 0;
    while (placed.some((p) => p.level === level && Math.abs(p.cx - cx) < GAP)) level += 1;
    placed.push({ c, cx, level });
  }
  const levels = Math.max(1, ...placed.map((p) => p.level + 1));
  const base = 22 + levels * GAP; // dot centre of level 0
  const H = base + 40;
  return (
    <div ref={ref} className="chart-box">
      <svg width={W} height={H} role="img" aria-label={`Length of ${cases.length} cases in words, log scale${median ? `, median ${median.toLocaleString()}` : ""}`}>
        <line x1={PAD} x2={W - PAD} y1={base + R + 4} y2={base + R + 4} className="axis-line" />
        {LENGTH_TICKS.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={base + R + 4} y2={base + R + 8} className="axis-line" />
            <text x={x(t)} y={base + R + 22} textAnchor="middle" className="axis-text">{shortCount(t)}</text>
          </g>
        ))}
        <text x={W - PAD} y={base + R + 36} textAnchor="end" className="axis-text">words</text>
        {median != null && (
          <g>
            <line x1={x(median)} x2={x(median)} y1={10} y2={base + R + 4} className="median-line" />
            <text x={x(median) + 6} y={14} className="axis-text">median {median.toLocaleString()}</text>
          </g>
        )}
        {placed.map(({ c, cx, level }) => {
          const name = c.case_name || c.citation;
          const label = `${name}, ${c.year || "no year"}: ${c.card.word_count.toLocaleString()} words`;
          return (
            <g key={c.doc_id} className="chart-dot" role="button" tabIndex={0} aria-label={`${label}. Open`}
              onClick={() => onOpen(c)} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onOpen(c)}>
              <title>{label}</title>
              <circle cx={cx} cy={base - level * GAP} r={R + 5} className="hit" />
              <circle cx={cx} cy={base - level * GAP} r={R} fill={colorFor(c)} className="mark" />
            </g>
          );
        })}
      </svg>
    </div>
  );
}
