import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { cardAbove, cardLeft, inView, placeLabels, shortName, viewBox } from "../../lib/nearby.js";
import { courtOrPlace } from "../../lib/cases.js";
import ChartDot from "./ChartDot.jsx";
import ChartTip, { TIP_GAP, beside, onScreen } from "./ChartTip.jsx";
import { pickAt } from "./useDots.js";
import useWidth from "./useWidth.js";

const H = 540;
const R = 7;

// A document that is not one of the sources: circle = case, square = law.
function Other({ p, x, y, r, on }) {
  const className = `map-other ${on ? "on" : ""}`;
  return p.doc_type === "statute" ? <rect x={x - r} y={y - r} width={2 * r} height={2 * r} className={className} />
    : <circle cx={x} cy={y} r={r} className={className} />;
}

const Collection = memo(function Collection({ points, sx, sy, selectedId }) {
  return points.map((p) => (
    <Other key={p.doc_id} p={p} x={sx(p.x)} y={sy(p.y)} r={p.doc_id === selectedId ? 5 : 3} on={p.doc_id === selectedId} />
  ));
});

function Card({ x, y, width, onClose, children }) {
  const ref = useRef(null);
  const [above, setAbove] = useState(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (above !== null) {
      el.scrollIntoView({ block: "nearest" });
      return;
    }
    setAbove(cardAbove(onScreen(el, y), el.offsetHeight + TIP_GAP, window.innerHeight));
  }, [above]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div ref={ref} className="map-card"
      style={{ ...cardLeft(x, width), ...beside(above, y, H) }}>
      <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>×</button>
      {children}
    </div>
  );
}

function DotTip({ doc, kind, color }) {
  return (
    <>
      <b>{doc.case_name || doc.citation}</b>
      <span>{[courtOrPlace(doc), doc.year].filter(Boolean).join(", ")}</span>
      {kind === "rest" && <span>Not among your sources</span>}
      {kind === "off" && <span>Your source, left out by the filters</span>}
      {kind === "mine" && (
        <span className="chart-tip-own">
          <i style={{ background: color }} />
          Your source{doc.relevance != null && `, relevance ${doc.relevance.toFixed(2)}`}{doc.band === "weak" && ", weak match"}
        </span>
      )}
    </>
  );
}

export default function NearbyMap({ mine, off, rest, landmarks, question, show, showOthers, colorFor, selectedId, onSelect, card }) {
  const [ref, W] = useWidth(720);
  const v = useMemo(() => viewBox(show, mine, question), [show, mine, question]);
  const [sx, sy] = useMemo(() => [
    (x) => ((x - v.x0) / (v.x1 - v.x0)) * W,
    (y) => (1 - (y - v.y0) / (v.y1 - v.y0)) * H,
  ], [v, W]);
  const [others, leftOut] = useMemo(
    () => (showOthers ? [rest, off].map((l) => l.filter((p) => inView(p, v))) : [[], []]), [showOthers, rest, off, v]);
  const [over, setOver] = useState(null);
  const groups = useMemo(() => {
    const at = (list) => list.map((c) => ({ c, px: sx(c.x), py: sy(c.y) }));
    return [
      { kind: "mine", r: R, reach: 6, items: at(mine) },
      { kind: "off", r: R - 2, reach: 6, items: at(leftOut) },
      { kind: "rest", r: 3, reach: 5, items: at(others) },
    ];
  }, [mine, leftOut, others, sx, sy]);

  const q = question && { x: sx(question.x), y: sy(question.y) };
  const dots = mine.map((c) => ({ l: sx(c.x) - R, r: sx(c.x) + R, t: sy(c.y) - R, b: sy(c.y) + R }));
  const qLabel = q ? placeLabels([{ ...q, x: q.x + 3, text: "Your question" }], { width: W, charW: 7.6 }) : [];
  const qBoxes = q ? [{ l: q.x - 10, r: q.x + 10, t: q.y - 10, b: q.y + 10 }, ...qLabel.map((l) => l.box)] : [];
  const areas = !showOthers ? [] : placeLabels(
    (landmarks || []).filter((l) => inView(l, v)).map((l) => ({ ...l, x: sx(l.x), y: sy(l.y), text: `Area: ${l.label}` })),
    { width: W, charW: 7, centred: true, taken: [...qBoxes, ...dots] });
  const named = show === "all" && showOthers ? mine.filter((c) => c.doc_id === selectedId) : mine;
  const names = placeLabels(named.map((c) => ({ x: sx(c.x), y: sy(c.y), text: shortName(c), id: c.doc_id })),
    { width: W, taken: [...qBoxes, ...areas.map((l) => l.box), ...dots] });

  const find = (id) => {
    for (const g of id ? groups : []) {
      const hit = g.items.find((i) => i.c.doc_id === id);
      if (hit) return { ...hit, kind: g.kind };
    }
    return null;
  };
  const selected = find(selectedId);
  const hovered = over !== selectedId ? find(over) : null;
  const area = areas.find((l) => l.label === over);
  const close = () => {
    ref.current.querySelector(".chart-dot.on")?.focus({ preventScroll: true });
    onSelect(null);
  };
  const toggle = (c) => onSelect(c && c.doc_id !== selectedId ? c : null);
  function move(e) {
    if (e.pointerType === "touch") return;
    const dot = pickAt(e, groups);
    const box = e.currentTarget.getBoundingClientRect();
    const [x, y] = [e.clientX - box.left, e.clientY - box.top];
    setOver(dot ? dot.c.doc_id
      : areas.find(({ box: b }) => x >= b.l && x <= b.r && y >= b.t && y <= b.b)?.label ?? null);
  }
  useEffect(() => {
    if (!selectedId && !over) return undefined;
    const escape = (e) => {
      if (e.key !== "Escape") return;
      if (selectedId) close();
      else setOver(null);
    };
    document.addEventListener("keydown", escape);
    return () => document.removeEventListener("keydown", escape);
  }, [selectedId, over]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div ref={ref} className="chart-box">
      <svg width={W} height={H} role="group" className={`nearby-map ${hovered ? "over" : ""}`}
        onPointerMove={move} onPointerLeave={() => setOver(null)} onClick={(e) => toggle(pickAt(e, groups)?.c)}
        aria-label={`Map of the collection with ${mine.length} of your sources highlighted`}>
        <Collection points={others} sx={sx} sy={sy} selectedId={selectedId} />
        {hovered?.kind === "rest" && <Other p={hovered.c} x={hovered.px} y={hovered.py} r={5} on />}
        {leftOut.map((c) => (
          <circle key={c.doc_id} cx={sx(c.x)} cy={sy(c.y)} r={R - 2} className={`map-off ${c.doc_id === over ? "on" : ""}`} />
        ))}
        {areas.map((l) => (
          <text key={l.label} x={l.tx} y={l.y + 4} textAnchor={l.anchor} className="map-area">{l.text}</text>
        ))}
        {[...mine].reverse().map((c) => {
          const on = c.doc_id === selectedId;
          const label = [c.case_name || c.citation, courtOrPlace(c), c.year, c.relevance != null && `relevance ${c.relevance.toFixed(2)}`].filter(Boolean).join(", ");
          return (
            <ChartDot key={c.doc_id} x={sx(c.x)} y={sy(c.y)} r={R} color={colorFor(c)} square={c.doc_type === "statute"} label={label} pressed={on}
              className={`${c.band === "weak" ? "weak" : ""} ${on ? "on" : ""} ${c.doc_id === over ? "near" : ""}`}
              onFocus={() => setOver(c.doc_id)} onBlur={() => setOver(null)} onPick={() => toggle(c)} />
          );
        })}
        {names.map((l) => <text key={l.id} x={l.tx} y={l.y + 4} textAnchor={l.anchor} className="map-name">{l.text}</text>)}
        {q && (
          <g className="map-question" aria-hidden="true">
            <path d={`M${q.x} ${q.y - 10}l10 10l-10 10l-10 -10z`} />
            {qLabel.map((l) => <text key="q" x={l.tx} y={l.y + 4} textAnchor={l.anchor}>{l.text}</text>)}
          </g>
        )}
      </svg>
      {hovered && (
        <ChartTip key={over} x={hovered.px} y={hovered.py} width={W} height={H}>
          <DotTip doc={hovered.c} kind={hovered.kind} color={colorFor(hovered.c)} />
        </ChartTip>
      )}
      {area && (
        <ChartTip key={over} x={(area.box.l + area.box.r) / 2} y={area.y} width={W} height={H}>
          <b>{area.label}</b>
          <span>{area.count} of the {area.of} documents in this area mention this law</span>
        </ChartTip>
      )}
      <div aria-live="polite">
        {selected && (
          <Card key={`${show} ${selectedId}`} x={selected.px} y={selected.py} width={W} onClose={close}>{card(selected.c)}</Card>
        )}
      </div>
    </div>
  );
}
