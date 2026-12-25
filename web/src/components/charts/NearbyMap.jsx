import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { cardAbove, cardLeft, centreOn, inView, panView, placeLabels, shortName, zoomView } from "../../lib/nearby.js";
import { courtOrPlace } from "../../lib/cases.js";
import MapZoom from "../map/MapZoom.jsx";
import ChartDot from "./ChartDot.jsx";
import ChartTip, { TIP_GAP, beside, onScreen } from "./ChartTip.jsx";
import { pickAt } from "./useDots.js";
import useWidth from "./useWidth.js";

const R = 7;
const DRAG = 4; // px before a press becomes a drag
const NAME_ALL = 30; // zoomed in this far, the other documents get names too
const ZOOM = 1.5;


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

function Card({ x, y, width, height, onClose, children }) {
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
      style={{ ...cardLeft(x, width), ...beside(above, y, height) }}>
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

// map: lib/useMapView.js.  Drag to move, wheel or pinch to zoom, buttons, or the keyboard.
export default function NearbyMap({ mine, off, rest, landmarks, question, map, named: nameMine, showOthers, colorFor, selectedId, onSelect, card }) {
  const [ref, W, H] = useWidth(720, 540);
  const svgRef = useRef(null);
  const fingers = useRef(new Map());
  const press = useRef(null); // {x, y, dragged}
  const [dragging, setDragging] = useState(false);
  const v = map.view;
  const [sx, sy] = useMemo(() => [
    (x) => ((x - v.x0) / (v.x1 - v.x0)) * W,
    (y) => (1 - (y - v.y0) / (v.y1 - v.y0)) * H,
  ], [v, W, H]);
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
    (landmarks || []).filter((l) => inView(l, v)).map((l) => ({ ...l, x: sx(l.x), y: sy(l.y), text: l.label })),
    { width: W, charW: 7, centred: true, taken: [...qBoxes, ...dots] });
  const named = nameMine || !showOthers || map.moved ? mine.filter((c) => inView(c, v)) : mine.filter((c) => c.doc_id === selectedId);
  const names = placeLabels(named.map((c) => ({ x: sx(c.x), y: sy(c.y), text: shortName(c), id: c.doc_id })),
    { width: W, taken: [...qBoxes, ...areas.map((l) => l.box), ...dots] });

  const otherNames = others.length > NAME_ALL ? [] : placeLabels(
    others.map((c) => ({ x: sx(c.x) - 3, y: sy(c.y), text: shortName(c), id: c.doc_id })),
    { width: W, taken: [...qBoxes, ...areas.map((l) => l.box), ...names.map((l) => l.box), ...dots] });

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
    if (e.pointerType === "touch" || press.current) return;
    const dot = pickAt(e, groups);
    const box = e.currentTarget.getBoundingClientRect();
    const [x, y] = [e.clientX - box.left, e.clientY - box.top];
    setOver(dot ? dot.c.doc_id
      : areas.find(({ box: b }) => x >= b.l && x <= b.r && y >= b.t && y <= b.b)?.label ?? null);
  }
  // Pointer position as a point of the collection
  const pointAt = (x, y) => {
    const now = map.latest();
    const box = svgRef.current.getBoundingClientRect();
    return { x: now.x0 + ((x - box.left) / box.width) * (now.x1 - now.x0), y: now.y1 - ((y - box.top) / box.height) * (now.y1 - now.y0) };
  };
  const drag = (dx, dy) => map.set((now) => panView(now, (-dx / W) * (now.x1 - now.x0), (dy / H) * (now.y1 - now.y0)));
  const spread = () => {
    const [a, b] = [...fingers.current.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, gap: Math.hypot(a.x - b.x, a.y - b.y) || 1 };
  };
  function down(e) {
    if (e.button) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    fingers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    press.current = { x: e.clientX, y: e.clientY, dragged: fingers.current.size > 1 };
  }
  function slide(e) {
    if (!fingers.current.has(e.pointerId)) return move(e);
    const before = fingers.current.size === 2 && spread();
    const last = fingers.current.get(e.pointerId);
    fingers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (before) {
      const after = spread();
      drag(after.x - before.x, after.y - before.y);
      const at = pointAt(after.x, after.y);
      map.set((now) => zoomView(now, before.gap / after.gap, at));
      return undefined;
    }
    if (!press.current.dragged) {
      if (Math.hypot(e.clientX - press.current.x, e.clientY - press.current.y) < DRAG) return undefined;
      press.current.dragged = true;
      setDragging(true);
      setOver(null);
      drag(e.clientX - press.current.x, e.clientY - press.current.y);
      return undefined;
    }
    drag(e.clientX - last.x, e.clientY - last.y);
    return undefined;
  }
  function up(e) {
    fingers.current.delete(e.pointerId);
    if (fingers.current.size) return;
    setDragging(false);
    setTimeout(() => { press.current = null; }); // after the click that ends a drag
  }
  const step = (k) => map.glide((now) => zoomView(now, k, selected && inView(selected.c, now) ? selected.c : undefined)); // toward the open case
  function key(e) {
    const way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (way && e.target === e.currentTarget) map.set((now) => panView(now, way[0] * 0.15 * (now.x1 - now.x0), way[1] * 0.15 * (now.y1 - now.y0)));
    else if (e.key === "+" || e.key === "=") step(1 / ZOOM);
    else if (e.key === "-") step(ZOOM);
    else return;
    e.preventDefault();
  }
  const wheel = useRef(null);
  wheel.current = (e) => {
    const by = e.deltaY * (e.deltaMode ? 16 : 1) * (e.ctrlKey ? 0.01 : 0.002);
    const now = map.latest();
    const next = zoomView(now, Math.exp(Math.min(Math.max(by, -0.3), 0.3)), pointAt(e.clientX, e.clientY));
    if (Math.abs(next.x1 - next.x0 - now.x1 + now.x0) < 1e-6 && !e.ctrlKey) return; // as far as it goes: the page scrolls
    e.preventDefault();
    map.set(() => next);
  };
  useEffect(() => { // React's own wheel listener cannot stop the page from scrolling
    const svg = svgRef.current;
    const listen = (e) => wheel.current(e);
    svg.addEventListener("wheel", listen, { passive: false });
    return () => svg.removeEventListener("wheel", listen);
  }, []);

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
      <svg ref={svgRef} width={W} height={H} role="group" tabIndex={0} className={`nearby-map ${hovered ? "over" : ""} ${dragging ? "dragging" : ""}`}
        onPointerDown={down} onPointerMove={slide} onPointerUp={up} onPointerCancel={up} onPointerLeave={() => setOver(null)}
        onClick={(e) => !press.current?.dragged && toggle(pickAt(e, groups)?.c)} onKeyDown={key}
        aria-label={`Map of the collection with ${mine.length} of your sources highlighted. Arrow keys move it, plus and minus zoom.`}>
        <Collection points={others} sx={sx} sy={sy} selectedId={selectedId} />
        {hovered?.kind === "rest" && <Other p={hovered.c} x={hovered.px} y={hovered.py} r={5} on />}
        {leftOut.map((c) => (
          <circle key={c.doc_id} cx={sx(c.x)} cy={sy(c.y)} r={R - 2} className={`map-off ${c.doc_id === over ? "on" : ""}`} />
        ))}
        {areas.map((l) => (
          <text key={l.label} x={l.tx} y={l.y + 4} textAnchor={l.anchor} className="map-area main">{l.text}</text>
        ))}
        {[...mine].reverse().map((c) => {
          const on = c.doc_id === selectedId;
          const label = [c.case_name || c.citation, courtOrPlace(c), c.year, c.relevance != null && `relevance ${c.relevance.toFixed(2)}`].filter(Boolean).join(", ");
          return (
            <ChartDot key={c.doc_id} x={sx(c.x)} y={sy(c.y)} r={R} color={colorFor(c)} square={c.doc_type === "statute"} label={label} pressed={on}
              className={`${c.band === "weak" ? "weak" : ""} ${on ? "on" : ""} ${c.doc_id === over ? "near" : ""}`}
              onFocus={() => { setOver(c.doc_id); if (!inView(c, v)) map.glide((now) => centreOn(now, c)); }} onBlur={() => setOver(null)} onPick={() => toggle(c)} />
          );
        })}
        {otherNames.map((l) => <text key={l.id} x={l.tx} y={l.y + 4} textAnchor={l.anchor} className="map-area">{l.text}</text>)}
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
        {selected && inView(selected.c, v) && (
          <Card key={selectedId} x={selected.px} y={selected.py} width={W} height={H} onClose={close}>{card(selected.c)}</Card>
        )}
      </div>
      <MapZoom onIn={() => step(1 / ZOOM)} onOut={() => step(ZOOM)} onReset={() => map.goHome()} />
    </div>
  );
}
