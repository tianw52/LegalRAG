import { useEffect, useMemo, useRef, useState } from "react";
import { MAP_HEIGHT, MAP_WIDTH } from "../../lib/canadaMap.js";
import { facetLabel, standsIn } from "../../lib/cases.js";
import { GROUP_COLOR, jurisdictionGroup, placeName } from "../../lib/jurisdiction.js";
import { fitBox, panBox, zoomBox } from "../../lib/mapBox.js";
import { fitLevels, levelAt, openPlace, periodsOf, WHOLE } from "../../lib/placeDots.js";
import { useMapView } from "../../lib/useMapView.js";
import MapZoom from "../map/MapZoom.jsx";
import ChartTip, { CaseTip, relevanceText } from "./ChartTip.jsx";
import PlaceMap, { AT, placeBubbles } from "./PlaceMap.jsx";
import useWidth from "./useWidth.js";

const FULL = { x: 0, y: 0, w: MAP_WIDTH, h: MAP_HEIGHT + 26 }; // room for the federal bubble when the map is small
const STEP = 1.5;
const DRAG = 4; // px before a press is a drag
const NAMES = 3;
const OFF_MAP = ["federal", "unknown"];
const NAME_ROOM = 26; // the name over the opened federal sources

// The Case Hub's map: PlaceMap that you can drag and zoom.  A province or a bubble filters, and
// says on hover which sources are there.  Bubbles keep their size on screen at every zoom.
// Closer in, a bubble opens into its years and then into its sources (lib/placeDots.js): a
// period filters to that jurisdiction and those years, a dot selects its source.
//   wheel  a plain wheel zooms too (the enlarged map); otherwise it scrolls the page and
//          only Ctrl + wheel or a pinch zooms
export default function JurisdictionMap({ cases, all, province, selected, onPick, height, wheel: plainWheel = false,
  filter, setFilter, colorFor, selectedId, onSelect }) {
  const [ref, W, H] = useWidth(560, 330);
  const view = useMapView(FULL);
  const [over, setOver] = useState(null); // {place, value?, mark?}
  const [dragging, setDragging] = useState(false);
  const fingers = useRef(new Map());
  const press = useRef(null); // {x, y, dragged}
  const fit = fitBox(view.view, W, H);
  const zoom = Math.min((plainWheel ? 1.25 : 0.96) / fit.scale, 2);

  const bubbles = placeBubbles(all, province, zoom);
  const periods = useMemo(() => {
    const by = {};
    for (const c of all) (by[AT[standsIn(c)] ? standsIn(c) : "unknown"] ||= []).push(c);
    return Object.fromEntries(Object.entries(by).map(([place, list]) => [place, periodsOf(list, all)]));
  }, [all]);
  const groupOf = (c) => jurisdictionGroup(c.jurisdiction, province);
  const placed = (place, level) => openPlace({ ...fit.toScreen(...AT[place]), periods: periods[place], level, groupOf });
  const levels = fitLevels(Object.keys(periods), levelAt(FULL.w / view.view.w), (place, level) => {
    if (level !== WHOLE) {
      const { box } = placed(place, level);
      return place === "federal" ? { ...box, t: box.t - NAME_ROOM } : box;
    }
    const here = bubbles.filter((b) => b.place === place).map((b) => ({ ...fit.toScreen(b.x, b.y), r: b.r * fit.scale }));
    return {
      l: Math.min(...here.map((b) => b.x - b.r)), r: Math.max(...here.map((b) => b.x + b.r)),
      t: Math.min(...here.map((b) => b.y - b.r)), b: Math.max(...here.map((b) => b.y + b.r)),
    };
  });
  const opened = new Map(Object.entries(levels).filter(([, level]) => level !== WHOLE).map(([place, level]) => [place, { level, ...placed(place, level) }]));
  const kept = new Set(cases.map((c) => c.doc_id));

  const local = (x, y) => {
    const box = ref.current.getBoundingClientRect();
    return fitBox(view.latest(), W, H).toMap(x - box.left, y - box.top);
  };
  const drag = (dx, dy) => view.set((b) => {
    const { scale } = fitBox(b, W, H);
    return panBox(b, -dx / scale, -dy / scale, FULL);
  });
  // The buttons zoom toward the province with the most sources on screen (off the map only when
  // no province is), and bring it nearer to the middle
  const step = (k) => view.glide((b) => {
    const main = bubbles.filter((m) => m.x >= b.x && m.x <= b.x + b.w && m.y >= b.y && m.y <= b.y + b.h)
      .sort((m, n) => OFF_MAP.includes(m.place) - OFF_MAP.includes(n.place) || n.n - m.n)[0];
    if (k > 1 || !main) return zoomBox(b, k, FULL);
    const at = { x: AT[main.place][0], y: AT[main.place][1] };
    const next = zoomBox(b, k, FULL, at);
    return panBox(next, (at.x - next.x - next.w / 2) / 2, (at.y - next.y - next.h / 2) / 2, FULL);
  });

  const spread = () => {
    const [a, b] = [...fingers.current.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, gap: Math.hypot(a.x - b.x, a.y - b.y) || 1 };
  };
  const startDrag = (e) => {
    press.current.dragged = true;
    e.currentTarget.setPointerCapture(e.pointerId); // not before: a captured press never clicks the bubble
    setDragging(true);
    setOver(null);
  };
  function down(e) {
    if (e.button) return;
    fingers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    press.current = { x: e.clientX, y: e.clientY, dragged: false };
    if (fingers.current.size > 1) startDrag(e);
  }
  function move(e) {
    const last = fingers.current.get(e.pointerId);
    if (!last) return;
    const before = fingers.current.size === 2 && spread();
    const now = { x: e.clientX, y: e.clientY };
    if (!press.current.dragged) {
      if (Math.hypot(now.x - press.current.x, now.y - press.current.y) < DRAG) return;
      startDrag(e);
    }
    fingers.current.set(e.pointerId, now);
    if (before) {
      const after = spread();
      drag(after.x - before.x, after.y - before.y);
      const at = local(after.x, after.y);
      view.set((b) => zoomBox(b, before.gap / after.gap, FULL, at));
    } else drag(now.x - last.x, now.y - last.y);
  }
  function up(e) {
    fingers.current.delete(e.pointerId);
    if (fingers.current.size) return;
    setDragging(false);
    setTimeout(() => { press.current = null; }); // after the click that ends a drag
  }
  // A press that leaves before it is a drag has no capture, so its release is not heard here
  function leave(e) {
    setOver(null);
    if (!press.current?.dragged) fingers.current.delete(e.pointerId);
  }
  function key(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const way = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (way && e.target === e.currentTarget) view.set((b) => panBox(b, way[0] * 0.15 * b.w, way[1] * 0.15 * b.h, FULL));
    else if (e.key === "+" || e.key === "=") step(1 / STEP);
    else if (e.key === "-") step(STEP);
    else return;
    e.preventDefault();
  }
  const onWheel = useRef(null);
  onWheel.current = (e) => {
    if (!plainWheel && !e.ctrlKey && !e.metaKey) return;
    const by = e.deltaY * (e.deltaMode ? 16 : 1) * (e.ctrlKey ? 0.01 : 0.002);
    const now = view.latest();
    const next = zoomBox(now, Math.exp(Math.min(Math.max(by, -0.3), 0.3)), FULL, local(e.clientX, e.clientY));
    if (next.w === now.w && !e.ctrlKey) return; // as far as it goes: the page scrolls
    e.preventDefault();
    view.set(() => next);
  };
  useEffect(() => { // React's own wheel listener cannot stop the page from scrolling
    const node = ref.current;
    const listen = (e) => onWheel.current(e);
    node.addEventListener("wheel", listen, { passive: false });
    return () => node.removeEventListener("wheel", listen);
  }, [ref]);

  const there = over && !opened.has(over.place) ? bubbles.filter((b) => (over.value ? b.value === over.value : b.place === over.place)) : [];
  const spot = over && !opened.has(over.place) && (there.length === 1 ? there[0] : { x: AT[over.place][0], y: AT[over.place][1] });
  // The mark under the pointer, found again after the map moved
  const mark = over?.mark && opened.get(over.place)?.rows.flatMap((r) => r.marks.map((m) => ({ ...m, row: r }))).find((m) => markId(m, m.row) === over.mark);
  const tip = mark || (spot && fit.toScreen(spot.x, spot.y));
  const reach = mark ? mark.r : (there[0]?.r || 0) * fit.scale;
  const origin = fit.toMap(0, 0);

  return (
    <div ref={ref} className={`chart-box jur-map ${dragging ? "dragging" : ""} ${plainWheel ? "large" : ""}`} style={{ height }}>
      <PlaceMap cases={cases} all={all} province={province} selected={selected} onPick={onPick} zoom={zoom} box={view.view}
        onOver={(next) => !press.current?.dragged && setOver(next)} over={over}
        tabIndex={0} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onPointerLeave={leave} onKeyDown={key}
        onClickCapture={(e) => press.current?.dragged && e.stopPropagation()} opened={opened}>
        <g transform={`translate(${origin.x} ${origin.y}) scale(${1 / fit.scale})`}>
          {[...opened].filter(([, o]) => o.box.r > 0 && o.box.l < W && o.box.b > 0 && o.box.t < H).map(([place, o]) => (
            <OpenPlace key={`${place}-${o.level}`} {...{ place, rows: o.rows, box: o.box, kept, colorFor, selectedId, onSelect, filter, setFilter }}
              onOver={(next) => !press.current?.dragged && setOver(next)} />
          ))}
        </g>
      </PlaceMap>
      {tip && tip.x >= 0 && tip.x <= W && tip.y >= 0 && tip.y <= H && (
        <ChartTip key={over.mark || over.value || over.place} x={tip.x} y={tip.y + reach} top={tip.y - reach} width={W} height={H}>
          {!mark ? <PlaceTip place={over.place} bubbles={there} cases={cases} province={province} />
            : mark.c ? <CaseTip c={mark.c} color={colorFor(mark.c)}>{relevanceText(mark.c)}</CaseTip>
              : <PeriodTip mark={mark} place={over.place} cases={mark.cases.filter((c) => kept.has(c.doc_id))} />}
        </ChartTip>
      )}
      <MapZoom onIn={() => step(1 / STEP)} onOut={() => step(STEP)} onReset={() => view.goHome()} />
    </div>
  );
}

const markId = (m, row) => (m.c ? m.c.doc_id : `${m.group}|${row.label}`);

// One jurisdiction opened into its years or its sources
function OpenPlace({ place, rows, box, kept, colorFor, selectedId, onSelect, filter, setFilter, onOver }) {
  const react = (id, label, act, on) => ({
    role: "button", tabIndex: 0, "aria-pressed": on, "aria-label": label, onClick: act,
    onKeyDown: (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      act();
    },
    onPointerEnter: (e) => e.pointerType !== "touch" && onOver({ place, mark: id }),
    onPointerLeave: () => onOver(null),
    onFocus: (e) => e.currentTarget.matches(":focus-visible") && onOver({ place, mark: id }),
    onBlur: () => onOver(null),
  });
  return (
    <g className="open-place" role="group" aria-label={`${placeTitle(place)}, by year`}>
      {place === "federal" && <text x={box.l} y={box.t - 8} className="open-name">Federal, no single province</text>}
      {rows.map((row) => (
        <g key={row.label}>
          <text x={row.x} y={row.y} className="open-label">{row.label}</text>
          {row.marks.map((m) => {
            const id = markId(m, row);
            if (m.c) {
              const { c } = m;
              const inside = kept.has(c.doc_id);
              const on = selectedId === c.doc_id;
              return (
                <g key={id} className={`bubble dot-one ${on ? "on" : ""} ${inside ? "" : "none"}`}
                  {...(inside && react(id, `${c.case_name || c.citation}${c.year ? `, ${c.year}` : ""}`, () => onSelect(c), on))}>
                  {c.doc_type === "statute" ? <rect x={m.x - m.r} y={m.y - m.r} width={2 * m.r} height={2 * m.r} fill={colorFor(c)} />
                    : <circle cx={m.x} cy={m.y} r={m.r} fill={colorFor(c)} />}
                </g>
              );
            }
            const n = m.cases.filter((c) => kept.has(c.doc_id)).length;
            const value = `${m.group}|${place}`;
            const on = filter.place === value && filter.years === row.value && row.value != null;
            const pick = () => setFilter({ ...filter, place: on ? null : value, years: on ? null : row.value });
            return (
              <g key={id} className={`bubble ${on ? "on" : ""} ${n ? "" : "none"}`}
                {...react(id, `${facetLabel("place", value)}, ${row.label}: ${n} source${n === 1 ? "" : "s"}`, pick, on)}>
                <circle cx={m.x} cy={m.y} r={m.r} fill={GROUP_COLOR[m.group]} />
                <text x={m.x} y={m.y} className="n" fontSize="16">{n}</text>
              </g>
            );
          })}
        </g>
      ))}
    </g>
  );
}

const placeTitle = (place) => (place === "federal" ? "Federal" : placeName(place) || "Place not known");

function PeriodTip({ mark, place, cases }) {
  return (
    <>
      <span className="chart-tip-own">
        <i style={{ background: GROUP_COLOR[mark.group] }} />
        <span><b>{facetLabel("place", `${mark.group}|${place}`)}, {mark.row.label}</b> {cases.length} source{cases.length === 1 ? "" : "s"}</span>
      </span>
      {cases.slice(0, NAMES).map((c) => <span key={c.doc_id}>{[c.case_name || c.citation, c.year].filter(Boolean).join(", ")}</span>)}
      {cases.length > NAMES && <span>and {cases.length - NAMES} more</span>}
    </>
  );
}

function PlaceTip({ place, bubbles, cases, province }) {
  if (!bubbles.length) return <><b>{placeName(place)}</b><span>No sources</span></>;
  const at = (b) => cases.filter((c) => standsIn(c) === b.place && jurisdictionGroup(c.jurisdiction, province) === b.group);
  const here = bubbles.flatMap(at);
  return (
    <>
      {bubbles.map((b) => {
        const n = at(b).length;
        return (
          <span key={b.value} className="chart-tip-own">
            <i style={{ background: GROUP_COLOR[b.group] }} />
            <span><b>{facetLabel("place", b.value)}</b> {n} source{n === 1 ? "" : "s"}</span>
          </span>
        );
      })}
      {here.slice(0, NAMES).map((c) => <span key={c.doc_id}>{c.case_name || c.citation}</span>)}
      {here.length > NAMES && <span>and {here.length - NAMES} more</span>}
    </>
  );
}
