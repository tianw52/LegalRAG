import { useEffect, useMemo, useRef, useState } from "react";
import { layoutBeads } from "../../lib/beadMap.js";
import { LAKE_PATH, MAP_HEIGHT, MAP_WIDTH, PROVINCE_PATHS } from "../../lib/canadaMap.js";
import { inWhere } from "../../lib/where.js";
import FederalStrip from "./FederalStrip.jsx";

const LOCAL = "#E5482A";
const FEDERAL = "#2F4FD8";
const OFF = "#CBC9C0";

// The collection as beads on a map of Canada: Home (pick where to search) and the search
// progress (`found`: the ids of the sources so far).  `where` decides which beads are lit.
// Without WebGL the same beads are drawn flat.
export default function BeadMap({ points, where, found = null, onProvince, onFederal }) {
  const { beads, strip } = useMemo(() => layoutBeads(points), [points]);
  const drawRef = useRef(null);
  const namesRef = useRef(null);
  const scene = useRef(null);
  const [flat, setFlat] = useState(false);
  const [tip, setTip] = useState(null); // {doc, x, y, side}
  const latest = useRef(null);
  latest.current = { onProvince };

  const lit = (d) => (found ? found.has(d.doc_id) : inWhere(d, where));
  const look = (d) => {
    const on = lit(d);
    return { color: !on ? OFF : d.jurisdiction === "federal" ? FEDERAL : LOCAL, size: !on ? 0.72 : found ? 1.5 : 1 };
  };
  const hover = (doc, x, y) => setTip(doc && {
    doc, x, y, side: x > drawRef.current.parentElement.offsetWidth * 0.7 ? "end" : x < 150 ? "start" : "",
  });

  useEffect(() => {
    let live = true;
    import("./beadScene.js").then(({ mountBeads }) => {
      if (!live) return;
      scene.current = mountBeads(drawRef.current, namesRef.current, beads, {
        onHover: (i, x, y) => hover(i < 0 ? null : beads[i], x, y),
        onPick: (code) => latest.current.onProvince?.(code),
      });
      scene.current.show(where.province, look);
    }).catch(() => live && setFlat(true));
    return () => {
      live = false;
      scene.current?.dispose();
      scene.current = null;
    };
  }, [beads]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    scene.current?.show(where.province, look);
  }, [where, found]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="bead-map">
      <div className="bead-land">
        {flat ? (
          <FlatMap beads={beads} province={where.province} look={look} onProvince={onProvince} />
        ) : (
          <>
            <canvas ref={drawRef} tabIndex={0} role="application"
              aria-label="Map of Canada with one mark for each document. Arrow keys move it, plus and minus zoom." />
            <canvas ref={namesRef} aria-hidden="true" className="bead-names" />
          </>
        )}
        {tip && (
          <span role="status" className={`bead-tip ${tip.side}`} style={{ left: tip.x, top: tip.y - 16 }}>
            <b>{tip.doc.case_name || tip.doc.citation}</b>
            <span>{[tip.doc.doc_type === "statute" ? "Law" : tip.doc.court, tip.doc.year].filter(Boolean).join(", ")}</span>
          </span>
        )}
        {!flat && (
          <div className="bead-zoom">
            <button type="button" className="pill" aria-label="Zoom in" onClick={() => scene.current?.zoom(1 / 1.35)}>+</button>
            <button type="button" className="pill" aria-label="Zoom out" onClick={() => scene.current?.zoom(1.35)}>−</button>
            <button type="button" className="pill" onClick={() => scene.current?.reset()}>Reset</button>
          </div>
        )}
      </div>
      {strip.beads.length > 0 && (
        <FederalStrip strip={strip} look={look} included={where.federal} onToggle={onFederal} />
      )}
    </div>
  );
}

function FlatMap({ beads, province, look, onProvince }) {
  return (
    <svg viewBox={`-10 0 ${MAP_WIDTH + 20} ${MAP_HEIGHT}`} className="bead-flat" role="img" aria-label="Map of Canada with one mark for each document">
      {Object.entries(PROVINCE_PATHS).map(([code, d]) => (
        <path key={code} d={d} className={code === province ? "on" : ""} onClick={() => onProvince?.(code)} />
      ))}
      <path d={LAKE_PATH} className="lake" />
      <g pointerEvents="none">{beads.map((b) => <BeadMark key={b.doc_id} b={b} {...look(b)} />)}</g>
    </svg>
  );
}

export function BeadMark({ b, color, size }) {
  const r = b.r * size;
  return b.doc_type === "statute"
    ? <rect x={b.x - r * 0.88} y={b.y - r * 0.88} width={r * 1.76} height={r * 1.76} fill={color} />
    : <circle cx={b.x} cy={b.y} r={r} fill={color} />;
}
