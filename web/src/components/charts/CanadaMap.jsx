import { LAKE_PATH, MAP_HEIGHT, MAP_WIDTH, PROVINCE_PATHS } from "../../lib/canadaMap.js";
import { GROUP_COLOR } from "../../lib/jurisdiction.js";
import { placeGroup, placeTitle } from "../../lib/places.js";
import useWidth from "./useWidth.js";

const LABELS = {
  YT: { x: 66, y: 176 }, NT: { x: 121, y: 212 }, NU: { x: 236, y: 224 },
  BC: { x: 64, y: 292 }, AB: { x: 122, y: 322 }, SK: { x: 172, y: 334 }, MB: { x: 225, y: 310 },
  ON: { x: 304, y: 378 }, QC: { x: 408, y: 334 },
  NL: { x: 536, y: 274, from: [486, 296] }, PE: { x: 538, y: 376, from: [493, 382] },
  NS: { x: 524, y: 422, from: [499, 396] }, NB: { x: 464, y: 440, from: [469, 396], under: true },
};

export default function CanadaMap({ counts, province, picked, over, onPick, onOver, describe }) {
  const [ref, width] = useWidth(560);
  const k = width / MAP_WIDTH;
  return (
    <div ref={ref}>
      <svg className="canada" width={width} height={MAP_HEIGHT * k} role="group" aria-label="Provinces and territories">
        {Object.entries(PROVINCE_PATHS).map(([code, d]) => {
          const n = counts[code] || 0;
          const { x, y, from, under } = LABELS[code];
          const pick = n ? {
            role: "button", tabIndex: 0, "aria-pressed": picked === code, onClick: () => onPick(code),
            onKeyDown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(code); } },
            onFocus: () => onOver(code), onBlur: () => onOver(null),
          } : { role: "img" };
          const group = placeGroup(code, province);
          const ink = from ? "beside" : n && group !== "local" ? "on-dark" : "";
          return (
            <g key={code} className={`prov ${n ? "has" : ""} ${picked && picked !== code ? "dim" : ""}`} aria-label={describe(code)}
              onPointerEnter={() => onOver(code)} onPointerLeave={() => onOver(null)} {...pick}>
              <path d={d} transform={`scale(${k})`} style={n ? { fill: GROUP_COLOR[group] } : undefined} />
              {from && <path className="prov-line" d={`M${from[0] * k} ${from[1] * k}L${under ? `${x * k} ${y * k - 12}` : `${x * k - 5} ${y * k}`}`} />}
              {from && <circle className="prov-end" cx={from[0] * k} cy={from[1] * k} r="2" />}
              <text className={ink} x={x * k} y={y * k} textAnchor={from && !under ? "start" : "middle"} dominantBaseline="central">
                {from ? <>{code}{n > 0 && <tspan className="prov-n" dx="5">{n}</tspan>}</> : (
                  <><tspan x={x * k} dy={n ? -12 : 0}>{code}</tspan>{n > 0 && <tspan className="prov-n" x={x * k} dy="20">{n}</tspan>}</>
                )}
              </text>
            </g>
          );
        })}
        <path className="lakes" d={LAKE_PATH} transform={`scale(${k})`} />
        {over && over !== picked && PROVINCE_PATHS[over] && <path className="prov-over" d={PROVINCE_PATHS[over]} transform={`scale(${k})`} />}
        {picked && PROVINCE_PATHS[picked] && <path className="prov-on" d={PROVINCE_PATHS[picked]} transform={`scale(${k})`} />}
      </svg>
    </div>
  );
}
