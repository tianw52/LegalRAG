import { LAKE_PATH, MAP_HEIGHT, MAP_WIDTH, PROVINCE_PATHS } from "../../lib/canadaMap.js";
import { facetLabel, standsIn } from "../../lib/cases.js";
import { GROUP_COLOR, jurisdictionGroup } from "../../lib/jurisdiction.js";

// Middle of each province, for its bubble; federal documents of no single province sit off the coast.
export const AT = {
  YT: [70, 158], NT: [130, 190], NU: [232, 214], BC: [68, 296], AB: [122, 326], SK: [173, 336], MB: [226, 324], ON: [318, 390],
  QC: [402, 322], NB: [470, 392], NS: [512, 412], PE: [500, 372], NL: [462, 262], federal: [70, 452], unknown: [560, 470],
};
const radius = (n, zoom) => zoom * (13 + 3.4 * Math.sqrt(n));

// Bubbles of [{value: "group|place", n}], one for each jurisdiction in a place, so the numbers
// of one colour add up to that jurisdiction everywhere in the app.
export function placeBubbles(cases, province, zoom = 1) {
  const by = new Map();
  for (const c of cases) {
    const group = jurisdictionGroup(c.jurisdiction, province);
    const place = AT[standsIn(c)] ? standsIn(c) : "unknown";
    const value = `${group}|${place}`;
    by.set(value, { value, group, place, n: (by.get(value)?.n || 0) + 1 });
  }
  const out = [];
  for (const place of Object.keys(AT)) {
    const here = [...by.values()].filter((b) => b.place === place).sort((a, b) => b.n - a.n);
    const wide = here.reduce((s, b) => s + 2 * radius(b.n, zoom), 0);
    let x = AT[place][0] - wide / 2;
    for (const b of here) {
      const r = radius(b.n, zoom);
      out.push({ ...b, r, x: Math.max(r + 2, x + r), y: AT[place][1] });
      x += 2 * r + 2;
    }
  }
  return out;
}

// zoom enlarges bubbles and text where the map itself is small.
// box: the part shown, {x, y, w, h}.  onOver({place, value?} or null) makes the provinces react too:
// they show what is there and pick its largest jurisdiction (JurisdictionMap).  opened: places
// drawn by `children` in place of their bubbles.
export default function PlaceMap({ cases, all = cases, province, selected, onPick, zoom = 1, box, onOver, over, opened, children, ...svg }) {
  const view = box || { x: 0, y: 0, w: MAP_WIDTH, h: MAP_HEIGHT };
  const shown = new Map(placeBubbles(cases, province).map((b) => [b.value, b.n]));
  const bubbles = placeBubbles(all, province, zoom);
  const federal = bubbles.find((b) => b.place === "federal");
  const has = new Set(bubbles.map((b) => b.place));
  const area = (code) => {
    const main = bubbles.filter((b) => b.place === code).sort((a, b) => b.n - a.n)[0];
    return {
      onPointerEnter: (e) => e.pointerType !== "touch" && onOver({ place: code }),
      onPointerLeave: () => onOver(null),
      onClick: main && onPick ? () => onPick(selected === main.value ? null : main.value) : undefined,
    };
  };
  return (
    <svg className="place-map" viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`} role="group" aria-label="Your sources on the map of Canada" {...svg}>
      {Object.entries(PROVINCE_PATHS).map(([code, d]) => (
        <path key={code} d={d} className={`${has.has(code) ? "has" : ""} ${over?.place === code ? "over" : ""}`} {...(onOver && area(code))} />
      ))}
      <path d={LAKE_PATH} className="lake" />
      {federal && !opened?.has("federal") && <text x={federal.x + federal.r + 8} y={federal.y + 6 * zoom} fontSize={17 * zoom}>{zoom > 2 ? "Federal" : "Federal, no single province"}</text>}
      {bubbles.filter((b) => !opened?.has(b.place)).map((b) => {
        const n = shown.get(b.value) || 0;
        const label = `${facetLabel("place", b.value)}: ${n} source${n === 1 ? "" : "s"}`;
        const on = selected === b.value;
        const act = onPick && {
          role: "button", tabIndex: 0, "aria-pressed": on, "aria-label": label, onClick: () => onPick(on ? null : b.value),
          onKeyDown: (e) => {
            if (e.key !== "Enter" && e.key !== " ") return;
            e.preventDefault();
            onPick(on ? null : b.value);
          },
        };
        const hover = onOver && {
          onPointerEnter: (e) => e.pointerType !== "touch" && onOver(b),
          onPointerLeave: () => onOver(null),
          onFocus: (e) => e.currentTarget.matches(":focus-visible") && onOver(b),
          onBlur: () => onOver(null),
        };
        return (
          <g key={b.value} className={`bubble ${on ? "on" : ""} ${n ? "" : "none"}`} {...act} {...hover}>
            {!onOver && <title>{label}</title>}
            <circle cx={b.x} cy={b.y} r={b.r} fill={GROUP_COLOR[b.group]} />
            <text x={b.x} y={b.y} className="n" fontSize={19 * zoom}>{n}</text>
          </g>
        );
      })}
      {children}
    </svg>
  );
}
