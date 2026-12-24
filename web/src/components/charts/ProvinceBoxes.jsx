import { GROUP_COLOR, PROVINCE_TILES } from "../../lib/jurisdiction.js";
import { placeGroup } from "../../lib/places.js";

export default function ProvinceBoxes({ counts, totals, province, picked, onPick, onOver, describe }) {
  return (
    <div className="tiles" role="group" aria-label="Provinces and territories">
      {PROVINCE_TILES.map(({ code, col, row }) => {
        const n = counts[code] || 0;
        const group = placeGroup(code, province);
        const colors = n ? { background: GROUP_COLOR[group], color: group === "local" ? "var(--ink)" : "var(--white)" } : null;
        return (
          <button key={code} type="button" className={`place-box ${picked === code ? "on" : ""}`} style={{ gridColumn: col, gridRow: row, ...colors }}
            disabled={!n} aria-pressed={picked === code} aria-label={describe(code)} onClick={() => onPick(code)}
            onPointerEnter={() => onOver(code)} onPointerLeave={() => onOver(null)}>
            <span className="place-code">{code}</span>
            <span className="disp place-n">{n}</span>
            {totals && <span className="place-of">of {totals[code] || 0}</span>}
          </button>
        );
      })}
    </div>
  );
}
