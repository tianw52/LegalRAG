// P4: statutes the cases have in common.  Ranked bars, one ink colour (it's a count):
// bar length = number of these cases naming the statute.  Clicking a row filters all
// views to the cases naming it (again to clear).  The top TOP rows show first (plus the
// selected one), "Show all" opens the rest.  rows: lib/profile.js statutesInCommon().
import { useState } from "react";

const TOP = 8;

export default function StatuteBars({ rows, total, selected, onStatute }) {
  const [all, setAll] = useState(false);
  const max = Math.max(1, ...rows.map((r) => r.cases.length));
  const shown = all ? rows : rows.filter((r, i) => i < TOP || r.key === selected);
  return (
    <>
    <ul className="rank-rows">
      {shown.map((r) => {
        const on = selected === r.key;
        const n = r.cases.length;
        return (
          <li key={r.key}>
            <button type="button" className={`rank-row rank-button ${on ? "on" : ""}`} aria-pressed={on}
              title={`${r.label}: named in ${n} of these ${total}. ${on ? "Clear the filter" : "Filter all views to them"}`}
              onClick={() => onStatute(on ? null : r.key)}>
              <span className="rank-name clip">{r.label}</span>
              <span className="rank-track"><i style={{ width: `${(n / max) * 100}%` }} /></span>
              <span className="rank-n mono">{n}</span>
            </button>
          </li>
        );
      })}
    </ul>
    {rows.length > TOP && (
      <button type="button" className="link small" style={{ alignSelf: "flex-start" }} onClick={() => setAll(!all)}>
        {all ? `Show the top ${TOP}` : `Show all ${rows.length}`}
      </button>
    )}
    </>
  );
}
