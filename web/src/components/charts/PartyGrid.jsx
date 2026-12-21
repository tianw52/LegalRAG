// P6: who against whom.  First-named party type (rows) by second-named (columns),
// the number of cases printed in every cell, darker ink = more cases (one sequential
// scale).  Labelled as first- and second-named party, not plaintiff and defendant:
// the type is a heuristic on the case name, and the first name isn't always the side
// that brought the case.  Clicking a cell filters all views to it (again to clear).
// grid: lib/profile.js partyGrid().
export default function PartyGrid({ grid, selected, onPair }) {
  const { types, cells, max } = grid;
  return (
    <div className="party-grid" role="table" aria-label="First-named party by second-named party, number of cases">
      <div role="row" className="party-grid-row">
        <span role="columnheader" className="lbl party-corner">First v. second</span>
        {types.map((t) => <span key={t.key} role="columnheader" className="lbl party-col">{t.label}</span>)}
      </div>
      {types.map((a) => (
        <div key={a.key} role="row" className="party-grid-row">
          <span role="rowheader" className="party-rowhead small">{a.label}</span>
          {types.map((b) => {
            const pair = `${a.key}|${b.key}`;
            const n = (cells[pair] || []).length;
            const share = n ? 0.15 + 0.75 * (n / max) : 0;
            const on = selected === pair;
            const label = `${a.label} v. ${b.label}: ${n} ${n === 1 ? "case" : "cases"}`;
            return (
              <button key={b.key} type="button" role="cell" className={`party-cell mono ${on ? "on" : ""}`}
                disabled={!n} aria-pressed={on} title={n ? `${label}. ${on ? "Clear the filter" : "Filter all views to them"}` : label}
                aria-label={label}
                style={n ? {
                  background: `color-mix(in oklab, var(--ink) ${Math.round(share * 100)}%, var(--white))`,
                  color: share > 0.55 ? "var(--paper)" : "var(--ink)",
                } : undefined}
                onClick={() => onPair(on ? null : pair)}>
                {n || ""}
              </button>
            );
          })}
        </div>
      ))}
    </div>
  );
}
