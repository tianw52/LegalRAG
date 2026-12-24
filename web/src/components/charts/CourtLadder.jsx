// P3: how high in the court hierarchy.  A unit chart: one row per court level in
// legal hierarchy order (never by count), one square per case coloured by "Colour by".
// Clicking a row's label filters all views to that level (again to clear); a square
// opens its case.  rows: lib/profile.js courtLadder().
export default function CourtLadder({ rows, selected, onLevel, colorFor, onOpen }) {
  return (
    <ul className="rank-rows ladder">
      {rows.map((r) => {
        const on = selected === r.value;
        return (
          <li key={r.value} className="rank-row">
            <button type="button" className={`rank-name link-like ${on ? "on" : ""}`} aria-pressed={on}
              disabled={!r.cases.length} title={r.cases.length ? `Filter all views to ${r.label}` : undefined}
              onClick={() => onLevel(on ? null : r.value)}>
              {r.label}
            </button>
            <span className="units">
              {r.cases.map((c) => {
                const label = `${c.case_name || c.citation}, ${c.citation || ""} ${c.year || ""}`.trim();
                return (
                  <button key={c.doc_id} type="button" className="unit" style={{ background: colorFor(c) }}
                    title={label} aria-label={`${label}. Open`} onClick={() => onOpen(c)} />
                );
              })}
            </span>
            <span className="rank-n mono">{r.cases.length}</span>
          </li>
        );
      })}
    </ul>
  );
}
