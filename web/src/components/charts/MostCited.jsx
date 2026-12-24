// P5 A: "Most cited by these results".  Ranked bars of how many of this question's
// cases cite each case (one ink colour, it's a count); the dot before the name follows
// "Colour by".  Open a row to see which cases cite it; any name opens that case.
// rows: lib/profile.js mostCited().
export default function MostCited({ rows, total, colorFor, onOpen }) {
  const max = Math.max(1, ...rows.map((r) => r.by.length));
  return (
    <ul className="rank-rows">
      {rows.map(({ case: c, by }) => (
        <li key={c.doc_id}>
          <details className="cited-row">
            <summary className="rank-row" title={`Cited by ${by.length} of these ${total}. Open to see which`}>
              <span className="rank-name">
                <i className="dot" style={{ background: colorFor(c) }} />
                <span>{c.case_name || c.citation}</span>
              </span>
              <span className="rank-track"><i style={{ width: `${(by.length / max) * 100}%` }} /></span>
              <span className="rank-n mono">{by.length}</span>
            </summary>
            <ul className="cited-list">
              <li>
                <button type="button" className="link small" onClick={() => onOpen(c)}>
                  Open {c.case_name || c.citation}
                </button>
              </li>
              {by.map((x) => (
                <li key={x.doc_id}>
                  <span className="muted small">Cited by </span>
                  <CaseLink c={x} color={colorFor(x)} onOpen={onOpen} />
                </li>
              ))}
            </ul>
          </details>
        </li>
      ))}
    </ul>
  );
}

// A case name as a button: colour dot, name, citation and year.
export function CaseLink({ c, color, onOpen }) {
  return (
    <button type="button" className="case-link" onClick={() => onOpen(c)}>
      <i className="dot" style={{ background: color }} />
      <span className="case-link-name">{c.case_name || c.citation}</span>
      <span className="mono small muted">{[c.citation, c.year].filter(Boolean).join(", ")}</span>
    </button>
  );
}
