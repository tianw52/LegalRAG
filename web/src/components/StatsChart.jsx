// Bar chart for a chat "case_stats" view (legalrag/explore/stats.py).
// Counts are computed by the server, never by the LLM; the values come from the
// sources' metadata or, for case-card fields, from labels a model read per decision.  One row per value; click a row to see the cases and passages behind it.
// Horizontal bars: labels (court names) can be long.
// Split bars (spec.by set): each bar is divided by a second field; colours follow
// spec.series in a fixed order (never by rank), with a legend; "Other"/"Unknown" are grey.
// Click a segment to see its cases.
const SERIES_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]; // Okabe-Ito, colour-blind safe
const GREY = { Other: "#9C9B94", Unknown: "#CFCEC7" };

export function seriesColor(series, label) {
  if (GREY[label]) return GREY[label];
  const named = series.filter((s) => !GREY[s]);
  return SERIES_COLORS[named.indexOf(label) % SERIES_COLORS.length];
}

function casesText(spec) {
  return `${spec.total_cases} distinct case${spec.total_cases === 1 ? "" : "s"}`;
}

function sourceNote(spec) {
  return spec.from_cards
    ? "Counted by code from the case cards (outcomes were read from each decision by a language model)."
    : "Counted by code from the sources' metadata.";
}

export default function StatsChart({ spec, selected, onSelect }) {
  const bars = spec?.bars || [];
  if (!bars.length) return <p className="muted">No cases to count.</p>;
  if (spec.by) return <SplitChart spec={spec} selected={selected} onSelect={onSelect} />;
  const max = Math.max(...bars.map((b) => b.count));
  return (
    <div className="stats-chart" role="group" aria-label={`Cases by ${spec.label?.toLowerCase() || "value"}`}>
      {bars.map((b) => {
        const on = selected === b.label;
        return (
          <button
            key={b.label}
            type="button"
            className={`stats-row ${on ? "on" : ""}`}
            aria-pressed={on}
            title={`${b.label}: ${b.count} case${b.count === 1 ? "" : "s"} — click to see them`}
            onClick={() => onSelect?.(on ? null : b)}
          >
            <span className="stats-label">{b.label}</span>
            <span className="stats-track">
              <span className="stats-bar" style={{ width: `${Math.max(2, (b.count / max) * 100)}%` }} />
            </span>
            <span className="stats-value mono">{b.count}</span>
          </button>
        );
      })}
      <p className="small muted stats-note">
        {casesText(spec)} in this exploration's sources. {sourceNote(spec)}
      </p>
    </div>
  );
}

function SplitChart({ spec, selected, onSelect }) {
  const bars = spec.bars;
  const series = spec.series || [];
  const max = Math.max(...bars.map((b) => b.count));
  return (
    <div className="stats-chart split" aria-label={`Cases by ${spec.label?.toLowerCase()}, split by ${spec.by_label?.toLowerCase()}`}>
      <ul className="stats-legend" aria-label={spec.by_label}>
        {series.map((s) => (
          <li key={s}>
            <span className="stats-swatch" style={{ background: seriesColor(series, s) }} aria-hidden="true" />
            {s}
          </li>
        ))}
      </ul>
      {bars.map((b) => (
        <div key={b.label} className="stats-row split-row">
          <span className="stats-label" title={b.label}>{b.label}</span>
          <span className="stats-track split-track" style={{ width: `${Math.max(4, (b.count / max) * 100)}%` }}>
            {b.segments.map((sg) => {
              const key = `${b.label} · ${sg.label}`;
              const on = selected === key;
              return (
                <button
                  key={sg.label}
                  type="button"
                  className={`stats-seg ${on ? "on" : ""}`}
                  aria-pressed={on}
                  style={{ flexGrow: sg.count, background: seriesColor(series, sg.label) }}
                  title={`${key}: ${sg.count} case${sg.count === 1 ? "" : "s"} — click to see them`}
                  aria-label={`${key}: ${sg.count}`}
                  onClick={() => onSelect?.(on ? null : { ...sg, label: key })}
                />
              );
            })}
          </span>
          <span className="stats-value mono">{b.count}</span>
        </div>
      ))}
      <table className="sr-only">
        <caption>{spec.label} by {spec.by_label}</caption>
        <thead><tr><th>{spec.label}</th>{series.map((s) => <th key={s}>{s}</th>)}<th>Total</th></tr></thead>
        <tbody>
          {bars.map((b) => (
            <tr key={b.label}>
              <th>{b.label}</th>
              {series.map((s) => <td key={s}>{b.segments.find((g) => g.label === s)?.count || 0}</td>)}
              <td>{b.count}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="small muted stats-note">
        {casesText(spec)} in this exploration's sources, split by {spec.by_label?.toLowerCase()}. {sourceNote(spec)}
      </p>
    </div>
  );
}
