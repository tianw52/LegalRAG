// One facet as clickable bars with counts ("Court level": Appeal courts 4, …).
// Clicking a value selects it; clicking the selected value clears it.
// items: [{value, label, count, color?}] from lib/cases.js facetCounts().
export default function FacetList({ title, items, selected, onSelect }) {
  if (!items.length) return null;
  const max = Math.max(1, ...items.map((i) => i.count));
  return (
    <section className="facet" aria-label={title}>
      <h3 className="lbl">{title}</h3>
      <ul>
        {items.map((it) => {
          const on = it.value === selected;
          return (
            <li key={it.value}>
              <button type="button" className={`facet-row ${on ? "on" : ""}`} aria-pressed={on} disabled={!it.count && !on}
                onClick={() => onSelect(on ? null : it.value)}>
                <span className="facet-label">{it.label}</span>
                <span className="facet-count mono">{it.count}</span>
                <span className="facet-bar" aria-hidden="true">
                  <i style={{ width: `${(it.count / max) * 100}%`, background: it.color || "var(--ink)" }} />
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
