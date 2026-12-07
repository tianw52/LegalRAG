// A row of metadata items (court, year, citation, …) kept apart by spacing.
// The UI never joins items with a middle dot (U+00B7) or any other dot divider
// (docs/case_views_implementation.md §7); falsy items are dropped.
export default function Meta({ items, className = "", mono = false }) {
  const shown = (items || []).filter((x) => x !== null && x !== undefined && x !== false && x !== "");
  if (!shown.length) return null;
  return (
    <span className={`meta ${mono ? "mono" : ""} ${className}`.trim()}>
      {shown.map((x, i) => <span key={i}>{x}</span>)}
    </span>
  );
}
