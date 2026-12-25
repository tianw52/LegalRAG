// One legend style for every page.  items: [{key, label, color, mark}]
//   mark: "case" (circle, the default) | "law" (square) | "bar" | "ring" (selected) | "hollow" | "question"
export default function Legend({ items, children, className = "" }) {
  const shown = items.filter(Boolean);
  if (!shown.length) return null;
  return (
    <div className={`key ${className}`}>
      {shown.map((it) => (
        <span key={it.key || it.label} className={it.hidden ? "hidden" : undefined}>
          <i className={`key-mark ${it.mark || "case"}`} style={{ "--c": it.color || "var(--ink)" }} aria-hidden="true" />
          {it.label}
        </span>
      ))}
      {children}
    </div>
  );
}
