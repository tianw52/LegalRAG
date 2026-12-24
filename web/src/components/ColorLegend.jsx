// Legend for the shared "Colour by" (jurisdiction or who succeeded): only the colours
// present in `cases`.  items from lib/cases.js colorLegend().
export default function ColorLegend({ items, note, title }) {
  if (!items.length && !note) return null;
  return (
    <div className="chart-legend mono" aria-label="Colours">
      {title && <b>{title}</b>}
      {items.map((it) => (
        <span key={it.key} className={it.hidden ? "hidden" : undefined}><i className={it.mark} style={{ background: it.color }} />{it.label}</span>
      ))}
      {note && <span className="muted">{note}</span>}
    </div>
  );
}
