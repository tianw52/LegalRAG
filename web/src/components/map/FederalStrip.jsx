import { BeadMark } from "./BeadMap.jsx";

// Federal documents that belong to no single province, drawn flat under the map.
// With onToggle it is a button that puts federal law in or out of the search.
export default function FederalStrip({ strip, look, included, onToggle }) {
  const { beads, parts, width, height } = strip;
  const Box = onToggle ? "button" : "div";
  return (
    <Box className={`fed-strip ${included ? "on" : ""}`} {...(onToggle && {
      type: "button", onClick: onToggle, "aria-pressed": included,
      "aria-label": `Federal documents with no single province, ${included ? "included" : "left out"}`,
    })}>
      <span className="fed-head">
        <b>Federal, no single province</b>
        {onToggle && <span>{included ? "Included" : "Left out"}</span>}
      </span>
      <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
        {beads.map((b) => (
          <BeadMark key={b.doc_id} b={b} color={look(b).color} size={1} />
        ))}
      </svg>
      <span className="fed-names" aria-hidden="true">
        {parts.map((p) => <span key={p.key} style={{ left: `${(p.x / width) * 100}%` }}>{p.label}</span>)}
      </span>
    </Box>
  );
}
