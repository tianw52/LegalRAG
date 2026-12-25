const BOX = 104; // px: height of a box, four lines of text
const ROW = 158; // px: from one row of boxes to the next
const BAR = 24; // px: from a box down to the line that joins what is below it

// Boxes joined by lines, top down.  layout: {cells, width, rows} from lib/tree.js.  It shrinks to
// the room there is and scrolls sideways only when a box would get too narrow to read.
export default function TreeDiagram({ label, layout, selected, onSelect, classOf, textOf, lit }) {
  const { cells, width, rows } = layout;
  const at = (x) => `${((x + 0.5) / width) * 100}%`;
  const lines = cells.filter((c) => c.from).sort((a, b) => lit(a) - lit(b));
  return (
    <div className="lt-scroll" tabIndex={0} role="group" aria-label={label}>
      <div className="lt" style={{ height: (rows - 1) * ROW + BOX, minWidth: width * 122, maxWidth: width * 232 }}>
        {lines.map((c) => {
          const bar = c.from.row * ROW + BOX + BAR;
          return (
            <div key={c.node.item.id} className={`lt-line ${lit(c) ? "lit" : ""}`} aria-hidden="true">
              <i style={{ left: at(c.from.x), top: bar - BAR, height: BAR }} />
              <i className="bar" style={{ left: at(Math.min(c.x, c.from.x)), width: `${(Math.abs(c.x - c.from.x) / width) * 100}%`, top: bar }} />
              <i style={{ left: at(c.x), top: bar, height: c.row * ROW - bar }} />
              {c.node.answer && <span style={{ left: at(c.x), top: bar }}>{c.node.answer}</span>}
            </div>
          );
        })}
        {cells.map(({ node, x, row }) => {
          const text = textOf(node);
          const on = selected === node.item.id;
          return (
            <button key={node.item.id} type="button" className={`lt-node ${classOf?.(node) || ""} ${on ? "on" : ""}`} aria-pressed={on} title={text}
              style={{ left: at(x), top: row * ROW, width: `calc(${100 / width}% - 16px)`, height: BOX }} onClick={() => onSelect(node)}>
              <span>{text}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
