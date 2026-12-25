// Where the boxes of a tree diagram go (components/TreeDiagram.jsx).

// Of three answers, the only one that goes on stands in the middle, so a chain runs straight down.
const inOrder = (kids) => {
  const on = kids.filter((k) => k.children.length);
  if (kids.length !== 3 || on.length !== 1) return kids;
  const [a, b] = kids.filter((k) => k !== on[0]);
  return [a, on[0], b];
};

// Places for a top-down tree: a question sits above its answers, centred over them, and two
// branches move together until their boxes would touch.
// {cells: [{node, x, row, from}], width, rows}; x and width count boxes, from = the cell above.
export function layoutTree(roots) {
  const cells = [];
  let rows = 0;
  let width = 0;
  // {cells, left, right}: the outline of a branch, row by row, relative to its own top box.
  const place = (node, from) => {
    const cell = { node, x: 0, row: 0, from };
    const all = [cell];
    const left = [0];
    const right = [0];
    const kids = inOrder(node.children).map((c) => place(c, cell));
    const under = { left: [], right: [] };
    kids.forEach((k) => {
      const shift = Math.max(0, ...k.left.map((l, r) => (r in under.right ? under.right[r] - l + 1 : 0)));
      k.cells.forEach((c) => { c.x += shift; });
      k.at = shift;
      k.left.forEach((l, r) => { under.left[r] = Math.min(under.left[r] ?? Infinity, l + shift); });
      k.right.forEach((x, r) => { under.right[r] = x + shift; });
    });
    const middle = kids.length ? (kids[0].at + kids[kids.length - 1].at) / 2 : 0;
    kids.forEach((k) => k.cells.forEach((c) => { c.x -= middle; c.row += 1; all.push(c); }));
    return { cells: all, left: left.concat(under.left.map((x) => x - middle)), right: right.concat(under.right.map((x) => x - middle)) };
  };
  for (const r of roots) {
    const tree = place(r, null);
    const min = Math.min(...tree.left);
    tree.cells.forEach((c) => { c.x -= min; c.row += rows; cells.push(c); });
    rows += tree.left.length;
    width = Math.max(width, Math.max(...tree.right) - min + 1);
  }
  return { cells, width, rows };
}

// The parts of one rule.  Many parts stand in two rows, the lower ones under the gaps of the
// upper ones; a lower part with parts of its own continues straight down.
export function layoutRules(roots) {
  const [root] = roots;
  const parts = root?.children || [];
  const simple = layoutTree(roots);
  const top = Math.ceil(parts.length / 2);
  const last = parts.slice().sort((a, b) => a.children.length - b.children.length);
  if (roots.length !== 1 || simple.width <= 5 || last.slice(0, top).some((p) => p.children.length)) return simple;
  const width = parts.length % 2 ? top : top + 0.5;
  const first = { node: root, x: (width - 1) / 2, row: 0, from: null };
  const cells = [first];
  let rows = 3;
  const down = (node, x, row, from) => {
    const cell = { node, x, row, from };
    cells.push(cell);
    rows = Math.max(rows, row + 1);
    let end = cell;
    node.children.forEach((c) => { end = down(c, x, end.row + 1, end); });
    return end;
  };
  last.forEach((p, i) => (i < top ? down(p, i, 1, first) : down(p, i - top + 0.5, 2, first)));
  return { cells, width, rows };
}
