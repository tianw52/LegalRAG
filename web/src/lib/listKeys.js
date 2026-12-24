export function nextOption(options, from, key) {
  const open = options.map((o, i) => i).filter((i) => !options[i].disabled);
  if (!open.length) return -1;
  if (key === "Home") return open[0];
  if (key === "End") return open[open.length - 1];
  if (key === "ArrowDown") return open.find((i) => i > from) ?? open[open.length - 1];
  if (key === "ArrowUp") return open.filter((i) => i < from).pop() ?? open[0];
  if (key.length === 1) {
    const starts = open.filter((i) => options[i].label.toLowerCase().startsWith(key.toLowerCase()));
    return starts.find((i) => i > from) ?? starts[0] ?? from;
  }
  return from;
}
