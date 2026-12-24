const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
const isRow = (line) => /^\s*\|.*\|\s*$/.test(line);
const isRule = (line) => /^\s*\|[\s:|-]+\|\s*$/.test(line) && line.includes("-");

const CITED = /\[(e\d+(?:\s*,\s*e\d+)*)\]/g;
const MAX_NAME = 110;

export function sourceName(source) {
  if (!source) return "";
  const [name, citation] = [source.case_name, source.citation].map((s) => (s || "").replace(/\s+/g, " ").trim());
  const short = name.length > MAX_NAME ? `${name.slice(0, MAX_NAME - 1).trimEnd()}…` : name;
  return [short, citation !== name && citation].filter(Boolean).join(", ");
}

export function copyText(text, byId = {}) {
  const ids = [...new Set([...text.matchAll(CITED)].flatMap((m) => m[1].split(",").map((id) => id.trim())))];
  const body = text
    .replace(/^\s*#{1,6}\s+/gm, "")
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/\*(?!\s)(.+?)\*/g, "$1")
    .trim();
  const sources = ids.filter((id) => sourceName(byId[id])).map((id) =>
    [`${id}: ${sourceName(byId[id])}`, byId[id].url].filter(Boolean).join(" "));
  return sources.length ? `${body}\n\nSources\n${sources.join("\n")}` : body;
}

export function chatBlocks(text) {
  const blocks = [];
  let open = null;
  for (const line of String(text ?? "").split("\n")) {
    const bullet = line.match(/^\s*(?:[*\-•]|(\d+)[.)])\s+(.*)$/);
    const heading = line.match(/^\s*#{1,6}\s+(.*?)\s*#*$/);
    if (isRow(line)) {
      if (open?.type !== "table") blocks.push((open = { type: "table", head: cells(line), rows: [] }));
      else if (!isRule(line)) open.rows.push(cells(line));
    } else if (bullet) {
      const ordered = bullet[1] !== undefined;
      const last = blocks[blocks.length - 1];
      if (last?.type === "list" && last.ordered === ordered) (open = last).items.push(bullet[2]);
      else blocks.push((open = { type: "list", ordered, start: ordered ? Number(bullet[1]) : 1, items: [bullet[2]] }));
    } else if (heading) {
      blocks.push({ type: "h", text: heading[1].replaceAll("**", "") });
      open = null;
    } else if (!line.trim()) {
      open = null;
    } else if (open?.type === "p") {
      open.lines.push(line);
    } else {
      blocks.push((open = { type: "p", lines: [line] }));
    }
  }
  return blocks;
}
