// The start of a passage as a quote: from its first full sentence, cut at a word near `max`.
export function excerpt(text, max = 280) {
  const s = String(text || "").replace(/\s+/g, " ").trim();
  const start = /^[A-Z"“[(\d]/.test(s) ? 0 : (/[.;:]\s+(?=[A-Z"“[(])/.exec(s)?.index ?? -2) + 2;
  const from = start < s.length / 2 ? s.slice(start).trim() : s;
  if (from.length <= max) return from;
  return `${from.slice(0, max).replace(/\s+\S*$/, "")}…`;
}
