const NEAR_PARTS = 3;
const NEAR_MIN_LEVEL = 0.75;

const overlaps = (a, b) => a.start < b.end && b.start < a.end;

export function nearParts(relevance, passages, n = NEAR_PARTS) {
  const shown = (passages || [])
    .filter((p) => p.char_start != null && p.char_end != null)
    .map((p) => ({ start: p.char_start, end: p.char_end }));
  const picked = [];
  [...(relevance || [])]
    .filter((r) => r.level >= NEAR_MIN_LEVEL)
    .sort((a, b) => b.score - a.score)
    .forEach((r) => {
      if (picked.length >= n) return;
      if (shown.some((s) => overlaps(s, r)) || picked.some((s) => overlaps(s, r))) return;
      picked.push(r);
    });
  return picked;
}

export function heatBlocks(relevance, textLength) {
  if (!textLength) return [];
  return (relevance || []).map((r) => ({
    start: r.start,
    top: (r.start / textLength) * 100,
    height: Math.max(((r.end - r.start) / textLength) * 100, 0.4),
    opacity: +(0.06 + 0.8 * r.level ** 3).toFixed(3),
  }));
}

export function spearman(a, b) {
  if (a.length !== b.length || a.length < 3) return null;
  const rank = (xs) => {
    const order = xs.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]);
    const r = new Array(xs.length);
    for (let i = 0; i < order.length; ) {
      let j = i;
      while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
      for (let k = i; k <= j; k++) r[order[k][1]] = (i + j) / 2;
      i = j + 1;
    }
    return r;
  };
  const ra = rank(a);
  const rb = rank(b);
  const mean = (xs) => xs.reduce((s, v) => s + v, 0) / xs.length;
  const ma = mean(ra);
  const mb = mean(rb);
  let num = 0, da = 0, db = 0;
  ra.forEach((v, i) => { num += (v - ma) * (rb[i] - mb); da += (v - ma) ** 2; db += (rb[i] - mb) ** 2; });
  return da && db ? num / Math.sqrt(da * db) : null;
}
