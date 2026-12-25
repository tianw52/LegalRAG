// Full document text with retrieved passages marked by character offsets.
// passages: [{evidence_id, char_start, char_end, band?}]; overlapping ranges are
// merged (a later range only marks what an earlier one didn't).  `band`
// ("strong" | "related" | "weak") shades the mark by relevance.
// decision: optional {start, end, ref}: the sentence stating the result
// (case outcome quote), marked so "Jump to the decision" can scroll to it, also inside a passage.
export default function HighlightedText({ text, passages, focusId, markRef, decision, near }) {
  const ranges = passages
    .filter((p) => p.char_start != null && p.char_end != null)
    .map((p) => ({ start: p.char_start, end: p.char_end, id: p.evidence_id, band: p.band }));
  if (decision && decision.start != null) {
    ranges.push({ start: decision.start, end: decision.end, id: null, decision: true });
  }
  (near || []).forEach((n) => ranges.push({ start: n.start, end: n.end, id: null, near: true }));
  ranges.sort((a, b) => a.start - b.start);
  const passageText = (from, to) => (decision?.start >= from && decision.end <= to ? (
    <>
      {text.slice(from, decision.start)}
      <mark className="decision" ref={decision.ref}>{text.slice(decision.start, decision.end)}</mark>
      {text.slice(decision.end, to)}
    </>
  ) : text.slice(from, to));
  const out = [];
  let pos = 0;
  ranges.forEach((r, i) => {
    const start = Math.max(r.start, pos);
    if (start >= r.end) return; // fully inside a previous range
    if (start > pos) out.push(text.slice(pos, start));
    if (r.near) {
      out.push(<mark key={i} className="near" data-near={r.start}>{text.slice(start, r.end)}</mark>);
    } else if (r.decision) {
      out.push(<mark key={i} className="decision" ref={decision.ref}>{text.slice(start, r.end)}</mark>);
    } else {
      const focus = r.id === focusId;
      out.push(
        <mark key={i} className={`${focus ? "focus" : ""} ${r.band ? `band-${r.band}` : ""}`.trim()} ref={focus ? markRef : undefined}>
          <span className="mark-id">{r.id}</span>
          {passageText(start, r.end)}
        </mark>
      );
    }
    pos = r.end;
  });
  out.push(text.slice(pos));
  return <>{out}</>;
}

// Positions (0–100 %) of passages within a document, for the reader minimap.
export function passageMarks(textLength, passages) {
  if (!textLength) return [];
  return passages
    .filter((p) => p.char_start != null)
    .map((p) => ({ id: p.evidence_id, band: p.band, top: (p.char_start / textLength) * 100 }));
}
