"""Chunker for Acts: packs whole sections into chunks of up to 1,024 characters.

The section texts of a2aj/canadian-laws come without offsets.  :func:`locate` finds where each
one starts in the full text, matching the section number and the words after it (the number alone
also matches lists and tables).  A section then starts at the headings directly above it, whole
consecutive sections are packed together, and only a section longer than a chunk is split.

Every chunk is an exact slice of the text and together they cover all of it: the reader rebuilds
the document from the chunk offsets.  Tested on all 6,171 Acts (docs/lab_phase1_acts.md, Appendix A).
"""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field

from legalrag.core.interfaces import BaseChunker
from legalrag.core.models import Chunk, LegalDocumentMetadata, RawDocument, stable_id

logger = logging.getLogger(__name__)

PLACEHOLDER = re.compile(
    r"^\W*(blank|not in force|repealed|dispensed|spent|amendment|not included|omitted|revoked|amends)\b", re.I)
MARKER = re.compile(
    r"(?m)^[>\s]*(?:#+\s*)?\**((?:\d|[A-Z]{1,3}[\d.\-])[\w.\-]*?)\**\.?\**(?=[\s(\[*]|$)")
HEADING = re.compile(r"^\s*$|^#{1,6} |^\*\*[^*]+\*\*$|^\*[^*]+\*$")


def is_placeholder(body: str) -> bool:
    return not body.strip() or bool(PLACEHOLDER.match(body.strip()))


def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-zà-ÿ]", "", s.lower())


def locate(text: str, sections: dict[str, str]) -> tuple[list[tuple[str, int]], list[str]]:
    """([(label, offset)], [labels not found]). Placeholders are skipped; their text stays in a neighbour's chunk."""
    marks = defaultdict(list)
    for m in MARKER.finditer(text):
        marks[m.group(1).rstrip(".")].append((m.start(), m.end()))
    pos, found, missing = 0, [], []
    for label, body in sections.items():
        body = str(body).strip()
        if is_placeholder(body):
            continue
        want = _norm(body[:120])[:25]
        hits = [a for a, b in marks.get(label, []) if _norm(text[b:b + 200]).startswith(want)]
        if not hits:                                   # Preamble, Schedule: search for the words
            i = text.find(body[:30], pos)
            i = i if i >= 0 else text.find(body[:30])
            if i >= 0:
                hits = [text.rfind("\n", 0, i) + 1]
        if not hits and len(marks.get(label, [])) == 1:  # the number appears exactly once
            hits = [a for a, _ in marks[label] if a >= pos]
        if not hits:
            missing.append(label)
            continue
        p = next((h for h in hits if h >= pos), hits[0])
        found.append((label, p))
        pos = max(pos, p)
    return found, missing


def _with_headings(text: str, p: int, floor: int) -> int:
    """Move *p* up over the headings directly above it (never over the title)."""
    while p > floor:
        a = max(text.rfind("\n", floor, max(floor, p - 1)) + 1, floor)
        line = text[a:p]
        if a >= p or not HEADING.match(line.rstrip("\n")) or line.startswith("# "):
            break
        p = a
    return p


def _split_long(text: str, a: int, b: int, size: int, overlap: int) -> list[tuple[int, int]]:
    out = []
    while b - a > size:
        w = text[a:a + size]
        cut = max(w.rfind("\n\n"), w.rfind("\n"))
        if cut < size // 2:
            cut = max(w.rfind(". ") + 1, w.rfind(" "))
        if cut < size // 2:
            cut = size
        out.append((a, a + cut))
        n = text.find("\n", max(a + 1, a + cut - overlap), a + cut)
        a = n + 1 if a < n + 1 < a + cut else a + cut
    return out + [(a, b)]


@dataclass(frozen=True)
class Segment:
    """One section with the headings above it, or (label None) the title and enacting words."""

    start: int
    end: int
    label: str | None
    marker: int          # where the section number is


@dataclass
class Span:
    """The place of one chunk in the full text."""

    start: int
    end: int
    segments: list[Segment] = field(default_factory=list)
    part: str | None = None      # "2/5" when one long section is split


def segment(text: str, found: list[tuple[str, int]]) -> list[Segment]:
    """Consecutive segments covering all of *text*."""
    starts, floor = [], 0
    for label, p in sorted(found, key=lambda x: x[1]):
        starts.append((_with_headings(text, p, floor), label, p))
        floor = p + 1
    if not starts or starts[0][0] > 0:
        starts.insert(0, (0, None, 0))                 # title and enacting words
    ends = [s[0] for s in starts[1:]] + [len(text)]
    return [Segment(a, b, label, p) for (a, label, p), b in zip(starts, ends, strict=True) if b > a]


def pack(text: str, found: list[tuple[str, int]], size: int = 1024, overlap: int = 128) -> list[Span]:
    """Spans covering all of *text*, each at most *size* characters."""
    spans: list[Span] = []
    cur: Span | None = None
    for seg in segment(text, found):
        if seg.end - seg.start > size:
            if cur:
                spans.append(cur)
                cur = None
            pieces = _split_long(text, seg.start, seg.end, size, overlap)
            spans += [Span(a, b, [seg], f"{i}/{len(pieces)}" if seg.label else None)
                      for i, (a, b) in enumerate(pieces, start=1)]
        elif cur and seg.end - cur.start <= size:
            cur.end = seg.end
            cur.segments.append(seg)
        else:
            if cur:
                spans.append(cur)
            cur = Span(seg.start, seg.end, [seg])
    return spans + ([cur] if cur else [])


# ── Headings ──────────────────────────────────────────────────────────────────

_NUMBER = r"(?:\d[\w.]*|[IVXLC]+(?:[.\-]\w+)?|[A-Z])"
_PART_LINE = re.compile(rf"^#{{1,6}} +(?:sub)?(?:part|division)\s+{_NUMBER}(?![\w])(.*)$", re.I)
# Without "#" only a bare "Division 2" or "Division 2 - Title" line (PE, NT, SK), not a sentence that mentions one
_PLAIN_DIVISION = re.compile(rf"^(?:Sub)?[Dd]ivision\s+{_NUMBER}(?:\s+[-–—]+\s+\S.*)?$")
_NUMBERED_PART = re.compile(r"^## +\d+(?:\.\d+)? +[A-Z][^a-z]*$")   # New Brunswick: "## 6 GENERAL"
_SCHEDULE_LINE = re.compile(r"^#{1,6} +(?:schedule|appendix|annex|form)\b", re.I)
_MARKDOWN_HEADING = re.compile(r"^#{1,6} |^\*\*[^*]+\*\*$|^\*[^*]+\*$")


def _clean(line: str) -> str:
    return " ".join(re.sub(r"^#{1,6} +|\*", "", line).split())


def part_headings(text: str) -> list[tuple[int, int, str | None]]:
    """[(start, end, heading)] of every Part and Division; None where a schedule ends them.

    A heading that is only a number ("## PART IV") takes the title from the heading line after it.
    """
    lines, pos = [], 0
    for raw in text.splitlines(keepends=True):
        lines.append((pos, raw.strip()))
        pos += len(raw)
    out: list[tuple[int, int, str | None]] = []
    for i, (start, line) in enumerate(lines):
        end = start + len(line)
        if _SCHEDULE_LINE.match(line):
            out.append((start, end, None))
            continue
        alone = (i == 0 or not lines[i - 1][1]) and (i + 1 == len(lines) or not lines[i + 1][1])
        m = _PART_LINE.match(line)
        nxt = next(((s, ln) for s, ln in lines[i + 1:i + 4] if ln), None)
        if m and re.match(r"#{3,} +part\b", line, re.I) and (
                re.match(r"\s+[a-z]", m.group(1)) or (nxt and re.match(r"\**\d", nxt[1]))):
            continue                                   # a section's own heading: "### Part XXVII Criminal Code (Canada)"
        if not (m or _NUMBERED_PART.match(line) or (alone and _PLAIN_DIVISION.match(line))):
            continue
        heading = _clean(line)
        if m and not m.group(1).strip():
            if nxt and re.match(r"^#{1,2} ", nxt[1]) and not _PART_LINE.match(nxt[1]) and not _SCHEDULE_LINE.match(nxt[1]):
                heading = f"{heading} — {_clean(nxt[1])}"
                end = nxt[0] + len(nxt[1])
        out.append((start, end, heading))
    return out


def _section_heading(text: str, seg: Segment, parts: list[tuple[int, int, str | None]]) -> str:
    """The heading line directly above the section number, or empty."""
    pos, heading = seg.start, ""
    for raw in text[seg.start:seg.marker].splitlines(keepends=True):
        line = raw.strip()
        if _MARKDOWN_HEADING.match(line) and not any(a <= pos < b for a, b, _ in parts):
            heading = _clean(line)
        elif any(a <= pos < b for a, b, _ in parts):
            heading = ""
        pos += len(raw)
    return heading


# ── Text to embed ─────────────────────────────────────────────────────────────

JURISDICTION_NAMES = {
    "federal": "federal", "AB": "Alberta", "BC": "British Columbia", "MB": "Manitoba", "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador", "NS": "Nova Scotia", "NT": "Northwest Territories", "NU": "Nunavut", "ON": "Ontario",
    "PE": "Prince Edward Island", "QC": "Quebec", "SK": "Saskatchewan", "YT": "Yukon",
}


def _sections_phrase(labels: list[str]) -> str:
    numbered = [x for x in labels if x[:1].isdigit()]
    named = [x for x in labels if not x[:1].isdigit()]
    parts = named[:]
    if numbered:
        phrase = f"section {numbered[0]}" if len(numbered) == 1 else f"sections {numbered[0]} to {numbered[-1]}"
        parts.insert(len(named) if labels[0] in named else 0, phrase)
    return ", ".join(parts)


def embedding_text(chunk: Chunk) -> str:
    """The chunk under a line that names its Act; only the slice itself is stored as ``text``."""
    m = chunk.metadata
    header = f"{m.case_name} ({m.citation}), {JURISDICTION_NAMES.get(m.jurisdiction, m.jurisdiction)}"
    if chunk.section_labels:
        header += f", {_sections_phrase(chunk.section_labels)}"
    return f"{header}\n{chunk.text}"


# ── Chunker ───────────────────────────────────────────────────────────────────


class ActChunker(BaseChunker):
    """Chunks an Act whose sections are in ``metadata.extra["sections"]`` ({label: text})."""

    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 128) -> None:
        self._size = chunk_size
        self._overlap = chunk_overlap

    def chunk(self, document: RawDocument) -> list[Chunk]:
        return self.chunk_with_missing(document)[0]

    def chunk_with_missing(self, document: RawDocument) -> tuple[list[Chunk], list[str]]:
        """(chunks, labels of the sections that were not found in the text)."""
        text, meta = document.text, document.metadata
        found, missing = locate(text, meta.extra.get("sections") or {})
        parts = part_headings(text)
        part_starts = [a for a, _, _ in parts]
        # The index stores the metadata once per chunk: leave the section texts out of it
        meta = meta.model_copy(update={"extra": {}})
        chunks = [self._chunk(text, meta, span, parts, part_starts) for span in pack(text, found, self._size, self._overlap)]
        if missing:
            logger.info("%s: %d sections not found: %s", meta.source_path, len(missing), missing[:10])
        return chunks, missing

    @staticmethod
    def _chunk(text: str, meta: LegalDocumentMetadata, span: Span, parts: list, part_starts: list[int]) -> Chunk:
        labelled = [s for s in span.segments if s.label]
        # The Part of the first section in the chunk (its heading may be inside the chunk)
        at = max(span.start, labelled[0].marker) if labelled and labelled[0].marker < span.end else span.start
        i = bisect_right(part_starts, at) - 1
        return Chunk(
            chunk_id=stable_id(meta.doc_id, str(span.start), str(span.end)),
            doc_id=meta.doc_id,
            text=text[span.start:span.end],
            char_start=span.start,
            char_end=span.end,
            section_labels=[s.label for s in labelled],
            sections=[{"label": s.label, "heading": _section_heading(text, s, parts), "start": s.start, "end": s.end}
                      for s in labelled],
            part_heading=parts[i][2] if i >= 0 else None,
            section_part=span.part,
            metadata=meta,
        )
