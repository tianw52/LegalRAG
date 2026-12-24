"""Cut a chat answer into the sentences the answer check reads, and put changed sentences back.

Pure text functions, no model.  :func:`units` finds the sentences, :func:`corrected` turns the model's
corrected words into a sentence of the answer, and :func:`apply` writes the changes into the text.

A unit's span leaves out the list marker and the bold label in front of it ("* **If you are in a union:** "):
these stay when one sentence of the line goes, because the other sentences may depend on them.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from legalrag.explore.chat_tools import CITE_RE
from legalrag.utils import llm_agent

MIN_CITED_WORDS = 4


class Unit(NamedTuple):
    start: int
    end: int
    ids: tuple[str, ...]
    label: str


_LEAD = re.compile(r"\s*(?:(?:[*\-•]|\d+[.)])\s+)?(?:\*\*([^*\n]{1,80}?)\s*(?::\s*\*\*|\*\*\s*:)\s*)?")
_CITES = r"(?:\s*\[e\d+(?:\s*,\s*e\d+)*\])+"
_STOP = re.compile(rf"[.!?]+[\"”»’')*]*(?P<cites>{_CITES}[.!?]?)?(?=\s|$)")
_ABBREVIATION = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|St|Ste|Prof|Hon|Jr|Sr|v|vs|c|ch|s|ss|p|pp|art|arts|para|paras|"
                           r"Reg|Inc|Ltd|Co|Corp|MM|Me|Mme|Mlle|e\.g|i\.e|cf|al)|\b[A-ZÀ-Þ])\.$")
_OPENS = "\"“«*[(‘'"

_NOT_LAW = re.compile(
    r":\s*\**\s*$"
    r"|\b(?:sources(?! of)|passages|search results)\b|\b(?:this|that|each|one|another|no) (?:source|passage|search)\b"
    r"|\b(?:these|retrieved|provided|source) documents\b"
    r"|\b(?:this|the|your|a) (?:\w+ )?(?:chart|diagram|graph|decision tree|timeline (?:shows|above|below))\b"
    r"|\bmissing (?:detail|fact)", re.I)
_ADVICE = re.compile(
    r"(?:^|,\s*|\bto |\byou (?:should|can|could|may)(?: want to| also)? )"
    r"(?:ask|see|contact|consult|call|visit|(?:talk|speak|reach out) (?:to|with))\b[^.]*"
    r"\b(?:lawyer|legal aid|paralegal|registry|clinic)\b", re.I)
_DUTY = re.compile(r"\b(?:must|shall|rights?|entitled|required|requires?|cannot|can't|may not|has to|have to|illegal|"
                   r"unlawful|until|within \w+ (?:days?|weeks?|months?|years?))\b", re.I)


def _states_no_law(sentence: str) -> bool:
    return bool(_NOT_LAW.search(sentence) or (_ADVICE.search(sentence) and not _DUTY.search(sentence)))


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÿ]+", CITE_RE.sub("", text)))


def _ids(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(i.strip() for m in CITE_RE.finditer(text) for i in m.group(1).split(",")))


def _sentences(line: str, start: int) -> list[tuple[int, int]]:
    """Spans of the sentences of *line* from *start*.  A citation after the full stop belongs to that sentence."""
    out = []
    for m in _STOP.finditer(line, start):
        rest = line[m.end():].lstrip()
        end = m.end()
        if m["cites"] and rest[:1].islower():
            end, rest = m.start("cites"), line[m.start("cites"):].lstrip()
        elif not (m["cites"] or line[:m.start()].endswith("]")):
            if _ABBREVIATION.search(line[start:m.start() + 1]):
                continue
            if rest and not (rest[0].isupper() or rest[0] in _OPENS):
                continue
        out.append((start, end))
        start = len(line) - len(rest)
    if line[start:].strip():
        out.append((start, len(line.rstrip())))
    return out


def is_row(line: str) -> bool:
    """A row of a markdown table."""
    return line.lstrip().startswith("|")


def _is_rule(line: str) -> bool:
    """The line of dashes under a table's header."""
    return is_row(line) and not re.sub(r"[\s|:\-]", "", line)


def units(text: str, uncited_words: int = 0) -> list[Unit]:
    """The sentences that cite sources; none crosses a line break, and a table row is one sentence.

    With ``uncited_words`` > 0, sentences without a citation that have at least that many words are
    included too, so the check can catch law stated from general knowledge.  One citation often covers a
    whole paragraph: such a sentence gets the next citation of its line, else the one before it, and ids = ()
    only when the line cites nothing.
    """
    out: list[Unit] = []
    pos = 0
    lines = text.split("\n")
    for n, line in enumerate(lines):
        if is_row(line):
            header = n + 1 < len(lines) and _is_rule(lines[n + 1])
            label, spans = "", [] if header or _is_rule(line) else [(0, len(line))]
        elif line.lstrip().startswith("#"):
            label, spans = "", []
        else:
            lead = _LEAD.match(line)
            label, spans = (lead[1] or "").strip(), _sentences(line, lead.end())
        cites = [_ids(line[a:b]) for a, b in spans]
        for k, (a, b) in enumerate(spans):
            piece = line[a:b]
            words = word_count(piece)
            if (words >= MIN_CITED_WORDS) if cites[k] else (0 < uncited_words <= words and not _states_no_law(piece)):
                ids = next((c for c in (*cites[k:], *reversed(cites[:k])) if c), ())
                out.append(Unit(pos + a, pos + b, ids, label))
        pos += len(line) + 1
    return out


def plain(text: str, unit: Unit) -> str:
    """The unit as the check reads it: no citations, no bold.  Its label is given apart, or the model repeats it."""
    words = CITE_RE.sub("", text[unit.start:unit.end]).replace("**", "")
    return re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s{2,}", " ", words)).strip()


def corrected(text: str, unit: Unit, fixed: str, ids: list[str]) -> str | None:
    """*fixed* as a sentence of the answer, with the citations of the one it replaces; None if it cannot be used."""
    old = text[unit.start:unit.end]
    if llm_agent.is_cut(fixed):
        return None
    fixed = CITE_RE.sub("", fixed).replace("**", "").strip()
    fixed = re.sub(r"\b(the|these) passage(s?)\b", r"\1 source\2", fixed, flags=re.I)
    cite = f"[{', '.join(ids)}]"
    if is_row(old):
        cells, new = old.strip().strip("|").split("|"), fixed.strip("|").split("|")
        if len(cells) != len(new) or not is_row(fixed):
            return None
        return "| " + " | ".join(c.strip() for c in new) + f" {cite} |"
    fixed = re.sub(r"^(?:[*\-•]|\d+[.)])\s+", "", fixed)
    if _opposite(fixed, unit.label):
        return None
    fixed = _without_label(fixed, unit.label)
    if word_count(fixed) < MIN_CITED_WORDS or len(fixed) > 2 * len(old) + 80 or "\n" in fixed:
        return None
    end = fixed[-1] if fixed[-1] in ".!?" else "."
    return f"{fixed.rstrip('.!? ')} {cite}{end}"


_TURNS = {"not", "no", "never", "without", "unless", "only", "except", "t"}


def _label_words(text: str) -> set[str]:
    words = {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in re.findall(r"\w+", text.lower())}
    return words - {"the", "a", "an", "your"}


def _without_label(fixed: str, label: str) -> str:
    """*fixed* without a repeat of the label at its start.  A start that says more than the label, or something else, stays."""
    head, colon, rest = fixed.partition(":")
    said, known = _label_words(head), _label_words(label)
    lost = known - said
    repeat = colon and said and said <= known and not lost & _TURNS and not any(w.isdigit() for w in lost)
    return rest.strip() if repeat else fixed


def _opposite(fixed: str, label: str) -> bool:
    """*fixed* starts with the opposite of the condition it stands under ("If you are in a union" / "... not in a union")."""
    head, colon, _ = fixed.partition(":")
    said, known = _label_words(head), _label_words(label)
    return bool(colon and re.match(r"(?:if|when|where|unless)\b", label, re.I) and len(said & known) >= 0.6 * len(known)
                and (said ^ known) & _TURNS)


def lost_citations(text: str, cited: dict[Unit, list[str]], changes: dict[Unit, str]) -> dict[Unit, str]:
    """Sentences that stay but relied on a citation that goes with *changes*, now with that citation."""
    out: dict[tuple[int, tuple[str, ...]], tuple[Unit, str]] = {}
    for u, ids in cited.items():
        old = text[u.start:u.end]
        if u in changes or CITE_RE.search(old):
            continue
        a = text.rfind("\n", 0, u.start) + 1
        b = text.find("\n", u.end) if "\n" in text[u.end:] else len(text)
        line, pos = "", a
        for c in sorted(c for c in changes if a <= c.start < b):
            line += text[pos:c.start] + changes[c]
            pos = c.end
        if set(ids) & set(_ids(line + text[pos:b])):
            continue
        cite = f"[{', '.join(ids)}]"
        new = f"{old.rstrip('.!? ')} {cite}{old[-1]}" if old[-1] in ".!?" else f"{old} {cite}"
        out[a, tuple(ids)] = (u, new)
    return dict(out.values())


def apply(text: str, changes: dict[Unit, str]) -> str:
    """*text* with every unit of *changes* replaced; "" removes it, with its line when nothing else is left there."""
    lines: list[str | None] = []
    before = text.split("\n")
    pos = 0
    for line in before:
        new = line
        for u in sorted((u for u in changes if pos <= u.start <= pos + len(line)), key=lambda u: -u.start):
            new = new[:u.start - pos] + changes[u] + new[u.end - pos:]
        if new != line:
            new = re.sub(r"(?<=\S)[ \t]{2,}", " ", new).rstrip()
            if new.count("**") % 2:
                new = new.replace("**", "")
        lines.append(None if new != line and _LEAD.fullmatch(new + " ") else new)
        pos += len(line) + 1
    kept = [ln for n, ln in enumerate(lines) if ln is not None and not _leads_to_nothing(before, lines, n)]
    kept = [ln for n, ln in enumerate(kept) if not _empty_table(kept, n)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _leads_to_nothing(before: list[str], after: list[str | None], n: int) -> bool:
    """Line *n* is a heading, or introduces what follows ("You have two options:"), and nothing under it is left."""
    line = before[n]
    heading = bool(_HEADING.fullmatch(line))
    if not heading and not line.rstrip("* ").endswith(":"):
        return False
    under: list[str | None] = []
    paragraph = False
    for k in range(n + 1, len(before)):
        text = before[k]
        if not text.strip():
            continue
        if heading:
            if _HEADING.fullmatch(text):
                if _level(text) > _level(line):
                    continue
                break
        elif _HEADING.fullmatch(text):
            break
        elif _is_item(line):
            if _indent(text) <= _indent(line):
                break
        elif not (_is_item(text) or is_row(text)):
            if text.rstrip("* ").endswith(":") or (under and not paragraph):
                break
            paragraph = True
        elif paragraph:
            break
        under.append(after[k])
    return bool(under) and all(kept is None for kept in under)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _level(heading: str) -> int:
    """1 for "#", 2 for "##"; a bold line is below them all."""
    return len(re.match(r"\s*(#*)", heading)[1]) or 7


_HEADING = re.compile(r"\s*(?:#{1,6}\s.*|(?:\d+[.)]\s+)?\*\*[^*]+\*\*:?\s*)")


def _is_item(line: str) -> bool:
    return bool(re.match(r"\s*(?:[*\-•]|\d+[.)])\s", line))


def _empty_table(lines: list[str], n: int) -> bool:
    """Line *n* is the header or the rule of a table that has no rows left."""
    rule = n if _is_rule(lines[n]) else n + 1 if n + 1 < len(lines) and is_row(lines[n]) and _is_rule(lines[n + 1]) else None
    return rule is not None and not (rule + 1 < len(lines) and is_row(lines[rule + 1]))
