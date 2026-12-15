"""Deterministic case cards: per-document facts extracted without an LLM.

One card per CanLegalRAGBench document, keyed by the same ``doc_id`` as the
chunk index, for the case-visibility views (docs/visualization_plan.md, F2).
Everything here is regex / lookup based and query-independent, so it runs once
at ingestion (scripts/build_case_cards.py), in seconds.

Fields that come from the text carry the matched quote and its character
offset in the document, so the UI can link to the source.  A field that is not
found is ``None`` (or empty) — never guessed.  LLM-only fields (outcome, who
prevailed, procedural posture, holding) are left for a later pass; the regex
``disposition_hint`` is a hint for that pass, not an outcome.

Measured coverage on the corpus (1,065 cases): word count 100%, court level
~90%, parties from the case name ~95%, labelled header (date / registry /
judge) only ~45% — the ``annotator`` source has its headers stripped.
"""

from __future__ import annotations

import functools
import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from legalrag.core.models import RawDocument

CARD_VERSION = 2  # 2: + LLM `outcome` merged by scripts/build_case_cards.py
_COURTS_YAML = Path(__file__).with_name("canlegal_courts.yaml")

HEADER_CHARS = 3000      # where labelled header lines are looked for
TAIL_CHARS = 4000        # where the final disposition is looked for
MAX_STATUTES = 15
QUOTE_CHARS = 240

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
_MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December)"


# ── Court level ───────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=1)
def _level_config() -> tuple[dict[str, str], list[tuple[re.Pattern, str]]]:
    cfg = yaml.safe_load(_COURTS_YAML.read_text(encoding="utf-8"))
    levels = {code: level for level, codes in cfg.get("court_levels", {}).items() for code in codes}
    rules = [(re.compile(p), level) for p, level in cfg.get("court_level_rules", [])]
    return levels, rules


def court_level(code: str | None, citation: str, name: str) -> str:
    """Level for a court code; UNKNOWN rows fall back to citation/name rules."""
    levels, rules = _level_config()
    if code in levels:
        return levels[code]
    if code == "STATUTE":
        return "n/a"
    haystack = f"{citation} {name}"
    for pattern, level in rules:
        if pattern.search(haystack):
            return level
    return "unknown"


# ── Citations ─────────────────────────────────────────────────────────────────

_NEUTRAL_CITATION = re.compile(r"\b((?:19|20)\d{2})\s+([A-Z]{2,8}(?:\s+[A-Z]{1,4})?)\s+(\d{1,5})\b")


def normalize_citation(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().upper()


def cited_cases(text: str, own_citation: str) -> list[str]:
    """Neutral citations in *text*, in order of first appearance, excluding the document's own."""
    own = normalize_citation(own_citation)
    seen: dict[str, None] = {}
    for m in _NEUTRAL_CITATION.finditer(text):
        c = normalize_citation(m.group(0))
        if c != own:
            seen.setdefault(c, None)
    return list(seen)


# ── Statutes ──────────────────────────────────────────────────────────────────

_NAME_WORD = r"(?:[A-Z][\w’'\-]*|of|and|the|on|for|in|to|des|du|de|la|le)"
# Words are joined by spaces or ONE line break (names wrap: "Human\nRights Code"),
# never a blank line; header words glued in front are cut by _CUT_AFTER below.
_GAP = r"(?:[  ]+|[  ]*\n[  ]*)"
_STATUTE = re.compile(
    rf"\b({_NAME_WORD}(?:{_GAP}{_NAME_WORD}){{0,9}}{_GAP}(?:Act|Code|Regulations?|Rules|Charter of Rights and Freedoms|Charter))\b"
)
# Header / heading words that end up glued in front of a name: keep what follows the last one.
_CUT_AFTER = {"subjects", "cited", "analysis", "appendix", "re", "reading", "citation", "legislation",
              "considered", "referred", "statutes", "background", "issues", "discussion", "conclusion",
              "under", "framework", "with", "if", "application", "title", "analogy", "see"}
_PROVINCE_POSSESSIVE = re.compile(
    r"^(British Columbia|Alberta|Saskatchewan|Manitoba|Ontario|Qu[eé]bec|New Brunswick|Nova Scotia|"
    r"Prince Edward Island|Newfoundland|Yukon|Canada)[’']s ")
_GENERIC_TAIL = {"the", "of", "his", "her", "their", "its", "this", "that"}
_LEADING_NOISE = {
    "under", "pursuant", "see", "section", "sections", "subsection", "part", "schedule", "the",
    "in", "by", "this", "that", "its", "their", "both", "each", "and", "of", "to", "for", "on",
    "per", "s", "ss", "art", "article", "paragraph", "para", "former", "new", "old", "said",
}
_NOT_A_STATUTE = {
    "Statutes and Regulations", "Revised Statutes", "Act", "Code", "Rules", "Regulations",
    "Charter", "The Act", "The Code", "The Rules", "Rules of Court", "Regulation",
}


def _clean_statute(name: str) -> str | None:
    if " and the " in name:  # "Canada Pension Plan and the Employment Insurance Act" → the Act
        name = name.rsplit(" and the ", 1)[1]
    words = name.split()
    cuts = [i for i, w in enumerate(words[:-1]) if w.lower().strip("’':") in _CUT_AFTER]
    if cuts:
        words = words[cuts[-1] + 1:]
    while words and (
        words[0].lower().strip("’'") in _LEADING_NOISE
        or words[0][:1].islower()
        or len(words[0]) == 1                       # stray initial ("G Judges …")
        or (len(words[0]) > 3 and words[0].isupper())  # heading in capitals ("APPENDIX")
    ):
        words = words[1:]
    if len(words) < 2:
        return "Canadian Charter of Rights and Freedoms" if words == ["Charter"] else None
    if words[-2].lower() in _GENERIC_TAIL:  # "Title II of the Act", "If the Rules": a reference, not a name
        return None
    cleaned = _PROVINCE_POSSESSIVE.sub("", " ".join(words))  # "Ontario’s Residential Tenancies Act"
    if cleaned.startswith("Canadian Charter"):
        return "Canadian Charter of Rights and Freedoms"
    if cleaned.endswith("Charter") and re.search(r"[’']s\b", cleaned):  # "Mr Simpson’s Charter [rights]"
        return None
    return None if cleaned in _NOT_A_STATUTE or len(cleaned.split()) < 2 else cleaned


def statutes_cited(text: str) -> list[dict[str, Any]]:
    """Named Acts / Codes / Regulations with mention counts, most mentioned first."""
    counts: dict[str, int] = {}
    first: dict[str, int] = {}
    for m in _STATUTE.finditer(text):
        name = _clean_statute(m.group(1))
        if name:
            counts[name] = counts.get(name, 0) + 1
            first.setdefault(name, m.start(1))
    ranked = sorted(counts, key=lambda n: (-counts[n], first[n]))[:MAX_STATUTES]
    return [{"name": n, "mentions": counts[n], "first_at": first[n]} for n in ranked]


# ── Parties (from the case name) ──────────────────────────────────────────────

_VERSUS = re.compile(r"\s+v(?:s)?\.?\s+", re.I)
_TRAILING_REPORTER = re.compile(r",?\s*\[\d{4}\].*$|,\s*(?:19|20)\d{2}\s+[A-Za-z]{2,}.*$")
_PROVINCES = (r"British Columbia|Alberta|Saskatchewan|Manitoba|Ontario|Qu[eé]bec|New Brunswick|Nova Scotia|"
              r"Prince Edward Island|Newfoundland(?: and Labrador)?|Yukon|Northwest Territories|Nunavut")
_GOVERNMENT = re.compile(
    rf"^(R\.?|Regina|Rex|The (Queen|King)|Her Majesty|His Majesty)(\s|$|,)|^({_PROVINCES})(\s*\(.*\))?$|"
    r"\bCanada\b|Attorney General|\bM\.N\.R\b|\bMinister\b|\bMinistry\b|\bCrown\b|Government|"
    r"\bCity of\b|\bTown of\b|\bProvince of\b|\bMunicipality\b|Revenue Agency|Commissioner|Director of", re.I)
_ORGANIZATION = re.compile(
    r"\b(Inc|Ltd|Limited|Corp|Corporation|LLP|LP|Co|Company|Ltée|Enterprises|Holdings|Bank|Insurance|"
    r"Underwriters|Society|Association|Union|Council|Board|Brotherhood|Area|Club|Church|University|"
    r"College|School|Hospital|Foundation|Trust|Partnership|Group|Services|Contracting|Construction)\b\.?|"
    r"\bLocal \d+", re.I)
_ANONYMIZED = re.compile(r"^([A-Z]\.){1,3}$|^[A-Z]\.\s?[A-Z]\.|Droit de la famille|^Doe\b|^X\b", re.I)
_MULTI = re.compile(r"\bet al\b|\band others\b|;|\band\b.+\band\b", re.I)


def party_type(name: str) -> str:
    n = name.strip()
    if _GOVERNMENT.search(n):
        return "government"
    if _ORGANIZATION.search(n):
        return "organization"
    if _ANONYMIZED.search(n):
        return "anonymized"
    return "individual"


def parties(case_name: str | None) -> dict[str, Any] | None:
    """Two sides of "A v. B" with a coarse party type; None when the name has no "v."."""
    if not case_name:
        return None
    parts = _VERSUS.split(case_name, maxsplit=1)
    if len(parts) != 2:
        return None
    a, b = parts[0].strip(" ,"), _TRAILING_REPORTER.sub("", parts[1]).strip(" ,")
    if not a or not b:
        return None
    return {
        "first": {"name": a, "type": party_type(a), "several": bool(_MULTI.search(a))},
        "second": {"name": b, "type": party_type(b), "several": bool(_MULTI.search(b))},
    }


# ── Labelled header lines (only present in ~45% of the corpus) ───────────────

_DATE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bDate(?: of (?:Decision|Judgment|Judgement|Reasons))?\s*:\s*((?:19|20)\d{2})(\d{2})(\d{2})\b", re.I), "ymd"),
    (re.compile(r"\bDate(?: of (?:Decision|Judgment|Judgement|Reasons))?\s*:\s*((?:19|20)\d{2})[ -](\d{2})[ -](\d{2})\b", re.I), "ymd"),
    (re.compile(rf"\bDate(?: of (?:Decision|Judgment|Judgement|Reasons))?\s*:\s*{_MONTH}\s+(\d{{1,2}}),\s*((?:19|20)\d{{2}})", re.I), "mdy"),
    (re.compile(rf"\bDate(?: of (?:Decision|Judgment|Judgement|Reasons))?\s*:\s*(\d{{1,2}})\s+{_MONTH},?\s+((?:19|20)\d{{2}})", re.I), "dmy"),
]
_DOCKET = re.compile(r"\b(?:Docket|Court File No\.?|File No\.?|Registry No\.?|N°)\s*:?\s*([A-Z0-9][\w\-/]*(?:\.\w[\w\-/]*)*)", re.I)
_REGISTRY = re.compile(r"\b(Registry|Judicial Centre|Judicial District|District of)\s*:?[  ]*([A-ZÀ-Ý][\w’'.\-À-ÿ]*(?: [A-ZÀ-Ý][\w’'.\-À-ÿ]*){0,3})")
_REGISTRY_STOP = re.compile(r"\s+(BETWEEN|Between|Before|Date|Docket|N°|Citation|In|IN)\b.*$")
_BEFORE = re.compile(r"\b(?:Before|Coram|Presiding|Member)\s*:\s*([^\n]{3,160})", re.I)
_BEFORE_STOP = re.compile(r"\s+(Reasons|Oral|Heard|Date|Counsel|Appearances|On appeal|On|Between|BETWEEN|"
                          r"Place of Hearing|Written|Judgment|Decision|Docket|File|[A-Z][A-Z ]{3,}:)(\b|\s).*$"
                          r"|\s+The Honourable$")
_COUNSEL = re.compile(r"\b(Counsel|Appearances|Appearing)\s*(?:for [^:\n]{1,40})?:", re.I)


def _quote(text: str, start: int, end: int) -> str:
    return " ".join(text[start:end].split())[:QUOTE_CHARS]


def _parse_date(m: re.Match, kind: str) -> date | None:
    try:
        if kind == "ymd":
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if kind == "mdy":
            return date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
        return date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
    except ValueError:
        return None


def header_fields(text: str, year: int | None) -> dict[str, Any]:
    """Decision date, docket, registry, judge line, counsel — only from labelled header lines.

    A date is kept only when its year equals the document's year (a neutral
    citation's year is the decision year), so a lower court's or an event's date
    is never taken for the decision date.
    """
    head = text[:HEADER_CHARS]
    out: dict[str, Any] = {"header_found": False, "decision_date": None, "decision_date_quote": None,
                           "docket": None, "registry": None, "before": None, "counsel_listed": False}
    for pattern, kind in _DATE_PATTERNS:
        m = pattern.search(head)
        if m:
            d = _parse_date(m, kind)
            if d and (year is None or d.year == year):
                out["decision_date"] = d.isoformat()
                out["decision_date_quote"] = {"text": _quote(head, m.start(), m.end()), "at": m.start()}
                break
    if (m := _DOCKET.search(head)) and re.search(r"\d", m.group(1)):
        out["docket"] = m.group(1).strip()[:60]
    if m := _REGISTRY.search(head):
        out["registry"] = _REGISTRY_STOP.sub("", m.group(2)).strip()[:60] or None
    if m := _BEFORE.search(head):
        out["before"] = _BEFORE_STOP.sub("", m.group(1)).strip(" ,;")[:120] or None
    out["counsel_listed"] = bool(_COUNSEL.search(head))
    out["header_found"] = any(out[k] for k in ("decision_date", "docket", "registry", "before", "counsel_listed"))
    return out


# ── Disposition hint (regex; the outcome itself is an LLM field) ─────────────

_DISPOSITION = re.compile(
    r"\b(appeal|cross-appeal|application|applications|claim|claims|complaint|action|motion|"
    r"judicial review|petition|leave to appeal|grievance)s?\b[^.;]{0,60}?\b(?:is|are|be|shall be|will be|must be)\s+"
    r"(?:hereby\s+|therefore\s+|accordingly\s+)?(dismissed|allowed|granted|denied|quashed|set aside|upheld|"
    r"remitted|referred back|varied|refused)",
    re.I,
)
_VERB_GROUP = {
    "dismissed": "dismissed", "denied": "dismissed", "refused": "dismissed",
    "allowed": "allowed", "granted": "allowed",
    "quashed": "set aside", "set aside": "set aside", "varied": "set aside",
    "remitted": "remitted", "referred back": "remitted",
    "upheld": "upheld",
}


def disposition_hint(text: str) -> dict[str, Any] | None:
    """The last "<proceeding> is <verb>" sentence near the end of the document."""
    offset = max(0, len(text) - TAIL_CHARS)
    last = None
    for m in _DISPOSITION.finditer(text, offset):
        last = m
    if not last:
        return None
    verb = last.group(2).lower()
    return {
        "proceeding": last.group(1).lower(),
        "verb": verb,
        "group": _VERB_GROUP.get(verb, verb),
        "quote": _quote(text, last.start(), last.end()),
        "at": last.start(),
        "source": "regex",
    }


# ── Text measures ─────────────────────────────────────────────────────────────

_PARAGRAPH = re.compile(r"(?m)^\s*\[(\d{1,4})\]|^\s*(\d{1,4})\.\s")
_SELF_REP = re.compile(r"self[- ]represented|on (?:his|her|their) own behalf|unrepresented", re.I)
_EVIDENCE_TERMS = {
    "testimony": re.compile(r"\btestif(?:y|ied|ies|ying)\b|\btestimony\b", re.I),
    "witness": re.compile(r"\bwitness(?:es)?\b", re.I),
    "cross_examination": re.compile(r"\bcross-examin\w*", re.I),
    "affidavit": re.compile(r"\baffidavits?\b", re.I),
}
_FR = re.compile(r"\b(le|la|les|des|du|est|que|qui|dans|pour|une)\b", re.I)
_EN = re.compile(r"\b(the|and|of|to|is|that|in|for|was)\b", re.I)


def language(text: str) -> str:
    sample = text[:5000]
    return "fr" if len(_FR.findall(sample)) > len(_EN.findall(sample)) else "en"


def numbered_paragraphs(text: str) -> int:
    return len(_PARAGRAPH.findall(text))


def evidence_mentions(text: str) -> dict[str, int]:
    counts = {k: len(p.findall(text)) for k, p in _EVIDENCE_TERMS.items()}
    counts["total"] = sum(counts.values())
    return counts


# ── The card ──────────────────────────────────────────────────────────────────


def build_card(doc: RawDocument, original_source: str, dataset_source: str | None = None) -> dict[str, Any]:
    """One deterministic card for a loaded document (CanLegalRAGBenchLoader output)."""
    m, text = doc.metadata, doc.text
    is_case = m.doc_type != "statute"
    self_rep = _SELF_REP.search(text) if is_case else None
    card: dict[str, Any] = {
        "doc_id": m.doc_id,
        "card_version": CARD_VERSION,
        "citation": m.citation,
        "case_name": m.case_name,
        "doc_type": m.doc_type,
        "court_code": original_source,
        "court": m.court,
        "court_level": court_level(original_source, m.citation or "", m.case_name or ""),
        "jurisdiction": m.jurisdiction,
        "year": m.year,
        "url": m.url,
        "dataset_source": dataset_source,
        "language": language(text),
        "word_count": len(text.split()),
        "char_count": len(text),
        "numbered_paragraphs": numbered_paragraphs(text),
        "cited_cases": cited_cases(text, m.citation or ""),
        "statutes": statutes_cited(text),
    }
    if is_case:
        card.update(
            parties=parties(m.case_name),
            **header_fields(text, m.year),
            self_represented=bool(self_rep),
            self_represented_quote={"text": _quote(text, self_rep.start(), self_rep.end()), "at": self_rep.start()} if self_rep else None,
            evidence_mentions=evidence_mentions(text),
            disposition_hint=disposition_hint(text),
        )
    return card


def link_citations(cards: list[dict[str, Any]]) -> None:
    """Add ``cited_in_corpus`` (doc_ids this card cites) and ``cited_by`` (doc_ids citing it), in place."""
    by_citation = {normalize_citation(c["citation"]): c["doc_id"] for c in cards if c.get("citation")}
    cited_by: dict[str, list[str]] = {c["doc_id"]: [] for c in cards}
    for c in cards:
        c["cited_in_corpus"] = [by_citation[x] for x in c["cited_cases"] if x in by_citation]
        for target in c["cited_in_corpus"]:
            cited_by[target].append(c["doc_id"])
    for c in cards:
        c["cited_by"] = cited_by[c["doc_id"]]
