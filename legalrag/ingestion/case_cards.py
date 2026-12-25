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

CARD_VERSION = 4  # 2: + LLM `outcome`; 3: statutes keyed by (name, jurisdiction), + references; 4: + `origin`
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
#
# Two passes.  StatuteLexicon.build() scans the whole corpus once: how many
# documents name each statute, and which jurisdictions its citations point to.
# statutes_cited() then reads one document against that lexicon:
#   1. long titles ("An Act to amend the Criminal Code …") are taken whole, first;
#   2. names are cleaned, joined names split, case names ("Re X Act, [1985]") dropped;
#   3. each mention gets a jurisdiction: its own citation ("R.S.O. 1990"), a
#      province prefix, the same name cited elsewhere in the case, a corpus-wide
#      federal-only name, or the case's own province;
#   4. "the Act", "the Code" and acronyms (YCJA, ITA) are credited as `references`
#      to a statute only when the text defines them or one statute dominates.

_NAME_WORD = r"(?:[A-Z][\w’'\-]*|of|and|the|on|for|in|to|des|du|de|la|le)"
# Words are joined by spaces or ONE line break (names wrap: "Human\nRights Code"),
# never a blank line; header words glued in front are cut by _CUT_AFTER below.
_GAP = r"(?:[  ]+|[  ]*\n[  ]*)"
_STATUTE = re.compile(
    rf"\b({_NAME_WORD}(?:{_GAP}{_NAME_WORD}){{0,9}}{_GAP}(?:Rules of (?:Court|Civil Procedure|Practice|Procedure)|"
    rf"Code of Civil Procedure|Act|Code|Regulations?|Rules|Charter of Rights and Freedoms|Charter))\b"
)
CHARTER = "Canadian Charter of Rights and Freedoms"
# Header / heading words that end up glued in front of a name: keep what follows the last one.
_CUT_AFTER = {"subjects", "cited", "analysis", "appendix", "re", "reading", "citation", "legislation",
              "considered", "referred", "statutes", "background", "issues", "discussion", "conclusion",
              "under", "framework", "with", "if", "application", "title", "analogy", "see"}
_PROVINCES = (r"British Columbia|BC|Alberta|Saskatchewan|Manitoba|Ontario|Qu[eé]bec|New Brunswick|Nova Scotia|"
              r"Prince Edward Island|PEI|Newfoundland and Labrador|Newfoundland|Yukon|Northwest Territories|Nunavut")
_PROVINCE_CODE = {
    "british columbia": "BC", "bc": "BC", "alberta": "AB", "saskatchewan": "SK", "manitoba": "MB",
    "ontario": "ON", "quebec": "QC", "québec": "QC", "new brunswick": "NB", "nova scotia": "NS",
    "prince edward island": "PE", "pei": "PE", "newfoundland and labrador": "NL", "newfoundland": "NL",
    "yukon": "YT", "northwest territories": "NT", "nunavut": "NU", "canada": "federal",
}
PROVINCE_CODES = frozenset(_PROVINCE_CODE.values()) - {"federal"}
_PROVINCE_POSSESSIVE = re.compile(rf"^({_PROVINCES}|Canada)[’']s ")  # "Ontario’s Residential Tenancies Act"
_PROVINCE_PREFIX = re.compile(rf"^({_PROVINCES}) ")                  # "Alberta Interpretation Act"
_GENERIC_TAIL = {"the", "of", "his", "her", "their", "its", "this", "that"}
_LEADING_NOISE = {
    "under", "pursuant", "see", "section", "sections", "subsection", "part", "schedule", "the",
    "in", "by", "this", "that", "its", "their", "both", "each", "and", "of", "to", "for", "on",
    "per", "s", "ss", "art", "article", "paragraph", "para", "former", "new", "old", "said",
    # sentence words that never open a title ("Although the Income Tax Act", "Our Charter")
    "although", "our", "why", "certain", "any", "whether", "when", "while", "because", "since", "how",
    "what", "these", "those", "such", "my", "your", "however", "thus", "therefore", "accordingly",
    "furthermore", "moreover", "also", "all", "every", "unlike", "notwithstanding", "despite", "given",
    "as", "where", "unless", "until", "after", "only", "even", "either", "neither", "but", "or",
    "it", "he", "she", "they", "we", "based",
}
_ENDING = re.compile(r"(?:Rules of (?:Court|Civil Procedure|Practice|Procedure)|Code of Civil Procedure|"
                     r"Charter of Rights and Freedoms|\S+)$")
_ROMAN = re.compile(r"[IVX]{2,5}")  # "II of the Consumer Protection Act"
_NOT_A_STATUTE = {
    "Statutes and Regulations", "Revised Statutes", "Act", "Code", "Rules", "Regulations",
    "Charter", "The Act", "The Code", "The Rules", "Rules of Court", "Regulation", "An Act",
    "Rules of Practice", "Rules of Procedure",
}
# "Tribunal’s Rules", "Board’s Code": a body's own rules, not a named law.
_POSSESSIVE_BODY = re.compile(r"^(?:Tribunal|Board|Court|Commission|Panel|Division|Member|Minister|Party|Union|"
                              r"Employer|Company|City|Town|Municipality|Council|Department|Agency|Society|University)[’']s ")
# Names that need no citation to place: "Tax Court of Canada Rules" is federal, the Civil Code is Quebec's.
_FEDERAL_NAME = re.compile(r"\b(?:Canada|Canadian|Federal)\b")
_QUEBEC_NAMES = {"Civil Code", "Civil Code of Québec", "Civil Code of Quebec", "Code of Civil Procedure"}
# Long titles: "An Act to amend the Criminal Code (…)", "An Act respecting citizenship, No. 34".
_LONG_TITLE = re.compile(r"\bAn\s+Act\s+(?:to|respecting|mainly|for|relating|concerning|further)\b"
                         r"|\b(?:an\s+)?Act\s+to\s+[Aa]mend\b")
_LONG_TITLE_STOP = re.compile(r"\s*(?:[(\[;:]|\.\s|\n\s*\n|,\s*(?:R\.?\s?S\.?|S\.\s?[A-Z]|S[A-Z]{1,4}\s+\d|No\.|"
                              r"c\.|ch\.|(?:18|19|20)\d{2}|being|as amended|which|that|and to make))")
_LONG_TITLE_WORDS = 20
_JOINED = re.compile(r"\b(Act|Code|Rules|Regulations?)(\s+(?:and|or)\s+)")  # "X Act and Y Act"
_TAIL_CHARS = 80
# A case, not a statute: "Re B.C. Motor Vehicle Act, 1985 CanLII 81 (SCC), [1985] 2 SCR 486".
_COURT_CODES = ("CanLII|SCC|FCA|FC|TCC|ONCA|ONSC|BCCA|BCSC|ABCA|ABQB|ABKB|SKCA|SKQB|SKKB|MBCA|MBQB|MBKB|"
                "QCCA|QCCS|NSCA|NSSC|NBCA|NBQB|NBKB|NLCA|NLSC|PECA|PESC")
_CASE_TAIL = re.compile(
    r"[\s,]*(?:(?:18|19|20)\d{2}\s*(?:\([A-Z][\w.]*\))?\s*,\s*)?"
    rf"(?:\[(?:18|19|20)\d{{2}}\]|(?:18|19|20)\d{{2}}\s+(?:{_COURT_CODES})\b)")
_YEAR_TAIL = re.compile(r"[\s,]*((?:18|19)\d{2})\b")  # "Constitution Act, 1982"
# The statute citation after a name: "Human Rights Code, R.S.O. 1990, c. H.19" → ON.
_REPORTER = re.compile(
    r"[\s,]*\(?(?:(?:18|19|20)\d{2}[\s,]*)?((?:[A-Z][a-zA-Z]?\.?\s?){1,6}?)[\s,]*"
    r"(?=(?:18|19|20)\d{2}\b|c[\s.]|ch[\s.]|\(\d|Supp)")
_REPORTERS = {
    "RSC": "federal", "SC": "federal",
    "RSO": "ON", "SO": "ON", "RSBC": "BC", "SBC": "BC", "RSA": "AB", "SA": "AB", "RSS": "SK", "SS": "SK",
    "CCSM": "MB", "RSM": "MB", "SM": "MB", "RSQ": "QC", "SQ": "QC", "CQLR": "QC", "RLRQ": "QC", "LRQ": "QC",
    "RSNB": "NB", "SNB": "NB", "RSNS": "NS", "SNS": "NS", "RSPEI": "PE", "SPEI": "PE",
    "RSNL": "NL", "SNL": "NL", "RSN": "NL", "SN": "NL", "RSY": "YT", "SY": "YT", "RSYT": "YT",
    "RSNWT": "NT", "SNWT": "NT", "SNu": "NU", "RSNu": "NU",
}
# References that stand for a named statute.
_KIND = re.compile(r"\b(Act|Code|Rules|Regulations?)(?:, \d{4})?$")
_GENERIC_REF = re.compile(r"\b(?:[Tt]he|[Tt]his|[Tt]hat|said)\s+(Act|Code|Rules|Regulations?)\b"
                          r"(?!\s+(?:of|respecting|to|for|on)\b)")
_DEFINITION = re.compile(
    r"\(\s*(?:hereinafter\s+)?(?:(?:referred to|cited) as\s+|called\s+)?(?:the\s+)?[“\"«]?\s*(?:the\s+)?"
    r"([A-Z][\w’'\-]*(?: [A-Z][\w’'\-]*){0,3})\s*[”\"»]?\s*\)")
_SENTENCE_END = re.compile(r"\.\s+[A-Z][a-z]")
DEFINITION_WINDOW = 250
DOMINANT_SHARE = 2 / 3   # an undefined "the Act" goes to a statute only if it has this share of its kind


def _province_code(name: str) -> str | None:
    return _PROVINCE_CODE.get(name.lower())


def _clean_statute(name: str) -> tuple[str, str | None] | None:
    """(name, jurisdiction from a province prefix) for one regex match, or None if it is not a name."""
    if " and the " in name:  # "Canada Pension Plan and the Employment Insurance Act" → the Act
        name = name.rsplit(" and the ", 1)[1]
    words = name.split()
    cuts = [i for i, w in enumerate(words[:-1]) if w.lower().strip("’':") in _CUT_AFTER]
    if cuts:
        words = words[cuts[-1] + 1:]
    while words and not (words[0] == "New" and words[1:2] == ["Brunswick"]) and (
        words[0].lower().strip("’'") in _LEADING_NOISE
        or words[0][:1].islower()
        or len(words[0]) == 1                       # stray initial ("G Judges …")
        or (len(words[0]) > 3 and words[0].isupper())  # heading in capitals ("APPENDIX")
        or _ROMAN.fullmatch(words[0])
    ):
        words = words[1:]
    if len(words) < 2:
        return (CHARTER, "federal") if words == ["Charter"] else None
    ending = _ENDING.search(" ".join(words)).group(0).split()  # "Rules of Court" is one ending
    head = words[:len(words) - len(ending)]
    if head and head[-1].lower() in _GENERIC_TAIL:  # "Title II of the Act", "If the Rules": a reference, not a name
        return None
    cleaned, jurisdiction = " ".join(words), None
    if p := _PROVINCE_POSSESSIVE.match(cleaned):
        jurisdiction, cleaned = _province_code(p.group(1)), cleaned[p.end():]
    elif p := _PROVINCE_PREFIX.match(cleaned):  # kept in the name; StatuteLexicon may strip it
        jurisdiction = _province_code(p.group(1))
    if cleaned.startswith("Canadian Charter") or cleaned == "Charter of Rights and Freedoms":
        return CHARTER, "federal"
    if _POSSESSIVE_BODY.match(cleaned):
        return None
    if cleaned.endswith("Charter") and re.search(r"[’']s\b", cleaned):  # "Mr Simpson’s Charter [rights]"
        return None
    if cleaned in _NOT_A_STATUTE or len(cleaned.split()) < 2:
        return None
    return cleaned, jurisdiction


def _reporter_jurisdiction(text: str, end: int) -> str | None:
    m = _REPORTER.match(text, end, end + _TAIL_CHARS)
    return _REPORTERS.get(re.sub(r"[.\s]", "", m.group(1))) if m else None


def _long_titles(text: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for m in _LONG_TITLE.finditer(text):
        if out and m.start() < out[-1][2]:
            continue
        stop = _LONG_TITLE_STOP.search(text, m.end(), m.start() + 400)
        end = stop.start() if stop else min(len(text), m.start() + 400)
        words = text[m.start():end].split()[:_LONG_TITLE_WORDS]
        while words and words[-1].lower().strip(",") in {"and", "or", "the", "of", "to", "for", "in", "a"}:
            words.pop()
        title = re.sub(r"^(?:[Aa]n )?Act to [Aa]mend [Tt]he ", "An Act to amend the ", " ".join(words)).strip(",)”\"")
        title = re.sub(r"^(?:an )?Act to Amend\b", "An Act to amend", title)
        if len(words) >= 4:
            out.append((title, m.start(), end))
    return out


class _Mention:
    __slots__ = ("name", "at", "end", "jurisdiction", "long_title")

    def __init__(self, name: str, at: int, end: int, jurisdiction: str | None, long_title: bool = False):
        self.name, self.at, self.end, self.jurisdiction, self.long_title = name, at, end, jurisdiction, long_title


def _scan(text: str, rejected: list[str] | None = None) -> tuple[list[_Mention], str]:
    """Named mentions in *text* (corpus-independent), and the text with long titles blanked out."""
    mentions: list[_Mention] = []
    chars = list(text)
    for title, start, end in _long_titles(text):
        mentions.append(_Mention(title, start, end, _reporter_jurisdiction(text, end), long_title=True))
        chars[start:end] = " " * (end - start)
    masked = "".join(chars)
    for m in _STATUTE.finditer(masked):
        raw, start, end = m.group(1), m.start(1), m.end(1)
        if _CASE_TAIL.match(masked, end, end + _TAIL_CHARS):
            if rejected is not None:
                rejected.append(raw)
            continue
        pieces, pos = [], 0
        for j in _JOINED.finditer(raw):
            pieces.append((raw[pos:j.end(1)], start + pos, start + j.end(1)))
            pos = j.end()
        pieces.append((raw[pos:], start + pos, end))
        for i, (piece, p_start, p_end) in enumerate(pieces):
            cleaned = _clean_statute(piece)
            if not cleaned:
                if rejected is not None:
                    rejected.append(piece)
                continue
            name, jurisdiction = cleaned
            if i == len(pieces) - 1:
                if name == "Constitution Act" and (y := _YEAR_TAIL.match(masked, end, end + 12)):
                    name = f"Constitution Act, {y.group(1)}"
                jurisdiction = _reporter_jurisdiction(masked, end) or jurisdiction
            mentions.append(_Mention(name, p_start, p_end, jurisdiction))
    mentions.sort(key=lambda mt: mt.at)
    return mentions, masked


def _variant_key(name: str) -> str:
    """Spelling-insensitive form: "Workers’ Compensation Act" = "Workers Compensation Act"."""
    return " ".join(w.rstrip("s") for w in re.sub(r"[’']", "", name).lower().split())


class StatuteLexicon:
    """Corpus-wide statute facts used to tidy each document's names (see module notes above)."""

    def __init__(self, df: dict[str, int], cited: dict[str, dict[str, int]]):
        self.df = df            # name → number of documents naming it
        self.cited = cited      # name → {jurisdiction: citations pointing there}
        groups: dict[str, list[str]] = {}
        for name in df:
            groups.setdefault(_variant_key(name), []).append(name)
        self.by_initials: dict[tuple[str, str], str] = {}
        for name in sorted(df, key=lambda n: -df[n]):
            words = name.split()
            if df[name] >= 2 and len(words) >= 3 and words[-1] in ("Act", "Code", "Rules", "Regulations", "Regulation"):
                initials = "".join(w[0] for w in words[:-1] if w[:1].isupper())
                self.by_initials.setdefault((initials, words[-1]), name)
        self.variant_of: dict[str, str] = {}
        for names in groups.values():
            best = max(names, key=lambda n: (df[n], -len(n)))
            for n in names:
                if n != best and df[best] >= 2 and df[best] > df[n]:
                    self.variant_of[n] = best

    @classmethod
    def build(cls, texts) -> "StatuteLexicon":
        df: dict[str, int] = {}
        cited: dict[str, dict[str, int]] = {}
        for text in texts:
            mentions, _ = _scan(text)
            for name in {mt.name for mt in mentions}:
                df[name] = df.get(name, 0) + 1
            for mt in mentions:
                if mt.jurisdiction:
                    per = cited.setdefault(mt.name, {})
                    per[mt.jurisdiction] = per.get(mt.jurisdiction, 0) + 1
        return cls(df, cited)

    def _better(self, candidate: str, name: str) -> bool:
        """*candidate* (a shorter form of *name*) is a name used in more documents."""
        return (len(candidate.split()) >= 2 and candidate not in _NOT_A_STATUTE
                and self.df.get(candidate, 0) >= 2 and self.df.get(candidate, 0) > self.df.get(name, 0))

    def canonical(self, name: str) -> str:
        if (m := re.fullmatch(r"([A-Z]{2,5}) (\w+)", name)) and (full := self.by_initials.get(m.groups())):
            return full
        name = self.variant_of.get(name, name)
        if " the " in name:  # "Effect of the Land Titles Act" → "Land Titles Act"
            suffix = name.rsplit(" the ", 1)[1]
            if self._better(suffix, name):
                name = self.variant_of.get(suffix, suffix)
        if (p := re.search(r"[’']s ", name)) and self._better(name[p.end():], name):  # "Derek M’s Family Law Act"
            name = self.variant_of.get(name[p.end():], name[p.end():])
        if p := _PROVINCE_PREFIX.match(name):  # "Alberta Interpretation Act" → "Interpretation Act" (AB)
            rest = name[p.end():]
            if self._better(rest, name):
                name = self.variant_of.get(rest, rest)
        return name

    def federal_only(self, name: str) -> bool:
        cited = self.cited.get(name)
        return bool(cited) and set(cited) == {"federal"}

    def cited_federally(self, name: str) -> bool:
        return "federal" in self.cited.get(name, {})


def _inherently_federal(name: str) -> bool:
    return name == CHARTER or name.startswith("Constitution Act") or bool(_FEDERAL_NAME.search(name))


def _infer_jurisdiction(mt: _Mention, lexicon: StatuteLexicon | None, case_jurisdiction: str | None) -> str | None:
    if mt.long_title:
        return None
    if mt.name in _QUEBEC_NAMES:
        return "QC"
    parent = re.sub(r"\b(?:Regulations?|Rules)$", "Act", mt.name)  # regulations follow their Act
    if any(_inherently_federal(n) or (lexicon and lexicon.federal_only(n)) for n in {mt.name, parent}):
        return "federal"
    if case_jurisdiction in PROVINCE_CODES and not (lexicon and lexicon.cited_federally(mt.name)):
        return case_jurisdiction
    return None


def _kind(name: str) -> str | None:
    if name.startswith(("An Act", "Act to")):
        return None
    m = _KIND.search(name)
    return ("Regulations" if m.group(1).startswith("Regulation") else m.group(1)) if m else None


def _acronym(name: str) -> str | None:
    letters = "".join(w[0] for w in name.split() if w[:1].isupper())
    return letters if len(letters) >= 3 and name != CHARTER and not name.startswith(("An Act", "Act to")) else None


def _abbreviates(alias: str, name: str) -> bool:
    """"ITA" for Income Tax Act, "PIPEDA", "OHSA": the alias's capitals are the name's initials, in order."""
    caps = [c for c in alias if c.isupper()]
    if len(caps) < 3 or not re.fullmatch(r"[A-Z][A-Za-z]{2,9}", alias) or alias in _COURT_CODES.split("|"):
        return False
    initials = iter(w[0] for w in name.split() if w[:1].isupper())
    return all(c in initials for c in caps)


def _references(masked: str, mentions: list[_Mention], key_of: list[tuple[str, str | None]]) -> dict[tuple, int]:
    """Credit "the Act" / "the Code" / acronyms to the statute they stand for, where that is clear."""
    keys = sorted(set(key_of), key=lambda k: key_of.index(k))
    first_end = {k: mentions[key_of.index(k)].end for k in keys}
    # 1. Explicit definitions right after a name: "Income Tax Act, R.S.C. 1985, c. 1 (the “Act”)".
    defs: dict[str, list[tuple[int, tuple]]] = {}
    for i, mt in enumerate(mentions):
        limit = min(mt.end + DEFINITION_WINDOW, mentions[i + 1].at if i + 1 < len(mentions) else len(masked))
        if s := _SENTENCE_END.search(masked, mt.end, limit):
            limit = s.start() + 1
        for d in _DEFINITION.finditer(masked, mt.end, limit):
            alias = d.group(1)
            if alias in ("Regulation", "Regulations"):
                alias = "Regulations"
            if alias in ("Act", "Code", "Rules", "Regulations") or _abbreviates(alias, mt.name):
                defs.setdefault(alias, []).append((d.end(), key_of[i]))
                break
    # 2. Acronyms of the names in this document, when they appear after the name: YCJA, CDSA, ITA.
    by_acronym: dict[str, set] = {}
    for k in keys:
        if a := _acronym(k[0]):
            by_acronym.setdefault(a, set()).add(k)
    for a, ks in by_acronym.items():
        if len(ks) == 1 and a not in defs and a not in _COURT_CODES.split("|"):
            k = next(iter(ks))
            defs[a] = [(first_end[k], k)]
    for v in defs.values():
        v.sort(key=lambda d: d[0])

    def defined(alias: str, pos: int) -> tuple | None:
        hit = None
        for at, k in defs.get(alias, ()):
            if at > pos:
                break
            hit = k
        return hit

    refs: dict[tuple, int] = {}
    for alias in [a for a in defs if a not in ("Act", "Code", "Rules", "Regulations")]:
        for m in re.finditer(rf"(?<![\d] )\b{re.escape(alias)}\b(?!\s+\d)", masked):
            if k := defined(alias, m.start()):
                refs[k] = refs.get(k, 0) + 1
    # 3. Generic references: the defined statute, else one that dominates its kind in this document.
    named_of_kind: dict[str, dict[tuple, int]] = {}
    for mt, k in zip(mentions, key_of):
        if kind := _kind(mt.name):
            named_of_kind.setdefault(kind, {})
            named_of_kind[kind][k] = named_of_kind[kind].get(k, 0) + 1
    dominant: dict[str, tuple] = {}
    for kind, counts in named_of_kind.items():
        top = max(counts, key=counts.get)
        if counts[top] >= DOMINANT_SHARE * sum(counts.values()):
            dominant[kind] = top
    spans = [(mt.at, mt.end) for mt in mentions]
    for g in _GENERIC_REF.finditer(masked):
        if any(a <= g.start() < b for a, b in spans):
            continue
        kind = "Regulations" if g.group(1).startswith("Regulation") else g.group(1)
        k = defined(kind, g.start())
        if k is None and (top := dominant.get(kind)) and first_end[top] <= g.start():
            k = top
        if k is not None:
            refs[k] = refs.get(k, 0) + 1
    return refs


def statute_label(name: str, jurisdiction: str | None) -> str:
    """Display name: provincial laws carry their province, "Human Rights Code (ON)"."""
    return f"{name} ({jurisdiction})" if jurisdiction and jurisdiction != "federal" else name


def statutes_cited(text: str, lexicon: StatuteLexicon | None = None,
                   case_jurisdiction: str | None = None) -> list[dict[str, Any]]:
    """Named Acts / Codes / Regulations, one entry per (name, jurisdiction), most cited first.

    ``mentions`` counts the name itself; ``references`` counts "the Act" /
    acronyms credited to it.  Without a lexicon (tests), corpus-wide tidying
    and the federal-only inference are skipped.
    """
    mentions, masked = _scan(text)
    if lexicon:
        for mt in mentions:
            if not mt.long_title:
                mt.name = lexicon.canonical(mt.name)
    explicit: dict[str, list[tuple[int, str]]] = {}
    for mt in mentions:
        if mt.jurisdiction:
            explicit.setdefault(mt.name, []).append((mt.at, mt.jurisdiction))
    for mt in mentions:
        if not mt.jurisdiction:
            if known := explicit.get(mt.name):  # same name cited elsewhere in this document
                before = [j for at, j in known if at <= mt.at]
                mt.jurisdiction = before[-1] if before else known[0][1]
            else:
                mt.jurisdiction = _infer_jurisdiction(mt, lexicon, case_jurisdiction)
    key_of = [(mt.name, mt.jurisdiction) for mt in mentions]
    counts: dict[tuple, int] = {}
    first: dict[tuple, int] = {}
    for mt, k in zip(mentions, key_of):
        counts[k] = counts.get(k, 0) + 1
        first.setdefault(k, mt.at)
    refs = _references(masked, mentions, key_of) if mentions else {}
    ranked = sorted(counts, key=lambda k: (-(counts[k] + refs.get(k, 0)), first[k]))[:MAX_STATUTES]
    return [{
        "name": name,
        "jurisdiction": jurisdiction,
        "label": statute_label(name, jurisdiction),
        "key": f"{name}|{jurisdiction or '?'}",
        "mentions": counts[(name, jurisdiction)],
        "references": refs.get((name, jurisdiction), 0),
        "first_at": first[(name, jurisdiction)],
    } for name, jurisdiction in ranked]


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


# ── Where a federal case came from ───────────────────────────────────────────

_PLACE = rf"({_PROVINCES.replace(' ', chr(92) + 's+')})"
_LOWER_COURT = (r"(?:(?:courts?|of|appeals?|for|the|supreme|superior|queen[’']s|king[’']s|bench|side|province|and)"
                r"[\s,]+)*")
# "on appeal from the court of appeal for ontario", also twice in a row or "... for ontario and british columbia"
_APPEAL_LINE = re.compile(rf"(?:on\s+appeal\s+from\s+the\s+{_LOWER_COURT}{_PLACE}(?:\s+and\s+{_PLACE})?"
                          r"(?:\s+(?:superior|supreme|court|of|justice)\b)*\s*)+", re.I)
_APPEAL_START = re.compile(r"\bon\s+appeal\s+from\s+the\s", re.I)
# "B. Ontario Court of Appeal, 2013 ONCA 180": the judgment's own heading, for texts without a header
_APPEAL_HEADING = re.compile(rf"(?:^|\s)(?:[A-E]\.|[IVX]{{1,4}}\.|\(\d\))\s+(?:{_PLACE}\s+Court\s+of\s+Appeal|"
                             rf"Court\s+of\s+Appeal\s+(?:for|of)\s+(?:the\s+)?{_PLACE})(?:\s+Decision)?\s*[,(:]")
_HEARING_LABEL = re.compile(r"\bplace\s+of\s+hearing\b.{0,120}", re.I | re.S)
_HEARING_LABEL_END = re.compile(r"\bdates?\s+of\b|\b(?:reasons|judge?ment|decision|ruling|order|appearances|final)\b", re.I)
_HEARING_SENTENCE = re.compile(rf"\b(?:Heard|(?:[Aa]ppeals?|[Aa]pplications?|[Mm]otions?)\b[^.]{{0,40}}\bheard)\b[^.]{{0,90}}?"
                               rf"\b(?:at|in)\s+[^.,]{{2,30}},\s*{_PLACE}", re.S)
_ANY_PLACE = re.compile(rf"\b{_PLACE}\b", re.I)
APPEAL_LINE_CHARS = 10_000
HEARING_SENTENCE_CHARS = 1500


@functools.lru_cache(maxsize=1)
def _reviewed_origins() -> dict[str, str]:
    cfg = yaml.safe_load(_COURTS_YAML.read_text(encoding="utf-8"))
    return {citation: code for code, citations in cfg["reviewed_origins"].items() for citation in citations}


def _origin_span(text: str, is_scc: bool) -> tuple[int, int] | None:
    """Where the text states the origin, in a fixed form; None when it does not."""
    if is_scc:
        if start := _APPEAL_START.search(text, 0, APPEAL_LINE_CHARS):  # only this line: later ones are about other cases
            m = _APPEAL_LINE.match(text, start.start())
        else:
            m = _APPEAL_HEADING.search(text)
        return m.span() if m else None
    for m in _HEARING_LABEL.finditer(text):
        end = _HEARING_LABEL_END.search(text, m.start() + len("place of hearing"), m.end())
        span = (m.start(), end.start() if end else m.end())
        if _ANY_PLACE.search(text, *span):
            return span
    m = _HEARING_SENTENCE.search(text, 0, HEARING_SENTENCE_CHARS)
    return m.span() if m else None


def origin(text: str, citation: str, court_abbrev: str | None, jurisdiction: str | None) -> dict[str, Any] | None:
    """The province(s) a federal case came from: ``{provinces, basis, quote}``.

    ``basis`` is ``"appeal"`` (Supreme Court: the province of the court below) or
    ``"hearing"`` (other federal courts and tribunals: where the case was heard).
    ``quote`` is None for the cases read by hand (``reviewed_origins``).  None when the
    case is not federal, came through the Federal Courts, or does not say.
    """
    if jurisdiction != "federal":
        return None
    is_scc = court_abbrev == "SCC"
    basis = "appeal" if is_scc else "hearing"
    if span := _origin_span(text, is_scc):
        found = [_province_code(" ".join(m.group(1).split())) for m in _ANY_PLACE.finditer(text, *span)]
        return {"provinces": list(dict.fromkeys(found)), "basis": basis,
                "quote": {"text": _quote(text, *span), "at": span[0]}}
    if code := _reviewed_origins().get(citation):
        return {"provinces": [code], "basis": basis, "quote": None}
    return None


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


def build_card(doc: RawDocument, original_source: str, dataset_source: str | None = None,
               lexicon: StatuteLexicon | None = None) -> dict[str, Any]:
    """One deterministic card for a loaded document (CanLegalRAGBenchLoader output).

    *lexicon* (StatuteLexicon.build over the whole corpus) tidies statute names
    and their jurisdictions; without it each document is read on its own.
    """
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
        "court_level": court_level(m.court_abbrev or original_source, m.citation or "", m.case_name or ""),
        "jurisdiction": m.jurisdiction,
        "year": m.year,
        "url": m.url,
        "dataset_source": dataset_source,
        "language": language(text),
        "word_count": len(text.split()),
        "char_count": len(text),
        "numbered_paragraphs": numbered_paragraphs(text),
        "cited_cases": cited_cases(text, m.citation or ""),
        "statutes": statutes_cited(text, lexicon, m.jurisdiction),
    }
    if is_case:
        card.update(
            parties=parties(m.case_name),
            **header_fields(text, m.year),
            origin=origin(text, m.citation or "", m.court_abbrev, m.jurisdiction),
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
