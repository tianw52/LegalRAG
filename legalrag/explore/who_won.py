"""Guessed party names in "who won" answers.

The case cards say which side a result favoured (the side that brought the case, or the
side that answered it), never whether that side was the tenant, the employer or the
government.  The chat model still likes to add it ("often the landlord").  The prompt
forbids that; this module removes what slips through, by code:

* a guess attached to the side ("the side that answered it (typically the employer)") is cut;
* a party with the side in brackets ("the employee (the side that brought the case)")
  becomes the side;
* a sentence that counts wins by party ("employees won 6 cases") is replaced by the counts.

A sentence that cites a passage and counts nothing is left alone: the passage may name the party.
"""

from __future__ import annotations

import re
from typing import Any

_PARTY = (r"(?:workers?|employees?|employers?|tenants?|renters?|landlords?|governments?|crown|ministers?|cra|"
          r"canada revenue agency|commission|insurers?|insurance compan(?:y|ies)|taxpayers?|homeowners?|owners?|"
          r"buyers?|sellers?|compan(?:y|ies)|business(?:es)?|drivers?|police|patients?|doctors?|unions?|"
          r"municipalit(?:y|ies)|individuals?)")
_NAMED = rf"(?:(?:the|an?|their)\s+)?{_PARTY}(?:(?:\s+or\s+|\s*/\s*|\s+and\s+)(?:(?:the|an?)\s+)?{_PARTY})*"
_SIDE = (r"[\"“”']?(?:the\s+)?(?:side|party)\s+(?:that|who|which)\s+(?:brought|answered|started|responded to)"
         r"(?:\s+(?:the|their|this)\s+(?:case|claim|action|proceeding)|\s+it)?[\"“”']?")
_OFTEN = (r"(?:often|typically|usually|mostly|mainly|generally|commonly|frequently|likely|presumably|in most cases|"
          r"i\.e\.,?|e\.g\.,?|such as|like|here)")
_OPEN = r"\b(?:either|whoever|depend(?:s|ing)|could|may|might|can|not|both)\b"

_BRACKET_AFTER = re.compile(rf"({_SIDE})\s*\((?![^()]*{_OPEN})[^()]*\b{_PARTY}\b[^()]*\)", re.I)
_BRACKET_ROUND = re.compile(rf"\b{_NAMED}\s*\(\s*({_SIDE})\s*\)", re.I)
_ASIDE = re.compile(rf"({_SIDE})\s*(?:,|[–—]|-\s)\s*{_OFTEN}\s+(?![^,.;()–—]*{_OPEN})[^,.;()–—]*\b{_PARTY}\b"
                    r"[^,.;()–—]*(?:[,–—]|(?=[.;)]|$))", re.I)
_WIN = r"(?:won|wins?|winning|favou?r(?:s|ed|ing)?|succeed(?:s|ed)?|successful|prevail(?:s|ed)?|lost)"
_COUNT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|most|more|half)"
_WON_BY_PARTY = re.compile(rf"(?=.*\b{_PARTY}\b)(?=.*\b{_WIN}\b)(?=.*\b{_COUNT}\b)", re.I | re.S)
_CITED = re.compile(r"\[\s*e\d+", re.I)
_SENTENCE = re.compile(r"(?<!\bv\.)(?<!\bvs\.)(?<!i\.e\.)(?<!e\.g\.)(?<=[.!?])\s+(?=[A-Z\"“*\[(])")

PHRASE = {"Side that brought the case": "in {n} the result favoured the side that brought the case",
          "Side that answered it": "in {n} it favoured the side that answered it",
          "Partly both": "in {n} it was split between both sides"}


def counts(result: dict[str, Any] | None) -> dict[str, int]:
    """Cases per side from a make_chart count of who won (also when it is the split of another field)."""
    if not result or "succeeded" not in (result.get("field"), result.get("by")):
        return {}
    out: dict[str, int] = {}
    for bar in result["bars"]:
        for part in [bar] if result["field"] == "succeeded" else bar.get("segments", []):
            out[part["label"]] = out.get(part["label"], 0) + part["count"]
    return out


def sentence(by_side: dict[str, int]) -> str:
    """The counts in words, written by code."""
    parts = [PHRASE[k].format(n=by_side[k]) for k in PHRASE if by_side.get(k)]
    other = sum(n for k, n in by_side.items() if k not in PHRASE)
    if other:
        parts.append(f"in {other} the result is not known")
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1] if parts else ""
    return f"Of the {sum(by_side.values())} cases, {text}." if text else ""


def drop_guesses(text: str, by_side: dict[str, int] | None = None) -> str:
    """*text* without party names the data does not give; *by_side* = the counts behind this answer, if any."""
    said = False
    lines = []
    for line in text.split("\n"):
        kept = []
        pieces = _SENTENCE.split(line)
        for s in pieces:
            if _CITED.search(s) and not re.search(rf"\b{_COUNT}\b[^.]*\b(?:cases|decisions|instances)\b", s, re.I):
                kept.append(s)
                continue
            s = _ASIDE.sub(r"\1", _BRACKET_ROUND.sub(r"\1", _BRACKET_AFTER.sub(r"\1", s)))
            if by_side and not re.search(_SIDE, s, re.I) and not re.search(_OPEN, s, re.I) and _WON_BY_PARTY.search(s):
                s = "" if said else sentence(by_side)
                said = True
            if s:
                kept.append(s)
        lines.append(line if kept == pieces else " ".join(kept))
    return "\n".join(lines)
