"""Case outcomes: one LLM call per case, checked against the decision text.

Run once, offline (``scripts/build_case_outcomes.py``); the results are merged
into the case cards (``scripts/build_case_cards.py``, ``outcome`` field).
Design: docs/case_views_implementation.md §5.

Two levels:

* ``group``: what kind of result, comparable across case types
  (responsibility decided, earlier decision reviewed, sent back, penalty or
  remedy set, procedural ruling), for charts and filters;
* ``ruling``: the court's own result in a few words, for detail views;

plus ``succeeded`` (the side that brought the case, the side that answered it,
partly both, or unclear) and ``quote``: the sentence that states the result,
copied from the text.

Nothing unchecked is kept.  If the model finds no result, or its quote is not
in the decision text, the outcome is stored as group ``unknown`` with an
``unknown_reason`` (``no_disposition``, ``quote_not_verified`` or ``error``)
instead of a guess.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from legalrag.prompts.loader import load_prompt

OUTCOME_VERSION = 1
HEAD_CHARS = 1500    # start of the decision: parties, the kind of proceeding
TAIL_CHARS = 4000    # end of the decision: the disposition / order

GROUPS = (
    "responsibility_decided",
    "earlier_decision_reviewed",
    "sent_back",
    "penalty_or_remedy_set",
    "procedural_ruling",
)
SUCCEEDED = ("brought", "answered", "partly", "unclear")
UNKNOWN_REASONS = ("no_disposition", "quote_not_verified", "error")


class CaseOutcome(BaseModel):
    """LLM output.  Field order matters: the quote is written before the labels."""

    quote: str = Field(
        description="The sentence that states the court's result, copied exactly from the text. "
        "Empty if the excerpt states no result."
    )
    ruling: str = Field(
        description="The result in the court's own terms, at most 15 words, "
        "e.g. 'Appeal dismissed with costs' or 'Guilty of impaired driving'. Empty if none."
    )
    group: Literal[
        "responsibility_decided",
        "earlier_decision_reviewed",
        "sent_back",
        "penalty_or_remedy_set",
        "procedural_ruling",
        "none_found",
    ]
    succeeded: Literal["brought", "answered", "partly", "unclear"]


# ── Text helpers ──────────────────────────────────────────────────────────────

_FOLD = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-", " ": " "})
_SPACE = re.compile(r"\s+")


def outcome_excerpt(text: str) -> str:
    """Start + end of the decision (whole text if short)."""
    if len(text) <= HEAD_CHARS + TAIL_CHARS:
        return text
    return f"{text[:HEAD_CHARS]}\n\n[...]\n\n{text[-TAIL_CHARS:]}"


def _normalise(text: str) -> tuple[str, list[int]]:
    """Lower-case, fold quotes/dashes, collapse whitespace; map each output char to its source offset."""
    out: list[str] = []
    where: list[int] = []
    prev_space = True  # also strips leading whitespace
    for i, ch in enumerate(text.translate(_FOLD)):
        if ch.isspace():
            if prev_space:
                continue
            ch, prev_space = " ", True
        else:
            prev_space = False
        out.append(ch.lower())
        where.append(i)
    return "".join(out), where


def verify_quote(quote: str, text: str) -> int | None:
    """Character offset of *quote* in *text*, ignoring case, quote style and whitespace; None if absent."""
    needle, _ = _normalise(quote)
    needle = needle.strip(" .\"'")
    if len(needle) < 12:  # too short to locate reliably ("Dismissed.")
        return None
    hay, where = _normalise(text)
    pos = hay.find(needle)
    return None if pos < 0 else where[pos]


# ── Prompt + extraction ───────────────────────────────────────────────────────


def _party(card: dict[str, Any], side: str) -> str:
    p = (card.get("parties") or {}).get(side) or {}
    return p.get("name") or "unknown"


def user_prompt(card: dict[str, Any], text: str) -> str:
    hint = card.get("disposition_hint") or {}
    return load_prompt("case_outcomes")["user"].format(
        case_name=card.get("case_name") or card.get("citation") or "",
        citation=card.get("citation") or "",
        court=card.get("court") or "unknown court",
        first_party=_party(card, "first"),
        second_party=_party(card, "second"),
        hint=hint.get("quote") or "none",
        excerpt=outcome_excerpt(text),
    )


def to_record(out: CaseOutcome, text: str) -> dict[str, Any]:
    """Checked outcome record from the model's answer (unknown when not checkable)."""
    base = {"outcome_version": OUTCOME_VERSION, "ruling": out.ruling.strip() or None,
            "quote": out.quote.strip() or None}
    if out.group == "none_found" or not out.quote.strip():
        return {**base, "group": "unknown", "succeeded": "unclear", "quote_at": None,
                "verified": False, "unknown_reason": "no_disposition"}
    at = verify_quote(out.quote, text)
    if at is None:
        return {**base, "group": "unknown", "succeeded": "unclear", "quote_at": None,
                "verified": False, "unknown_reason": "quote_not_verified"}
    return {**base, "group": out.group, "succeeded": out.succeeded, "quote_at": at,
            "verified": True, "unknown_reason": None}


def error_record(exc: BaseException) -> dict[str, Any]:
    return {"outcome_version": OUTCOME_VERSION, "group": "unknown", "succeeded": "unclear",
            "ruling": None, "quote": None, "quote_at": None, "verified": False,
            "unknown_reason": "error", "error": f"{exc.__class__.__name__}: {exc}"[:300]}


async def extract_outcome(agent: Any, card: dict[str, Any], text: str) -> dict[str, Any]:
    """Run *agent* (``build_agent(CaseOutcome, system)``) on one case; never raises."""
    try:
        result = await agent.run(user_prompt(card, text))
    except Exception as exc:  # noqa: BLE001 — one failed case must not stop the batch
        return error_record(exc)
    return to_record(result.output, text)
