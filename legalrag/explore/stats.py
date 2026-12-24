"""Case counts for chat stats charts.  No LLM: every number comes from code.

Counts are per distinct case (doc_id), not per passage, over the passages the
exploration (and chat searches) retrieved.  Fields come from each passage's
index metadata; card fields (court level, outcome) come from the case cards
(``canlegal-cases`` index, loaded with ``explore/cases.load_cards``).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from legalrag.explore.schemas import Evidence

METADATA_FIELDS: dict[str, str] = {
    "court": "Court",
    "court_abbrev": "Court (short)",
    "jurisdiction": "Jurisdiction",
    "year": "Decision year",
    "doc_type": "Document type",
}
CARD_FIELDS: dict[str, str] = {
    "court_level": "Court level",
    "outcome": "Outcome",
    "succeeded": "Who the result favours",
}
UNKNOWN = "Unknown"
_JURISDICTION_EXTRA = {"federal": "Federal", "unknown": UNKNOWN}
_CARD_LABELS: dict[str, dict[str, str]] = {
    "court_level": {"apex": "Supreme Court", "appeal": "Appeal courts", "superior": "Superior courts",
                    "provincial": "Provincial courts", "tribunal": "Tribunals", "other": "Other"},
    "outcome": {"responsibility_decided": "Responsibility decided",
                "earlier_decision_reviewed": "Earlier decision reviewed", "sent_back": "Sent back",
                "penalty_or_remedy_set": "Penalty or remedy set", "procedural_ruling": "Procedural ruling"},
    "succeeded": {"brought": "Side that brought the case", "answered": "Side that answered it",
                  "partly": "Partly both"},
}


def _jurisdiction_label(code: str) -> str:
    """Province code → name ("ON" → "Ontario"), as in the onboarding options."""
    from legalrag.explore.profile import profile_options

    names = {p["code"]: p["label"] for p in profile_options()["provinces"]}
    return names.get(code) or _JURISDICTION_EXTRA.get(code, code)


def _card_value(card: dict[str, Any], field: str) -> str | None:
    """A card field's label; outcome fields sit under ``card["outcome"]`` (group, succeeded)."""
    if field == "court_level":
        key = card.get("court_level")
    else:
        key = (card.get("outcome") or {}).get("group" if field == "outcome" else "succeeded")
    return _CARD_LABELS[field].get(key) if key else None


def field_label(field: str) -> str:
    """"court_level" → "Court level" (the name itself when unknown)."""
    return {**METADATA_FIELDS, **CARD_FIELDS}.get(field, field)


def available_fields(cards: dict[str, dict[str, Any]]) -> dict[str, str]:
    fields = dict(METADATA_FIELDS)
    if cards:
        fields.update(CARD_FIELDS)
    return fields


def case_passages(passages: list[Evidence]) -> list[Evidence]:
    """Passages of court and tribunal decisions, best rank first.  A statute is a source, not a case."""
    return sorted((p for p in passages if p.kind == "passage" and p.doc_id and p.doc_type != "statute"),
                  key=lambda p: p.rank or 0)


def case_counts(
    passages: list[Evidence],
    field: str,
    cards: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Group the distinct cases behind *passages* by *field*.

    Returns {"field", "label", "total_cases", "from_cards", "bars": [{"label", "count",
    "doc_ids", "evidence_ids", "citations"}]}.  Bars are sorted by count (years: by year).
    ``from_cards`` is true when the values are case-card labels rather than index metadata.
    Each case is counted once, under the value of its best-ranked passage.
    """
    cards = cards or {}
    fields = available_fields(cards)
    if field not in fields:
        raise ValueError(f"unknown field {field!r}; available: {', '.join(fields)}")

    cases: OrderedDict[str, dict[str, Any]] = OrderedDict()
    counted = (sorted((p for p in passages if p.kind == "passage" and p.doc_id), key=lambda p: p.rank or 0)
               if field == "doc_type" else case_passages(passages))
    for ev in counted:
        case = cases.setdefault(ev.doc_id, {"evidence_ids": [], "ev": ev})
        case["evidence_ids"].append(ev.evidence_id)

    bars: dict[str, dict[str, Any]] = {}
    for doc_id, case in cases.items():
        ev: Evidence = case["ev"]
        value = _card_value(cards.get(doc_id, {}), field) if field in CARD_FIELDS else getattr(ev, field, None)
        label = str(value) if value not in (None, "") else UNKNOWN
        if field == "jurisdiction" and label != UNKNOWN:
            label = _jurisdiction_label(label)
        bar = bars.setdefault(label, {"label": label, "count": 0, "doc_ids": [], "evidence_ids": [], "citations": []})
        bar["count"] += 1
        bar["doc_ids"].append(doc_id)
        bar["evidence_ids"].extend(case["evidence_ids"])
        bar.setdefault("_ev_by_doc", {})[doc_id] = case["evidence_ids"]
        bar["citations"].append(ev.citation or ev.case_name or doc_id)

    ordered = list(bars.values())
    if field == "year":
        ordered.sort(key=lambda b: (b["label"] == UNKNOWN, b["label"]))
    else:
        ordered.sort(key=lambda b: (b["label"] == UNKNOWN, -b["count"], b["label"]))
    return {"field": field, "label": fields[field], "total_cases": len(cases),
            "noun": "document" if field == "doc_type" else "case",
            "from_cards": field in CARD_FIELDS, "bars": ordered}


def public(result: dict[str, Any]) -> dict[str, Any]:
    """The result without internal keys (what the browser gets)."""
    return {**result, "bars": [{k: v for k, v in b.items() if not k.startswith("_")} for b in result["bars"]]}


MAX_SERIES = 6
OTHER = "Other"


def cross_counts(
    passages: list[Evidence],
    field: str,
    by: str,
    cards: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Split each bar of ``case_counts(field)`` by a second field (e.g. outcome by court level).

    Adds to the case_counts result: ``by``, ``by_label``, ``series`` (segment labels in a fixed
    order: largest first, then "Other", then "Unknown") and per bar ``segments``
    [{"label", "count", "doc_ids", "evidence_ids", "citations"}].  Counts stay per distinct case.
    """
    if by == field:
        raise ValueError("the second field must differ from the first")
    base = case_counts(passages, field, cards)
    split = case_counts(passages, by, cards)
    by_doc = {d: b["label"] for b in split["bars"] for d in b["doc_ids"]}
    totals: dict[str, int] = {}
    for b in split["bars"]:
        totals[b["label"]] = b["count"]
    named = [lab for lab, _ in sorted(totals.items(), key=lambda kv: (kv[0] == UNKNOWN, -kv[1], kv[0])) if lab != UNKNOWN]
    keep = set(named[:MAX_SERIES]) if len(named) <= MAX_SERIES else set(named[: MAX_SERIES - 1])
    series = [lab for lab in named if lab in keep]
    if len(named) > len(series):
        series.append(OTHER)
    if UNKNOWN in totals:
        series.append(UNKNOWN)

    for bar in base["bars"]:
        segs: dict[str, dict[str, Any]] = {}
        for doc_id, ev_id, cite in zip(bar["doc_ids"], _per_doc(bar), bar["citations"]):
            lab = by_doc.get(doc_id, UNKNOWN)
            lab = lab if lab in keep or lab == UNKNOWN else OTHER
            seg = segs.setdefault(lab, {"label": lab, "count": 0, "doc_ids": [], "evidence_ids": [], "citations": []})
            seg["count"] += 1
            seg["doc_ids"].append(doc_id)
            seg["evidence_ids"].extend(ev_id)
            seg["citations"].append(cite)
        bar["segments"] = [segs[lab] for lab in series if lab in segs]
    base.update(by=by, by_label=split["label"], series=series, from_cards=base["from_cards"] or split["from_cards"])
    return base


def _per_doc(bar: dict[str, Any]) -> list[list[str]]:
    """Evidence ids of each case in a bar, in doc order (bar["evidence_ids"] is flat)."""
    return [bar["_ev_by_doc"][d] for d in bar["doc_ids"]]


def counts_text(result: dict[str, Any]) -> str:
    """Plain summary the chat model may quote (numbers are exact)."""
    noun = result.get("noun", "case")

    def one(b: dict[str, Any]) -> str:
        line = f"{b['label']}: {b['count']} {noun}{'s' if b['count'] != 1 else ''} (passages {', '.join(b['evidence_ids'][:6])})"
        if b.get("segments"):
            line += " (" + ", ".join(f"{s['label']} {s['count']}" for s in b["segments"]) + ")"
        return line

    head = (f"{result['total_cases']} distinct {noun}s by {result['label'].lower()} (each number counts {noun}s; "
            f"a {noun} can have several passages, so never count the passage ids)")
    if result.get("by"):
        head += f", split by {result['by_label'].lower()}"
    text = head + ": " + "; ".join(one(b) for b in result["bars"])
    if "succeeded" in (result["field"], result.get("by")):
        text += (" Note: 'side that brought the case' is whoever started this proceeding (in an appeal, the "
                 "appellant), which may be either party. Do not say it was the worker, tenant, employer, "
                 "landlord or government unless a cited passage says so.")
    return text
