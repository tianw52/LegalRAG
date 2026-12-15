"""Case outcome extraction: excerpt bounds, quote checking, record building (no LLM)."""

from legalrag.ingestion.case_outcomes import (
    HEAD_CHARS,
    TAIL_CHARS,
    CaseOutcome,
    error_record,
    outcome_excerpt,
    to_record,
    user_prompt,
    verify_quote,
)

DECISION = (
    "Smith v. Jones, 2020 BCCA 1\n\n[1] This is an appeal from a trial judgment.\n" + "Reasons. " * 2000
    + "\n[88] For these reasons, the appeal is\n  dismissed with costs to the respondent.\n"
)


def test_excerpt_keeps_start_and_end():
    ex = outcome_excerpt(DECISION)
    assert ex.startswith(DECISION[:HEAD_CHARS])
    assert ex.endswith(DECISION[-TAIL_CHARS:])
    assert "[...]" in ex
    assert outcome_excerpt("short text") == "short text"


def test_verify_quote_ignores_whitespace_case_and_quote_style():
    at = verify_quote("The appeal is dismissed with costs to the respondent.", DECISION)
    assert at is not None and DECISION[at:at + 10] == "the appeal"
    assert verify_quote("the appeal is allowed", DECISION) is None
    assert verify_quote("Dismissed.", DECISION) is None  # too short to check
    assert verify_quote("the court’s order", "The court's order stands.") == 0


def _out(**kw):
    base = {"quote": "the appeal is dismissed with costs to the respondent", "ruling": "Appeal dismissed with costs",
            "group": "earlier_decision_reviewed", "succeeded": "answered"}
    return CaseOutcome(**{**base, **kw})


def test_verified_record():
    rec = to_record(_out(), DECISION)
    assert rec["verified"] and rec["group"] == "earlier_decision_reviewed" and rec["succeeded"] == "answered"
    assert rec["unknown_reason"] is None and rec["quote_at"] is not None


def test_unverified_quote_becomes_unknown():
    rec = to_record(_out(quote="the appeal is allowed and a new trial ordered"), DECISION)
    assert rec["group"] == "unknown" and rec["unknown_reason"] == "quote_not_verified"
    assert rec["ruling"] == "Appeal dismissed with costs"  # kept for review, never shown as verified


def test_no_result_becomes_unknown():
    rec = to_record(_out(quote="", ruling="", group="none_found", succeeded="unclear"), DECISION)
    assert rec["group"] == "unknown" and rec["unknown_reason"] == "no_disposition"


def test_error_record():
    rec = error_record(TimeoutError("slow"))
    assert rec["unknown_reason"] == "error" and "TimeoutError" in rec["error"]


def test_schema_accepts_model_json():
    out = CaseOutcome.model_validate_json(
        '{"quote": "Guilty.", "ruling": "Guilty of theft", "group": "responsibility_decided", "succeeded": "brought"}'
    )
    assert out.group == "responsibility_decided"


def test_user_prompt_fills_card_fields():
    card = {"case_name": "Smith v. Jones", "citation": "2020 BCCA 1", "court": "Court of Appeal",
            "parties": {"first": {"name": "Smith"}, "second": {"name": "Jones"}},
            "disposition_hint": {"quote": "appeal is dismissed"}}
    prompt = user_prompt(card, DECISION)
    assert "Smith v. Jones" in prompt and "appeal is dismissed" in prompt and "[...]" in prompt
    assert "{" not in prompt.split("<<<")[0]  # every placeholder filled
