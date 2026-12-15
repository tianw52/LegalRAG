"""Case judge ordering, keep rule and fallbacks (explore/judge.py), with a fake LLM."""

import asyncio

import pytest

from legalrag.explore import judge
from legalrag.explore.cases import group_cases
from legalrag.explore.judge import CaseJudgement, judge_cases
from legalrag.explore.schemas import Evidence

CFG = {"candidates": 3, "keep_min": 1, "keep_max": 2, "timeout_s": 5, "max_tokens": 120, "model": None}


def evidence():
    docs = ["A", "B", "C", "D"]
    return [Evidence(evidence_id=f"e{i}", doc_id=d, rank=i, rerank_score=1 - i / 10, text=f"text {d}",
                     case_name=f"{d} v. X", citation=f"cit {d}") for i, d in enumerate(docs, start=1)]


@pytest.fixture
def fake_llm(monkeypatch):
    """Patch the agent; ``labels`` maps the case's passage text to a label, or an exception."""
    labels: dict[str, object] = {}
    monkeypatch.setattr(judge, "build_agent", lambda *a, **k: object())

    async def run_agent(_agent, prompt, _trace=None, _label=""):
        doc = prompt.split("text ")[-1].strip()
        out = labels[doc]
        if isinstance(out, BaseException):
            raise out
        if out == "slow":
            await asyncio.sleep(10)
        return CaseJudgement(why="because", relevance=out)

    monkeypatch.setattr(judge, "run_agent", run_agent)
    return labels


def run(ev, cfg=CFG):
    return asyncio.run(judge_cases("question?", group_cases(ev), ev, cfg))


def test_orders_by_label_then_rank_and_keeps_top(fake_llm):
    fake_llm.update(A="background", B="on_point", C="on_point")
    out = run(evidence())
    assert out["order"] == ["B", "C", "A", "D"]  # D wasn't a candidate: appended by rank
    assert out["kept"] == ["B", "C"]
    assert out["labels"] == {"B": "on_point", "C": "on_point", "A": "background"}
    assert out["fallback"] is None


def test_not_relevant_dropped_then_topped_up_to_keep_min(fake_llm):
    fake_llm.update(A="not_relevant", B="related", C="not_relevant")
    assert run(evidence())["kept"] == ["B"]
    assert run(evidence(), {**CFG, "keep_min": 2})["kept"] == ["B", "A"]  # judge order: B first, then A


def test_failed_call_counts_as_related(fake_llm):
    fake_llm.update(A=RuntimeError("boom"), B="on_point", C="background")
    out = run(evidence())
    assert out["order"][:3] == ["B", "A", "C"] and out["labels"]["A"] is None


def test_all_failed_or_timeout_falls_back_to_rank_order(fake_llm):
    fake_llm.update(A=RuntimeError("x"), B=RuntimeError("x"), C=RuntimeError("x"))
    out = run(evidence())
    assert out["order"] == ["A", "B", "C", "D"] and out["kept"] == ["A", "B"]
    assert out["fallback"] == "every judge call failed"
    fake_llm.update(A="slow", B="slow", C="slow")
    out = run(evidence(), {**CFG, "timeout_s": 0.05})
    assert out["order"] == ["A", "B", "C", "D"] and "timed out" in out["fallback"]


def test_no_cases():
    assert asyncio.run(judge_cases("q", [], [], CFG))["kept"] == []



def test_select_kept_drops_not_relevant_caps_and_tops_up():
    judged = [("A", "on_point"), ("B", "not_relevant"), ("C", "related"), ("D", "background"), ("E", "not_relevant")]
    assert judge.select_kept(judged, keep_min=1, keep_max=20) == ["A", "C", "D"]
    assert judge.select_kept(judged, keep_min=1, keep_max=2) == ["A", "C"]
    assert judge.select_kept(judged, keep_min=4, keep_max=20) == ["A", "B", "C", "D"]  # topped up in judge order
    assert judge.select_kept(judged, keep_min=10, keep_max=20) == ["A", "B", "C", "D", "E"]
