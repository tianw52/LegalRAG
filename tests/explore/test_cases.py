"""Cases per question (explore/cases.py) and the chat passage cap: no LLM, no OpenSearch."""

from types import SimpleNamespace

import pytest

from legalrag.core.models import Chunk, RetrievedChunk
from legalrag.explore import views
from legalrag.explore.cases import (
    band,
    compact_card,
    dedup_chunks,
    generator_passages,
    group_cases,
    load_cards,
    relevance_bands,
)
from legalrag.explore.chat import chat_passages
from legalrag.explore.schemas import Evidence


def rc(doc: str, score: float, i: int) -> RetrievedChunk:
    return RetrievedChunk(chunk=Chunk(chunk_id=f"c{i}", doc_id=doc, text=f"text {i}"), rerank_score=score)


def ev(eid: str, doc: str, rank: int, score: float) -> Evidence:
    return Evidence(evidence_id=eid, doc_id=doc, rank=rank, rerank_score=score, text=f"passage {eid}",
                    citation=f"cit {doc}")


def test_dedup_keeps_at_most_n_per_case_in_rank_order():
    ranked = [rc("A", 0.9, 1), rc("A", 0.8, 2), rc("B", 0.7, 3), rc("A", 0.6, 4), rc("A", 0.5, 5)]
    kept = dedup_chunks(ranked, per_case=3)
    assert [k.chunk.chunk_id for k in kept] == ["c1", "c2", "c3", "c4"]


def test_case_relevance_is_best_passage_not_sum():
    # demo 684: Connor Homes 0.92/0.92/0.56 vs Nightingale 0.91 → 0.92 vs 0.91, not 2.40 vs 0.91
    evidence = [ev("e1", "connor", 1, 0.92), ev("e2", "night", 2, 0.91),
                ev("e3", "connor", 3, 0.92), ev("e4", "connor", 4, 0.56)]
    cases = {c["doc_id"]: c for c in group_cases(evidence)}
    assert cases["connor"]["relevance"] == 0.92
    assert cases["night"]["relevance"] == 0.91
    assert cases["connor"]["evidence_ids"] == ["e1", "e3", "e4"]


def test_bands_are_mean_and_mean_plus_std():
    bands = relevance_bands([0.0, 0.0, 0.2, 1.0])  # μ 0.3, σ ≈ 0.4123
    assert bands["related"] == pytest.approx(0.3)
    assert bands["strong"] == pytest.approx(0.7123, abs=1e-4)
    assert band(0.8, bands) == "strong"
    assert band(0.3, bands) == "related"   # μ itself is related
    assert band(0.29, bands) == "weak"
    assert band(None, bands) == "weak"
    assert relevance_bands([]) == {"strong": 1.0, "related": 1.0}


def test_strong_stays_reachable_when_most_scores_are_high():
    bands = relevance_bands([1.0] * 6 + [0.0] * 4)
    assert bands == {"strong": 0.8, "related": 0.6}
    assert band(1.0, bands) == "strong"
    assert band(0.7, bands) == "related"
    assert relevance_bands([0.9, 0.9]) == {"strong": 0.9, "related": 0.9}


def test_generator_passages_round_robin_over_kept_cases():
    evidence = [ev("e1", "A", 1, 0.9), ev("e2", "A", 2, 0.8), ev("e3", "B", 3, 0.7),
                ev("e4", "A", 4, 0.6), ev("e5", "C", 5, 0.5)]
    cases = group_cases(evidence)
    got = generator_passages(["B", "A", "C"], cases, evidence, limit=4)
    assert [e.evidence_id for e in got] == ["e3", "e1", "e5", "e2"]
    assert [e.evidence_id for e in generator_passages(["A"], cases, evidence, limit=10)] == ["e1", "e2", "e4"]


def test_compact_card_ranks_statutes_and_limits_citations_to_the_question():
    card = compact_card({"court_level": "appeal", "statutes": [
        {"name": "A", "mentions": 1}, {"name": "B", "mentions": 9}] + [{"name": f"S{i}", "mentions": 2} for i in range(6)],
        "cited_cases": ["x", "y"], "cited_in_corpus": ["D1", "D2"], "outcome": {"group": "sent_back"}},
        question_ids={"D2", "D3"})
    assert card["statutes"][0] == {"key": "B", "label": "B"} and len(card["statutes"]) == 8  # all, not top 5
    labelled = compact_card({"statutes": [
        {"name": "Human Rights Code", "label": "Human Rights Code (ON)", "key": "Human Rights Code|ON",
         "mentions": 1, "references": 9},
        {"name": "Criminal Code", "label": "Criminal Code", "key": "Criminal Code|federal", "mentions": 5, "references": 0}]})
    assert [s["label"] for s in labelled["statutes"]] == ["Human Rights Code (ON)", "Criminal Code"]  # mentions + references
    assert labelled["statutes"][0]["key"] == "Human Rights Code|ON"
    assert card["cited_count"] == 2 and card["cites"] == ["D2"] and labelled["cites"] == []
    assert card["outcome"] == {"group": "sent_back"} and card["registry"] is None
    assert "cited_in_corpus" not in card and "cited_cases" not in card


def test_load_cards_passes_the_question_ids():
    def mget(_index, ids, includes):
        return {"A": {"cited_in_corpus": ["B", "Z"]}, "B": {"cited_in_corpus": ["A"]}}
    cards = load_cards(SimpleNamespace(mget=mget), "cards", ["A", "B"])
    assert cards["A"]["cites"] == ["B"] and cards["B"]["cites"] == ["A"]


def test_load_cards_missing_index_returns_empty():
    def boom(*_a, **_k):
        raise RuntimeError("index_not_found_exception")
    assert load_cards(SimpleNamespace(mget=boom), "nope", ["A"]) == {}
    assert load_cards(SimpleNamespace(mget=boom), "nope", []) == {}


def test_case_landscape_puts_kept_cases_first_and_adds_fields():
    evidence = [ev("e1", "A", 1, 0.9), ev("e2", "B", 2, 0.5), ev("e3", "C", 3, 0.1)]
    judge = {"order": ["C", "A", "B"], "kept": ["C", "A"], "labels": {}, "fallback": None}
    spec = views.case_landscape(evidence, bands={"strong": 0.8, "related": 0.3},
                                cards={"A": {"court_level": "appeal"}}, judge=judge).spec
    docs = spec["documents"]
    assert [d["doc_id"] for d in docs] == ["C", "A", "B"]
    assert [d["used_in_views"] for d in docs] == [True, True, False]
    assert [d["band"] for d in docs] == ["weak", "strong", "related"]
    assert docs[1]["card"] == {"court_level": "appeal"} and docs[0]["card"] is None
    assert spec["judged"] and spec["judge_fallback"] is None
    plain = views.case_landscape(evidence).spec  # first emission: rank order, no judge
    assert [d["doc_id"] for d in plain["documents"]] == ["A", "B", "C"] and not plain["judged"]


def test_chat_passages_put_viewed_case_first_and_cap():
    evidence = [Evidence(evidence_id="q", kind="question", text="Q")] + [
        ev(f"e{i}", "A" if i % 2 else "B", i, 1 - i / 100) for i in range(1, 41)]
    got = chat_passages(evidence, "Sources  R v B  e4", limit=20)
    assert len(got) == 20
    assert all(p.doc_id == "B" for p in got)                 # B has exactly 20 passages
    assert [p.rank for p in got] == sorted(p.rank for p in got)
    assert chat_passages(evidence, "the overview", limit=3)[0].evidence_id == "e1"


def test_compact_card_keeps_the_one_province_a_federal_case_came_from():
    assert compact_card({"origin": {"provinces": ["ON"], "basis": "appeal"}})["origin"] == "ON"
    assert compact_card({"origin": {"provinces": ["ON", "QC"], "basis": "hearing"}})["origin"] is None
    assert compact_card({})["origin"] is None  # cards before version 4
