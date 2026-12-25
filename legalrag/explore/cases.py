"""Cases per question: dedup, relevance, bands, generator passages, case cards.

Design: docs/case_views_implementation.md §1–§2.

Rules:

* **A case's relevance is its best passage's rerank score ("MaxP"), never the
  sum.**  Summing would reward long cases (more passages that partly match),
  count overlapping chunks twice, and has no fixed scale.
* **Dedup:** at most ``passages_per_case`` chunks per case are kept, in rerank
  order, so one long case can't fill the evidence.  The best chunk is always
  kept, so dedup never changes a case's relevance.
* **Bands are relative to the question:** with μ and σ the mean and (population)
  standard deviation of *all* rerank scores for the question, a case is
  ``strong`` at ≥ μ + σ, ``related`` at ≥ μ, otherwise ``weak``.  When no score
  reaches μ + σ (most scores near 1), ``strong`` starts halfway between μ and the
  best score.
* **Generator passages** go round-robin over the cases the judge kept (best
  passage of each case, then each case's second, …) so every kept case is
  represented within the limit.

Pure functions except ``load_cards`` (one OpenSearch mget).
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Sequence
from typing import Any, Literal

from legalrag.core.models import RetrievedChunk
from legalrag.explore.schemas import Evidence
from legalrag.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)

Band = Literal["strong", "related", "weak"]

# Card fields the app reads (legalrag/ingestion/case_cards.py); the rest stays in the index.
CARD_FIELDS = [
    "court_level", "outcome", "parties", "word_count", "char_count", "decision_date", "registry",
    "statutes", "cited_cases", "cited_in_corpus", "self_represented", "disposition_hint", "card_version", "origin",
]


def dedup_chunks(ranked: Sequence[RetrievedChunk], per_case: int) -> list[RetrievedChunk]:
    """Keep at most *per_case* chunks per document, preserving rank order."""
    seen: dict[str, int] = {}
    kept = []
    for rc in ranked:
        n = seen.get(rc.chunk.doc_id, 0)
        if n < per_case:
            kept.append(rc)
            seen[rc.chunk.doc_id] = n + 1
    return kept


def relevance_bands(scores: Sequence[float | None]) -> dict[str, float]:
    """Per-question thresholds: ``{"strong": μ + σ, "related": μ}`` over all rerank scores."""
    values = [s or 0.0 for s in scores]
    if not values:
        return {"strong": 1.0, "related": 1.0}
    mu = statistics.fmean(values)
    sigma = statistics.pstdev(values)
    best = max(values)
    strong = mu + sigma if mu + sigma <= best else (mu + best) / 2
    return {"strong": round(strong, 4), "related": round(mu, 4)}


def band(score: float | None, bands: dict[str, float]) -> Band:
    s = score or 0.0
    if s >= bands["strong"]:
        return "strong"
    if s >= bands["related"]:
        return "related"
    return "weak"


def group_cases(evidence: Sequence[Evidence]) -> list[dict[str, Any]]:
    """Passage evidence grouped by document, ordered by best rank.

    Each case: metadata, ``best_rank``, ``relevance`` (best rerank score) and
    ``evidence_ids`` (in rank order).
    """
    docs: dict[str, dict[str, Any]] = {}
    for ev in evidence:
        if ev.kind != "passage" or not ev.doc_id:
            continue
        d = docs.get(ev.doc_id)
        if d is None:
            d = docs[ev.doc_id] = {
                "doc_id": ev.doc_id,
                "citation": ev.citation,
                "case_name": ev.case_name,
                "court": ev.court,
                "court_abbrev": ev.court_abbrev,
                "court_level": ev.court_level,
                "jurisdiction": ev.jurisdiction,
                "year": ev.year,
                "doc_type": ev.doc_type,
                "url": ev.url,
                "best_rank": ev.rank,
                "relevance": ev.rerank_score,
                "evidence_ids": [],
            }
        d["evidence_ids"].append(ev.evidence_id)
        if (ev.rerank_score or 0.0) > (d["relevance"] or 0.0):
            d["relevance"] = ev.rerank_score
    return sorted(docs.values(), key=lambda d: d["best_rank"] or 0)


def generator_passages(
    doc_ids: Sequence[str], cases: Sequence[dict[str, Any]], evidence: Sequence[Evidence], limit: int
) -> list[Evidence]:
    """Round-robin passages of *doc_ids* (in that order): every case's best, then second, … up to *limit*."""
    by_id = {e.evidence_id: e for e in evidence}
    ids_of = {c["doc_id"]: c["evidence_ids"] for c in cases}
    queues = [list(ids_of.get(d, [])) for d in doc_ids]
    out: list[Evidence] = []
    depth = 0
    while len(out) < limit and any(len(q) > depth for q in queues):
        for q in queues:
            if len(q) > depth and len(out) < limit:
                out.append(by_id[q[depth]])
        depth += 1
    return out


def compact_card(source: dict[str, Any], question_ids: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
    """The card fields the UI uses, trimmed.

    * ``statutes``: every statute the card keeps (≤15), ranked by mentions +
      references, as ``{"key", "label"}``; the key ("name|jurisdiction") is what
      the Case profile's "statutes in common" chart counts and filters on.
    * ``origin``: the province a federal case came from; None when there is no single one.
    * ``cited_count``: neutral citations found in the text.
    * ``cites``: doc_ids of *this question's* cases the card cites (the corpus
      links limited to ``question_ids``), for the "most cited" list and the
      reader's cites / cited-by panel.
    """
    card = {k: source.get(k) for k in CARD_FIELDS if k not in ("statutes", "cited_cases", "cited_in_corpus")}
    statutes = sorted(source.get("statutes") or [],
                      key=lambda s: -((s.get("mentions") or 0) + (s.get("references") or 0)))
    card["statutes"] = [{"key": s.get("key") or s["name"], "label": s.get("label") or s["name"]} for s in statutes]
    provinces = (source.get("origin") or {}).get("provinces") or []
    card["origin"] = provinces[0] if len(provinces) == 1 else None
    card["cited_count"] = len(source.get("cited_cases") or [])
    card["cites"] = [d for d in source.get("cited_in_corpus") or [] if d in question_ids]
    return card


_missing_warned: set[str] = set()


def load_cards(client: OpenSearchClient, index: str, doc_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """``{doc_id: compact card}`` from the cards index; ``{}`` (one warning) if it's missing."""
    if not doc_ids:
        return {}
    try:
        found = client.mget(index, list(doc_ids), includes=CARD_FIELDS)
    except Exception as exc:  # noqa: BLE001 — cards are optional; the run goes on without them
        if index not in _missing_warned:
            _missing_warned.add(index)
            logger.warning("Case cards unavailable (index '%s': %s); views show no card data.", index, exc)
        return {}
    ids = frozenset(doc_ids)
    return {doc_id: compact_card(src, ids) for doc_id, src in found.items()}
