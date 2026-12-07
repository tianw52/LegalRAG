"""Case judge: LLM rerank of the top cases before the views are built.

Pipeline position (docs/case_views_implementation.md §1): after the cross-encoder
rerank and dedup, the top ``candidates`` cases (by best passage score; the
default covers every case) are each judged by the LLM on their ≤3 passages.
The views use 10–20 cases (team diagram): every case not judged
``not_relevant``, at most ``keep_max``, topped up to ``keep_min`` with the
next cases in judge order when too few remain.

GPU budget (§3): one short call per case, all in parallel (vLLM batches them);
a fixed JSON schema with the reason written before the label; ``max_tokens``
small.  The reason stays in the trace (it is not shown in the UI while
per-case labelling is on hold, §4).

Order: judge label (on_point, related, background, not_relevant), ties broken
by cross-encoder rank, so a lenient judge falls back to today's order.  A
failed call counts as ``related``: neither promoted nor buried.  If the whole
step times out or every call fails, the result is cross-encoder order with the
first ``keep_max`` cases kept (``fallback`` says why).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from legalrag.explore.schemas import Evidence
from legalrag.explore.trace import Trace
from legalrag.explore.views import run_agent
from legalrag.prompts.loader import load_prompt
from legalrag.utils.llm_agent import build_agent

logger = logging.getLogger(__name__)

Label = Literal["on_point", "related", "background", "not_relevant"]
LABEL_RANK = {"on_point": 0, "related": 1, "background": 2, "not_relevant": 3}
FAILED_RANK = LABEL_RANK["related"]


class CaseJudgement(BaseModel):
    """LLM output for one case.  ``why`` comes first so the label follows a reason."""

    why: str = Field(description="One sentence, at most 25 words.")
    relevance: Label


def user_prompt(question: str, case: dict[str, Any], passages: Sequence[Evidence]) -> str:
    title = " ".join(
        str(x) for x in (case.get("case_name") or case.get("citation"), case.get("citation"),
                         case.get("court"), case.get("year")) if x
    )
    body = "\n\n".join(f"[{p.evidence_id}] {p.text.strip()}" for p in passages)
    return load_prompt("case_judge")["user"].format(question=question, title=title, passages=body)


def _result(order: list[str], kept: list[str], labels: dict[str, str | None],
            fallback: str | None) -> dict[str, Any]:
    return {"order": order, "kept": kept, "labels": labels, "fallback": fallback}


def cross_encoder_order(cases: Sequence[dict[str, Any]], keep_max: int, reason: str) -> dict[str, Any]:
    order = [c["doc_id"] for c in cases]
    return _result(order, order[:keep_max], {}, reason)


def select_kept(judged: Sequence[tuple[str, str | None]], keep_min: int, keep_max: int) -> list[str]:
    """Doc ids for the views from ``(doc_id, label)`` in judge order: not_relevant dropped,
    at most *keep_max*, topped up to *keep_min* with the next judged cases."""
    relevant = [d for d, lab in judged if lab != "not_relevant"][:keep_max]
    if len(relevant) < keep_min:
        extra = [d for d, _ in judged if d not in relevant][: keep_min - len(relevant)]
        relevant += extra
    order = {d: i for i, (d, _) in enumerate(judged)}
    return sorted(relevant, key=order.__getitem__)


async def judge_cases(
    question: str,
    cases: Sequence[dict[str, Any]],
    evidence: Sequence[Evidence],
    cfg: dict[str, Any],
    trace: Trace | None = None,
) -> dict[str, Any]:
    """Judge the top ``cfg["candidates"]`` cases; return ``{order, kept, labels, fallback}``.

    *cases* come from ``cases.group_cases`` (best rank first).  ``order`` lists
    every case's doc_id: judged ones in judge order, then the rest by rank.
    """
    keep_min, keep_max = cfg["keep_min"], cfg["keep_max"]
    candidates = list(cases[: cfg["candidates"]])
    rest = [c["doc_id"] for c in cases[cfg["candidates"]:]]
    if not candidates:
        return _result([], [], {}, None)

    by_id = {e.evidence_id: e for e in evidence}
    agent = build_agent(CaseJudgement, load_prompt("case_judge")["system"],
                        model=cfg.get("model"), max_tokens=cfg["max_tokens"])

    async def one(case: dict[str, Any]) -> str | None:
        passages = [by_id[i] for i in case["evidence_ids"]]
        label = f"judge:{case.get('citation') or case['doc_id']}"
        try:
            out: CaseJudgement = await run_agent(agent, user_prompt(question, case, passages), trace, label)
        except Exception as exc:  # noqa: BLE001 — one failed case must not stop the others
            logger.warning("Case judge failed for %s: %r", case["doc_id"], exc)
            return None
        return out.relevance

    try:
        labels = await asyncio.wait_for(asyncio.gather(*(one(c) for c in candidates)),
                                        timeout=cfg["timeout_s"])
    except TimeoutError:
        logger.warning("Case judge timed out after %ss; using cross-encoder order", cfg["timeout_s"])
        return cross_encoder_order(cases, keep_max, f"timed out after {cfg['timeout_s']}s")
    if all(lab is None for lab in labels):
        return cross_encoder_order(cases, keep_max, "every judge call failed")

    ranked = sorted(
        zip(candidates, labels, strict=True),
        key=lambda cl: (FAILED_RANK if cl[1] is None else LABEL_RANK[cl[1]], cl[0]["best_rank"] or 0),
    )
    judged = [c["doc_id"] for c, _ in ranked]
    kept = select_kept([(c["doc_id"], lab) for c, lab in ranked], keep_min, keep_max)
    return _result(judged + rest, kept, {c["doc_id"]: lab for c, lab in ranked}, None)
