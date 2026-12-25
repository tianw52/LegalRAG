"""Turn a legal test as the model writes it (questions with a yes and a no) into the tree the page draws."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any

from legalrag.explore.schemas import DecisionNode, FactLink, LegalAnswer, LegalQuestion, LegalTestOutput, YesFollows

_ANSWER = re.compile(r"^(?:yes|no)(?:\s*[:,;.](?!\d)\s*|\s+[–-]\s+)", re.I)
_ONWARD = re.compile(r"(?:proceed|continue|go|move|turn) (?:on |next )?(?:to|with)\b", re.I)
EITHER = "Either way"


async def turn_reversed(test: LegalTestOutput, ask: Callable[[str, str, str], Awaitable[YesFollows]]) -> list[str]:
    """Swap the two answers of a question when the model wrote them the wrong way round; returns the ids swapped.

    *ask* gets a question and its two answers without saying which is which, and says which one
    belongs to yes.  Only a question with a result is asked about (with two further questions either
    order can be right), in both orders, and it is swapped only when both replies agree.
    """
    by_id = {q.id: q for q in reversed(test.questions)}

    def shown(q: LegalQuestion, answer: LegalAnswer) -> str:
        following = by_id.get(answer.next or "")
        if following and q.yes.next != q.no.next:
            return f"Next question: {following.question}"
        return f"Result: {_ANSWER.sub('', answer.result.strip())}. {answer.detail}".strip() if (answer.result or "").strip() else ""

    async def reversed_(q: LegalQuestion) -> bool:
        yes, no = shown(q, q.yes), shown(q, q.no)
        if not yes or not no or yes == no or not (yes.startswith("Result") or no.startswith("Result")):
            return False
        first, second = await asyncio.gather(ask(q.question, yes, no), ask(q.question, no, yes))
        return first.yes == "B" and second.yes == "A"

    turned = [q for q, wrong in zip(test.questions, await asyncio.gather(*map(reversed_, test.questions)), strict=True) if wrong]
    for q in turned:
        q.yes, q.no = q.no, q.yes
    return [q.id for q in turned]


def tree_items(test: LegalTestOutput) -> list[DecisionNode]:
    """The nodes from the first question on.  A question no answer leads to is left out."""
    by_id = {q.id: q for q in reversed(test.questions)}
    items: list[DecisionNode] = []
    placed: set[str] = set()

    def follow(next_id: str | None) -> LegalQuestion | None:
        """The question that comes next, past any that lead to one and the same question."""
        q, seen = by_id.get(next_id or ""), set()
        while q and q.id not in seen and not _decides(q) and q.yes.next in by_id and q.yes.next not in placed:
            seen.add(q.id)
            q = by_id[q.yes.next]
        return q

    def place(q: LegalQuestion, parent: str | None, answer: str | None) -> None:
        placed.add(q.id)
        node = DecisionNode(id=q.id, parent=parent, label=_ANSWER.sub("", q.question), node_type="question",
                            edge_label=answer, detail=q.detail, evidence_ids=list(q.evidence_ids))
        items.append(node)
        after = {"Yes": follow(q.yes.next), "No": follow(q.no.next)}
        both = after["Yes"] if after["Yes"] is after["No"] else None
        if both and both.id in placed:
            both = None
        for word, branch in (("Yes", q.yes), ("No", q.no)):
            following = None if both else after[word]
            if following and not _decides(following) and _result(following.yes):
                following, branch = None, _same_end(following)
            result = _result(branch)
            if following and following.id not in placed:
                if result:
                    node.detail = f"{node.detail} With {word.lower()}: {result.rstrip('.')}.".strip()
                    node.evidence_ids += [i for i in branch.evidence_ids if i not in node.evidence_ids]
                place(following, q.id, word)
            elif following or result:
                items.append(_end(q, word, branch, following))
        if both:
            place(both, q.id, EITHER)

    if test.questions:
        place(follow(test.questions[0].id), None, None)
    return items


def link_facts(items: list[dict[str, Any]], links: list[FactLink], fact_ids: set[str]) -> int:
    """Note on each question which fact it asks about (in place); returns how many were linked.

    A fact belongs to one question at most: the page keeps one answer for both.
    """
    questions = {n["id"]: n for n in items if n["node_type"] == "question"}
    used: set[str] = set()
    for link in links:
        node = questions.get(link.question_id)
        if node is None or node.get("fact_id") or link.fact_id not in fact_ids or link.fact_id in used:
            continue
        used.add(link.fact_id)
        node["fact_id"], node["fact_answer"] = link.fact_id, link.when_true
    return len(used)


def _decides(q: LegalQuestion) -> bool:
    """False when yes and no lead to the same thing: such a question tells the reader nothing."""
    yes, no = ((b.next or None, _result(b).rstrip(".").lower()) for b in (q.yes, q.no))
    return yes != no


def _same_end(q: LegalQuestion) -> LegalAnswer:
    """The one result of a question that ends the same way for yes and no."""
    return q.yes.model_copy(update={"detail": " ".join(filter(None, (q.detail, q.yes.detail))),
                                    "evidence_ids": list(dict.fromkeys(q.evidence_ids + q.yes.evidence_ids + q.no.evidence_ids))})


def _result(branch: LegalAnswer) -> str:
    """The result of an answer, without "Yes:" and without "Proceed to the next step"."""
    result = _ANSWER.sub("", (branch.result or "").strip())
    return "" if branch.next and _ONWARD.match(result) else result


def _end(q: LegalQuestion, word: str, branch: LegalAnswer, asked: LegalQuestion | None) -> DecisionNode:
    """The result of an answer, or a pointer to a question that already has its place in the tree, or both."""
    result = _result(branch)
    if asked and result:
        label, detail, ids = result, f"{branch.detail} Then go to the question: {asked.question}".strip(), branch.evidence_ids
    elif asked:
        label, detail, ids = f"Go to the question: {asked.question}", "", asked.evidence_ids
    else:
        label, detail, ids = result, branch.detail, branch.evidence_ids
    return DecisionNode(id=f"{q.id}_{word.lower()}", parent=q.id, label=label[:1].upper() + label[1:], node_type="outcome",
                        outcome=branch.outcome if result else None, edge_label=word, detail=detail, evidence_ids=ids)
