"""Schemas for the exploration engine.

Two groups:
  * LLM output schemas — what each view-generation call must return.  Field
    names match Demo/js/viz-renderers.js so the specs render unchanged.
    Field descriptions are sent to the LLM as part of the JSON schema.
  * API models — evidence, documents and the view envelope streamed to the UI.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field


def plain_ids(ids: list[str]) -> list[str]:
    """Evidence ids as the app writes them: models also write "[e1]" and "e1, e4"."""
    parts = (part.strip(" []()\"'") for i in ids for part in i.split(","))
    return list(dict.fromkeys(p for p in parts if p))


def without_blanks(questions: list[str]) -> list[str]:
    """Questions a reader can use as they are; "... my reason, such as [insert reason]" is not one."""
    return [q for q in questions if not re.search(r"\[[^\]]*\]|_{3,}", q)]


Questions = Annotated[list[str], AfterValidator(without_blanks)]
EvidenceIds = Annotated[list[str], AfterValidator(plain_ids)]
_EV_DESC = 'Evidence ids supporting this item, e.g. ["e1", "e4"], or ["q"] if only from the question.'


# ── API models ────────────────────────────────────────────────────────────────


class Evidence(BaseModel):
    """One retrieved passage the views can cite (e1..eN), or the question (q)."""

    evidence_id: str
    kind: Literal["passage", "question"] = "passage"
    text: str
    rank: int | None = None
    rerank_score: float | None = None
    chunk_id: str | None = None
    doc_id: str | None = None
    citation: str | None = None
    case_name: str | None = None
    court: str | None = None
    court_abbrev: str | None = None
    court_level: str | None = None
    jurisdiction: str | None = None
    year: int | None = None
    doc_type: str | None = None
    url: str | None = None
    char_start: int | None = None
    char_end: int | None = None


class View(BaseModel):
    """Envelope for every view streamed to the UI.

    ``kind`` selects the React component; for agent-built views ``renderer``
    names the Demo renderer type and ``spec`` is passed to it unchanged.
    """

    view_id: str
    kind: str
    source: Literal["builtin", "llm", "agent", "chat"]
    title: str
    description: str = ""
    renderer: str | None = None
    spec: dict[str, Any] = Field(default_factory=dict)
    audit: dict[str, Any] = Field(default_factory=dict)


# ── LLM output: query rewrite (prompt: formulator.yaml) ───────────────────────


class QueryRewriteOutput(BaseModel):
    """Search-ready rewrite of the user's question."""

    reformulated_query: str = Field(
        description="Concise, precise version of the question optimised for semantic search."
    )
    lexical_keywords: list[str] = Field(
        default_factory=list,
        description="Legal terms and keywords for BM25 retrieval.",
    )
    court_filter: str | None = Field(
        default=None,
        description="Exact court name filter; null when not specified.",
    )
    citation_filter: str | None = Field(
        default=None,
        description="Neutral citation filter, only if the question itself contains one; otherwise null.",
    )
    date_from: str | None = Field(
        default=None,
        description="Start of date range in YYYY-MM-DD format; null when not specified.",
    )
    date_to: str | None = Field(
        default=None,
        description="End of date range in YYYY-MM-DD format; null when not specified.",
    )


# ── LLM output: fact toggles (pre-defined view) ───────────────────────────────


class Fact(BaseModel):
    # No id field: small models fill it with the status ("stated", "unknown"), so ids
    # collide and the UI toggles every fact with that status at once.  views.fact_toggle
    # assigns f1..fN instead.
    text: str = Field(description="The fact, one short sentence.")
    status: Literal["stated", "assumed", "unknown"] = Field(
        description="stated = user said it; assumed = implied; unknown = decisive but not mentioned."
    )
    why_it_matters: str = Field(description="One sentence: why the sources treat this fact as relevant.")
    if_changed: str = Field(description="One sentence: what changes if this fact were different or false.")
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class FactToggleOutput(BaseModel):
    key_question: str = Field(description="The central legal question, phrased neutrally.")
    facts: list[Fact]


# ── LLM output: planner ───────────────────────────────────────────────────────

AdHocKind = Literal[
    "concept_map", "comparison", "legal_test", "rule_hierarchy", "process_flow", "scenario_timeline"
]


class PlannedView(BaseModel):
    kind: AdHocKind
    title: str = Field(description="Short title shown above the view.")
    purpose: str = Field(description="One sentence to the reader (\"you\"): what this view shows.")
    focus: str = Field(description="What the view should contain.")
    why_useful: str = Field(description="One sentence to the reader: what this view adds beyond the built-in views.")


class ExplorationPlan(BaseModel):
    topic: str = Field(description="Topic in 2-6 words.")
    orientation: str = Field(description="At most two neutral sentences describing what the sources cover.")
    extra_views_reason: str = Field(
        description="One sentence to the reader: why these extra views were chosen, or why none would help."
    )
    views: list[PlannedView] = Field(
        description="0 to the stated maximum extra views from the catalog; empty if none would add value."
    )
    follow_up_questions: Questions = Field(description="3-5 questions the user could explore next.")
    lawyer_questions: Questions = Field(
        default_factory=list,
        description="3-4 questions the user could ask a lawyer about their own situation, in the user's voice.",
    )


# ── LLM output: ad-hoc builders (one per catalog kind) ────────────────────────


class NetworkNode(BaseModel):
    id: str
    label: str = Field(description="Short label, max ~4 words.")
    entity_type: Literal["doctrine", "party", "plaintiff", "defendant", "third_party", "actor", "entity"]
    layer: int = Field(description="0 central issue, 1 rules, 2 cases/statutes, 3 parties/facts.")
    description: str
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class NetworkEdge(BaseModel):
    source: str = Field(description="Node id.")
    target: str = Field(description="Node id.")
    relation: str = Field(description="Short verb phrase.")
    description: str
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class ConceptMapOutput(BaseModel):
    nodes: list[NetworkNode]
    edges: list[NetworkEdge]


class MatrixCell(BaseModel):
    id: str
    row: str
    column: str = Field(description='A yes/no question about the row, max ~5 words, e.g. "Delay excused?".')
    value: Literal["Yes", "No", "Maybe", "Likely", "Fails", "Missing", "N/A"]
    description: str
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class ComparisonOutput(BaseModel):
    items: list[MatrixCell]


class LegalAnswer(BaseModel):
    """What one answer to a question of a legal test means, and which question comes next."""
    next: str | None = Field(description="Id of the question that comes next after this answer; null when the test ends here.")
    result: str | None = Field(description="What follows from this answer, max ~10 words; null when it only leads to the next question.")
    outcome: Literal["allowed", "prohibited", "conditional"] | None = Field(description="Only with a result.")
    detail: str = Field(description="With a result: the reason, 1-2 sentences. Else empty.")
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class LegalQuestion(BaseModel):
    id: str
    question: str = Field(description="One question that is answered with yes or no, max ~15 words.")
    detail: str = Field(description="What the sources say about this question, 1-2 sentences.")
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)
    yes: LegalAnswer
    no: LegalAnswer


class YesFollows(BaseModel):
    """Which of two texts belongs to the answer yes (legal_test.turn_reversed)."""
    yes_means: str = Field(description="What a yes to the question means for the case, max 20 words.")
    yes: Literal["A", "B", "unclear"]


class FactLink(BaseModel):
    """A question of a legal test that asks about one of the facts on the page."""
    question_id: str
    fact_id: str = Field(description='Id of the fact, e.g. "f3".')
    when_true: Literal["yes", "no"] = Field(description="The answer to the question when the fact is true.")


class FactLinksOutput(BaseModel):
    links: list[FactLink] = Field(description="Empty when no question asks about a fact.")


class LegalTestOutput(BaseModel):
    """A legal test as the model writes it.  Both answers stand next to their question: with one flat list
    of tree nodes, models often put a Yes or No on the wrong branch.  legal_test.tree_items makes the tree."""
    questions: list[LegalQuestion]


class DecisionNode(BaseModel):
    """One node of the tree the page draws."""
    id: str
    parent: str | None = Field(description="Parent node id; null for the root.")
    label: str
    node_type: Literal["question", "outcome"]
    outcome: Literal["allowed", "prohibited", "conditional"] | None = None
    edge_label: str | None = Field(default=None, description="The answer to the parent's question that leads here.")
    fact_id: str | None = Field(default=None, description="The fact (fact_toggle view) this question asks about.")
    fact_answer: Literal["yes", "no"] | None = Field(default=None, description="The answer when that fact is true.")
    detail: str = ""
    evidence_ids: EvidenceIds


class RuleNode(BaseModel):
    id: str
    parent: str | None = Field(description="Parent node id; null for the root.")
    label: str = Field(description="Short label, max ~6 words.")
    category: Literal["grant", "right", "condition", "restriction", "exception"]
    detail: str
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class RuleHierarchyOutput(BaseModel):
    items: list[RuleNode]


class FlowStage(BaseModel):
    id: str
    label: str = Field(description="Short stage name.")
    location_name: str = Field(description="Same as label (display field).")
    category: Literal["location"] = "location"
    description: str
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class FlowEdge(BaseModel):
    source: str
    target: str
    relation: str
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class ProcessFlowOutput(BaseModel):
    items: list[FlowStage]
    flow_edges: list[FlowEdge]


class TimelineEvent(BaseModel):
    id: str
    date_label: str = Field(description="Display date; may be relative.")
    event: str = Field(description="Short event title.")
    category: Literal["event", "legal"]
    description: str
    evidence_ids: EvidenceIds = Field(description=_EV_DESC)


class ScenarioTimelineOutput(BaseModel):
    items: list[TimelineEvent]


ADHOC_OUTPUTS: dict[str, type[BaseModel]] = {
    "concept_map": ConceptMapOutput,
    "comparison": ComparisonOutput,
    "legal_test": LegalTestOutput,
    "rule_hierarchy": RuleHierarchyOutput,
    "process_flow": ProcessFlowOutput,
    "scenario_timeline": ScenarioTimelineOutput,
}
