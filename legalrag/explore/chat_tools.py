"""Actions the chat agent can take, as plain async functions over ``ChatDeps``.

Both chat modes use them: in "tools" mode pydantic-ai calls them as tools; in
"router" mode the code calls the one the router picked (chat_agent.py).

Each action updates the shared state for this message (``deps.passages``,
``deps.new_views`` …) and sends an event to the browser through ``deps.emit``,
so the tabs update while the model is still working.  Every action returns a
short text for the model.  Rules that keep answers checkable:

* sources: only passages the app retrieved (e1, e2 …); new ones continue the ids;
* graphs: built by the existing view builders; items without a source are hidden;
* numbers in charts come from code (stats.py, charts.py), never from the model.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from legalrag.explore import cases, chart_design, charts, stats, views, who_won
from legalrag.explore.authority import weight_text
from legalrag.explore.profile import UserProfile, filter_province, profile_options
from legalrag.explore.schemas import Evidence, PlannedView, View, plain_ids
from legalrag.explore.timing import StepClock, StepTimes
from legalrag.explore.trace import Trace
from legalrag.prompts.loader import load_prompt

logger = logging.getLogger(__name__)

GRAPH_KINDS = ("concept_map", "comparison", "legal_test", "rule_hierarchy", "process_flow", "scenario_timeline")
RESULT_LOG_CHARS = 300
CASE_HEAD_CHARS = 1200
CITE_RE = re.compile(r"\[(e\d+(?:\s*,\s*e\d+)*)\]")


@dataclass
class ChatDeps:
    question: str
    profile: UserProfile | None
    passages: list[Evidence]
    shown: list[Evidence]
    policy: dict[str, Any]
    trace: Trace
    emit: Callable[[dict[str, Any]], None]
    engine: Any | None = None
    scope: str = "profile"
    view_count: int = 0
    case_cards: dict[str, dict[str, Any]] = field(default_factory=dict)
    answering_fact: bool = False
    about_sources: bool = False
    said: str = ""
    clock: StepClock | None = None
    searches: int = 0
    actions: int = 0
    asked: dict[str, Any] | None = None
    new_passages: list[Evidence] = field(default_factory=list)
    new_views: list[View] = field(default_factory=list)
    won: dict[str, int] = field(default_factory=dict)
    log: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.clock is None:
            self.clock = StepClock(self.emit, times=StepTimes(path=None))

    @property
    def province(self) -> str | None:
        """The province the weight of each source is judged for."""
        return filter_province(self.profile.province) if self.profile else None

    @property
    def valid_ids(self) -> set[str]:
        return {p.evidence_id for p in self.passages}

    @property
    def prompt_passages(self) -> list[Evidence]:
        """What the model sees: the shown passages plus this message's search results."""
        return self.shown + self.new_passages

    def by_id(self, ids: list[str] | None) -> list[Evidence]:
        if not ids:
            return list(self.passages)
        wanted = set(plain_ids(ids))
        return [p for p in self.passages if p.evidence_id in wanted]

    def next_index(self) -> int:
        nums = [int(p.evidence_id[1:]) for p in self.passages if p.evidence_id[1:].isdigit()]
        return max(nums, default=0) + 1


def load_case_cards(engine: Any | None, doc_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Case cards for *doc_ids* from the engine's cards index; {} without an engine or index."""
    client = getattr(engine, "os_client", None)
    if client is None or not doc_ids:
        return {}
    index = load_prompt("explore_policy")["cases"]["cards_index"]
    return cases.load_cards(client, index, sorted(set(doc_ids)))


def _province_label(code: str) -> str:
    return next((p["label"] for p in profile_options()["provinces"] if p["code"] == code), code)


def _limit_reached(deps: ChatDeps) -> str | None:
    if deps.actions >= deps.policy["max_tool_calls"]:
        return "Action limit for this message reached. Answer now with the sources you have."
    deps.actions += 1
    return None


_ACTION: ContextVar[dict[str, Any] | None] = ContextVar("chat_action", default=None)


def _status(deps: ChatDeps, tool: str, message: str) -> str:
    """The action's real work starts now: open its step (closed by ``_timed``). Returns the step's id."""
    step_id = deps.clock.start(tool, message)
    if (action := _ACTION.get()) is not None:
        action["steps"].append(step_id)
    return step_id


def _timed(tool: str) -> Callable[[Callable[..., Awaitable[str]]], Callable[..., Awaitable[str]]]:
    """Close the action's step when it returns; a step whose action failed is not used for estimates."""

    def wrap(fn: Callable[..., Awaitable[str]]) -> Callable[..., Awaitable[str]]:
        @functools.wraps(fn)
        async def run(deps: ChatDeps, *args: Any, **kwargs: Any) -> str:
            action: dict[str, Any] = {"steps": [], "ok": True}
            token = _ACTION.set(action)
            done = False
            try:
                result = await fn(deps, *args, **kwargs)
                done = True
                return result
            finally:
                _ACTION.reset(token)
                for step_id in action["steps"]:
                    deps.clock.end(step_id, ok=done and action["ok"])

        return run

    return wrap


def _record(deps: ChatDeps, tool: str, args: dict[str, Any], result: str, ok: bool = True) -> None:
    if not ok and (action := _ACTION.get()) is not None:
        action["ok"] = False
    deps.log.append({"tool": tool, "args": args, "ok": ok, "result": result[:RESULT_LOG_CHARS]})


def passages_text(passages: list[Evidence], max_chars: int, province: str | None = None) -> str:
    """The passages as the model reads them; the header ends with the source's weight for *province*."""
    lines = []
    for p in passages:
        head = " · ".join(str(x) for x in (p.citation, p.case_name, p.court, p.jurisdiction, p.year,
                                           weight_text(p, province)) if x)
        lines.append(f"[{p.evidence_id}] {head}\n{p.text.strip()[:max_chars]}")
    return "\n\n".join(lines)



def province_code(text: str | None) -> str | None:
    """"Ontario" / "ON" / "federal" / "all of Canada" → "ON" / "federal" / "all"; unknown → ValueError."""
    if not text or not text.strip():
        return None
    t = text.strip().lower()
    if t in {"all", "canada", "all of canada", "everywhere", "national"}:
        return "all"
    if t in {"federal", "fed", "federal courts"}:
        return "federal"
    for p in profile_options()["provinces"]:
        if p.get("all_of_canada"):
            continue
        if t in {p["code"].lower(), p["label"].lower()}:
            return p["code"]
    raise ValueError(text)


def _weak_note(deps: ChatDeps, found: list[Evidence]) -> str:
    """Tell the model when the new passages only loosely match (reranker score below the policy line)."""
    line = deps.policy.get("weak_match_score")
    scores = [p.rerank_score for p in found if p.rerank_score is not None]
    if line is None or not scores or max(scores) >= line:
        return ""
    return (f"\n\nCoverage warning: these passages match the query only weakly (best match {max(scores):.2f}). "
            "If they do not address the user's situation, say so plainly at the start of the answer.")


@_timed("search_more")
async def search_more(deps: ChatDeps, query: str, province: str | None = None) -> str:
    """Search the corpus again with a new query; new passages get the next ids."""
    args = {"query": query, **({"province": province} if province else {})}
    if (stop := _limit_reached(deps)) is not None:
        return stop
    if deps.searches >= deps.policy["max_searches"]:
        msg = "Search limit for this message reached. Answer with the sources you have."
        _record(deps, "search_more", args, msg, ok=False)
        return msg
    if deps.engine is None:
        msg = "Search is not available right now. Answer with the sources you have."
        _record(deps, "search_more", args, msg, ok=False)
        return msg
    if len(deps.passages) >= deps.policy["max_total_passages"]:
        msg = "This exploration already has the maximum number of sources. Answer with them."
        _record(deps, "search_more", args, msg, ok=False)
        return msg
    try:
        code = province_code(province)
    except ValueError:
        names = ", ".join(p["label"] for p in profile_options()["provinces"] if not p.get("all_of_canada"))
        msg = f"Unknown province “{province}”. Use one of: {names}, federal, or all."
        _record(deps, "search_more", args, msg, ok=False)
        return msg
    deps.searches += 1
    where = "" if not code else (" in all of Canada" if code == "all" else
                                 " in federal courts" if code == "federal" else f" in {_province_label(code)}")
    _status(deps, "search_more", f"Searching again{where}: “{query}”")
    found = await asyncio.to_thread(
        deps.engine.search_passages,
        query,
        deps.profile,
        deps.trace,
        exclude_chunk_ids={p.chunk_id for p in deps.passages if p.chunk_id},
        first_index=deps.next_index(),
        limit=deps.policy["passages_per_search"],
        scope=deps.scope,
        province=code,
    )
    if not found:
        msg = f"No new passages found for “{query}”."
        _record(deps, "search_more", args, msg)
        return msg
    deps.passages.extend(found)
    deps.new_passages.extend(found)
    deps.emit({"event": "evidence_added", "items": [p.model_dump() for p in found]})
    weak = _weak_note(deps, found)
    msg = (f"Found {len(found)} new passages{where} ({found[0].evidence_id}–{found[-1].evidence_id}):\n\n"
           + passages_text(found, deps.policy["prompt_passage_chars"], deps.province) + weak)
    _record(deps, "search_more", args,
            f"{len(found)} passages {found[0].evidence_id}-{found[-1].evidence_id}" + (" (weak match)" if weak else ""))
    return msg


QUESTION_WORDS = 20
MAX_QUESTION_WORDS = 30
_EXAMPLES = re.compile(r",?\s*\(?\b(?:such as|for example|e\.g\.|like)\b[^?]*?(?=\)?\s*,\s*or\s+(?:did|do|does|were|was|had|have|has|is|are|could|can|would|will)\b|\)?\s*\?)\)?", re.I)


def shorten_question(question: str) -> str:
    """Drop an example list ("such as …", "for example …") from a question that is over the word limit."""
    q = " ".join(question.split())
    if len(q.split()) <= MAX_QUESTION_WORDS:
        return q
    return re.sub(r"\s+([,?])", r"\1", _EXAMPLES.sub("", q, count=1)).strip()


@_timed("ask_fact")
async def ask_fact(deps: ChatDeps, question: str, why: str, options: list[str] | None = None) -> str:
    """Ask the user one short question about a fact that decides the answer."""
    args = {"question": question, "why": why, "options": options}
    if deps.asked is not None:
        return "You already asked a question in this message. End your turn now."
    if deps.answering_fact:
        _record(deps, "ask_fact", args, "refused: user just answered a question", ok=False)
        return ("The user has just answered your question. Do not ask another one: answer now with the "
                "facts you have, and say which missing detail could still change the result.")
    if deps.about_sources:
        _record(deps, "ask_fact", args, "refused: the user asked about the sources", ok=False)
        return ("The user asked about the sources, which you can answer now. Answer from the passages, "
                "and say which missing detail could change it.")
    if (stop := _limit_reached(deps)) is not None:
        return stop
    question = shorten_question(question)
    if len(question.split()) > MAX_QUESTION_WORDS:
        _record(deps, "ask_fact", args, "refused: question too long", ok=False)
        return f"That question is too long for the user. Ask again in under {QUESTION_WORDS} words."
    opts = [o.strip() for o in (options or []) if o and o.strip()][:4]
    deps.asked = {"id": f"cf_{uuid.uuid4().hex[:8]}", "question": question.strip(), "why": why.strip(), "options": opts}
    deps.emit({"event": "fact_question", **deps.asked})
    _record(deps, "ask_fact", args, "asked")
    return ("The question is now shown to the user with answer buttons. End your turn: reply with ONE short "
            "sentence saying why this fact matters. Do not answer the legal question yet.")


@_timed("make_graph")
async def make_graph(deps: ChatDeps, kind: str, title: str, focus: str, evidence_ids: list[str] | None = None) -> str:
    """Build one graph from the fixed catalog, from the given (or all) sources."""
    args = {"kind": kind, "title": title, "focus": focus, "evidence_ids": evidence_ids}
    if (stop := _limit_reached(deps)) is not None:
        return stop
    if kind not in GRAPH_KINDS:
        msg = f"Unknown graph kind {kind!r}. Use one of: {', '.join(GRAPH_KINDS)}."
        _record(deps, "make_graph", args, msg, ok=False)
        return msg
    sources = (deps.by_id(evidence_ids) if evidence_ids else []) or deps.prompt_passages
    step = _status(deps, "make_graph", f"Building a {kind.replace('_', ' ')}: {title}")
    deps.clock.progress(step, f"Reading {len(sources)} passages")
    ctx = views.prompt_context(deps.question, deps.profile, views.format_evidence(sources, len(sources)))
    planned = PlannedView(kind=kind, title=title, purpose=focus, focus=focus, why_useful="Requested in chat.")
    try:
        view = await asyncio.wait_for(
            views.build_adhoc(planned, deps.view_count + len(deps.new_views), ctx, deps.valid_ids | {"q"}, deps.trace,
                              on_part=lambda n, name: deps.clock.progress(step, f"{n} part{'s' if n != 1 else ''} so far: {name}")),
            timeout=deps.policy["graph_timeout_s"],
        )
    except Exception as exc:  # noqa: BLE001
        msg = f"The graph could not be built ({exc.__class__.__name__}). Tell the user and answer in text."
        _record(deps, "make_graph", args, msg, ok=False)
        return msg
    if not view.audit.get("backed_items"):
        msg = "The graph had no items backed by sources, so it is not shown. Answer in text instead."
        _record(deps, "make_graph", args, msg, ok=False)
        return msg
    view.view_id = f"chat_{deps.view_count + len(deps.new_views) + 1}"
    view.source = "chat"
    deps.new_views.append(view)
    deps.emit({"event": "view_added", "view": view.model_dump()})
    msg = (f"Graph “{title}” ({kind}) is now shown to the user in the From chat tab "
           f"({view.audit['backed_items']} items with sources, {view.audit['unbacked_items']} hidden). "
           "Briefly say what it shows; do not repeat it item by item.")
    _record(deps, "make_graph", args, f"{view.view_id} backed={view.audit['backed_items']}")
    return msg


@_timed("make_chart")
async def make_chart(deps: ChatDeps, field_name: str, chart: str | None = None, split_by: str | None = None,
                     evidence_ids: list[str] | None = None) -> str:
    """Count the distinct cases behind the sources by one field (optionally split by a second) and draw a chart.

    The model picks what to count and may ask for a chart type; code counts the cases, picks a form
    the counts can carry (charts.fit_type) and builds the title from the fields.  With too few cases
    nothing is drawn and the model answers with the counts in words.
    """
    args = {"field": field_name, "chart": chart, "evidence_ids": evidence_ids,
            **({"split_by": split_by} if split_by else {})}
    if any(v.kind == "stats_chart" for v in deps.new_views):
        msg = "One chart per message: a chart is already shown. Answer now."
        _record(deps, "make_chart", args, msg, ok=False)
        return msg
    if (stop := _limit_reached(deps)) is not None:
        return stop
    try:
        chart_type = charts.choose_type(chart, field_name, split_by)
    except charts.ChartError as exc:
        msg = f"Chart not drawn: {exc}."
        _record(deps, "make_chart", args, msg, ok=False)
        return msg
    sources = deps.by_id(evidence_ids) or list(deps.passages)
    _status(deps, "make_chart", f"Counting cases by {stats.field_label(field_name).lower()}"
            + (f" and {stats.field_label(split_by).lower()}" if split_by else ""))
    deps.case_cards.update(load_case_cards(deps.engine, [p.doc_id for p in sources if p.doc_id not in deps.case_cards]))
    try:
        if split_by:
            result = stats.cross_counts(sources, field_name, split_by, deps.case_cards)
        else:
            result = stats.case_counts(sources, field_name, deps.case_cards)
    except ValueError as exc:
        msg = f"{exc}. Fields that do not exist cannot be counted: tell the user this data is not available."
        _record(deps, "make_chart", args, msg, ok=False)
        return msg
    text = stats.counts_text(result)
    deps.won = who_won.counts(result) or deps.won
    if (reason := charts.too_few(result)) is not None:
        _record(deps, "make_chart", {**args, "drawn": None}, f"no chart ({reason}): {text}")
        return (f"No chart drawn: {reason}, which reads better as a sentence. Say the counts in words "
                f"(quote these numbers, do not compute your own): {text}")
    chart_type = charts.fit_type(chart_type, result)
    vega = charts.build(result, chart_type)
    index = deps.view_count + len(deps.new_views) + 1
    view = View(
        view_id=f"chat_{index}",
        kind="stats_chart",
        source="chat",
        title=vega["title"],
        description=(f"{result['total_cases']} distinct {result['noun']}s in this exploration's sources, "
                     "counted by code."),
        renderer="vega",
        spec={**stats.public(result), "chart": chart_type, "vega_lite": vega},
        audit={"backed_items": len(result["bars"]), "unbacked_items": 0},
    )
    deps.new_views.append(view)
    deps.emit({"event": "view_added", "view": view.model_dump()})
    _record(deps, "make_chart", {**args, "drawn": chart_type}, text)
    return (f"Chart “{view.title}” is now shown in the From chat tab. Exact counts (quote these numbers, "
            f"do not compute your own): {text}")


@_timed("design_chart")
async def design_chart(deps: ChatDeps, x: str, y: str | None = None, color: str | None = None,
                       size: str | None = None, mark: str | None = None, stat: str | None = None,
                       evidence_ids: list[str] | None = None) -> str:
    """Draw a chart the model composed from per-case fields (chart_design.py).

    The model picks the fields, the mark and a statistic; code computes every value, draws it in the
    site's style and titles it.  A design that cannot be drawn returns the reason, so the model can
    change it once or answer in words.
    """
    args = {k: v for k, v in {"x": x, "y": y, "color": color, "size": size, "mark": mark, "stat": stat,
                              "evidence_ids": evidence_ids}.items() if v}
    if any(v.kind == "stats_chart" for v in deps.new_views):
        msg = "One chart per message: a chart is already shown. Answer now."
        _record(deps, "design_chart", args, msg, ok=False)
        return msg
    if (stop := _limit_reached(deps)) is not None:
        return stop
    sources = deps.by_id(evidence_ids) or list(deps.passages)
    fields = [chart_design.FIELDS[f][0].lower() for f in (x, y, color, size) if f in chart_design.FIELDS]
    _status(deps, "design_chart", "Drawing " + (" and ".join(fields[:2]) or "a chart"))
    deps.case_cards.update(load_case_cards(deps.engine, [p.doc_id for p in sources if p.doc_id not in deps.case_cards]))
    table = chart_design.case_table(sources, deps.case_cards)
    try:
        chart = chart_design.design(table, chart_design.Design(
            x=x, y=y or None, color=color or None, size=size or None, mark=mark or "auto", stat=stat or None))
    except chart_design.DesignError as exc:
        msg = f"Chart not drawn: {exc}."
        _record(deps, "design_chart", args, msg, ok=False)
        return msg
    view = View(
        view_id=f"chat_{deps.view_count + len(deps.new_views) + 1}",
        kind="stats_chart",
        source="chat",
        title=chart["title"],
        description=f"{chart['total_cases']} distinct cases in this exploration's sources, computed by code.",
        renderer="vega",
        spec={"chart": chart["mark"], "designed": True, "total_cases": chart["total_cases"], "from_cards": True,
              "note": chart["note"], "bars": [], "vega_lite": chart["vega_lite"]},
        audit={"backed_items": chart["total_cases"], "unbacked_items": 0},
    )
    deps.new_views.append(view)
    deps.emit({"event": "view_added", "view": view.model_dump()})
    _record(deps, "design_chart", {**args, "drawn": chart["mark"]}, chart["text"])
    return (f"Chart “{view.title}” is now shown in the From chat tab. Exact values (quote these numbers, "
            f"do not compute your own): {chart['text']}")


@_timed("open_case")
async def open_case(deps: ChatDeps, evidence_id: str) -> str:
    """Read more of the case behind one source (text around the passage)."""
    args = {"evidence_id": evidence_id}
    if (stop := _limit_reached(deps)) is not None:
        return stop
    hits = deps.by_id([evidence_id])
    if not hits or deps.engine is None:
        msg = f"Cannot open {evidence_id}: unknown source or reader not available."
        _record(deps, "open_case", args, msg, ok=False)
        return msg
    ev = hits[0]
    _status(deps, "open_case", f"Reading more of {ev.case_name or ev.citation}")
    doc = await asyncio.to_thread(deps.engine.document, ev.doc_id)
    if not doc:
        msg = f"The full text of {evidence_id} is not available."
        _record(deps, "open_case", args, msg, ok=False)
        return msg
    text, n = doc["text"], deps.policy["open_case_chars"]
    start = max(0, (ev.char_start or 0) - n // 2)
    excerpt = text[start:start + n]
    head = text[: min(CASE_HEAD_CHARS, start)] if start > 0 else ""
    msg = (f"More text of {ev.citation or ev.case_name} (cite it as [{evidence_id}]):\n"
           + (f"[beginning]\n{head}\n[...]\n" if head else "") + excerpt)
    _record(deps, "open_case", args, f"{len(excerpt)} chars")
    return msg
