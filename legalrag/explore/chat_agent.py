"""The chat agent: picks actions (chat_tools.py) and writes the reply.

Two modes, chosen by ``chat.mode`` in explore_policy.yaml:

* ``tools``  — pydantic-ai tool calling: the model may chain up to
  ``chat.max_tool_calls`` actions in one message (e.g. search again, then build
  a comparison), then answers.  Needs a server with tool calling enabled
  (vLLM: ``--enable-auto-tool-choice --tool-call-parser …``).
* ``router`` — fallback for models/servers without tool calling: one structured
  call picks ONE action, code runs it, a second call writes the answer.

Prompts: ``chat_agent`` and ``chat_router`` in legalrag/prompts/explore_views.yaml.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, Tool
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import UsageLimits

from legalrag.explore import answer_text, chart_design, charts, chat_tools, stats, views
from legalrag.explore.chat_tools import ChatDeps
from legalrag.prompts.loader import load_prompt
from legalrag.utils import llm_agent

GraphKind = Literal[chat_tools.GRAPH_KINDS]
StatsField = Literal[tuple(stats.METADATA_FIELDS | stats.CARD_FIELDS)]
ChartType = Literal[charts.CHART_TYPES]
CaseField = Literal[tuple(chart_design.FIELDS)]
NumberField = Literal[tuple(f for f, (_, kind) in chart_design.FIELDS.items() if kind == "number")]
Mark = Literal[chart_design.MARKS]
Stat = Literal[chart_design.STATS]
logger = logging.getLogger(__name__)



async def search_more(ctx: RunContext[ChatDeps], query: str, province: str | None = None) -> str:
    """Search the legal corpus again when the current sources do not cover the user's message
    (a new topic, a narrower issue, another kind of case, another province). New passages are added
    to the sources.

    Args:
        query: A short, specific search query in plain legal language.
        province: Only when the user asks about another province or all of Canada: the province name
            (e.g. "Ontario"), "federal", or "all". Omit to search the user's own jurisdiction.
    """
    return await chat_tools.search_more(ctx.deps, query, province)


async def ask_fact(ctx: RunContext[ChatDeps], question: str, why: str, options: list[str] | None = None) -> str:
    """Ask the user ONE short question when a fact they have not given decides the answer
    (for example a date, their province, whether they had a contract). End your turn after this.

    Args:
        question: The question to the user, at most 20 words.
        why: One sentence: why this fact changes the answer, per the sources.
        options: 2-4 short answer choices, if the answer is one of a few options.
    """
    return await chat_tools.ask_fact(ctx.deps, question, why, options)


async def make_graph(
    ctx: RunContext[ChatDeps], kind: GraphKind, title: str, focus: str, evidence_ids: list[str] | None = None
) -> str:
    """Build a diagram when the user asks to compare, map, or see steps or structure.
    Kinds: comparison (grid of cases/options across criteria), legal_test (decision tree of a test),
    process_flow (steps of a legal process), rule_hierarchy (a rule with its conditions and exceptions),
    concept_map (parties, issues, rules, cases and their links), scenario_timeline (events in order).

    Args:
        kind: One of the kinds above.
        title: Short title, at most 8 words.
        focus: What the diagram must contain (which cases, criteria, steps).
        evidence_ids: The source ids to build it from (e.g. ["e1", "e4"]); omit to use all sources.
    """
    return await chat_tools.make_graph(ctx.deps, kind, title, focus, evidence_ids)


async def make_chart(
    ctx: RunContext[ChatDeps], field: StatsField, chart: ChartType | None = None,
    split_by: StatsField | None = None, evidence_ids: list[str] | None = None, title: str | None = None,
) -> str:
    """Count the distinct cases in the sources by one field and draw a chart, for questions like
    "how many", "which courts", "what years", "how did cases end". Numbers are computed exactly by code.
    With split_by, each category is split by a second field ("outcomes by court level").

    Omit chart: the app picks a form the counts can carry (with few cases a timeline or a table of
    counts, with very few no chart and you answer in words). Ask for a type only when the user names one:
    bar, stacked_bar / grouped_bar / heatmap (need split_by), share (one field split into parts of a
    whole; "pie" or "donut"), line (one count over years), timeline (cases over years, one dot each).
    The app titles the chart from the fields.

    Args:
        field: court, court_abbrev, jurisdiction, year, doc_type; court_level, outcome and succeeded
            (who the result favours) only when the system prompt lists them as available.
        chart: One of the chart types above, or omit.
        split_by: Optional second field (same choices) to split each category by.
        evidence_ids: Limit the count to these sources; omit for all sources.
        title: Not needed (the app titles the chart); accepted so an old-style call still works.
    """
    del title
    return await chat_tools.make_chart(ctx.deps, field, chart, split_by, evidence_ids)


async def design_chart(
    ctx: RunContext[ChatDeps], x: CaseField, y: CaseField | None = None, color: CaseField | None = None,
    size: NumberField | None = None, mark: Mark | None = None, stat: Stat | None = None,
    evidence_ids: list[str] | None = None,
) -> str:
    """Design your own chart from facts about each case, when make_chart (counts by court, year, outcome …)
    cannot show what the user asks: decision length, decisions cited, statutes named, party types,
    relevance, decades, medians, or how two of these relate. You choose the fields and the form;
    code computes every value.

    How to compose it:
    - one mark per case: x and y, one of them a number ("length over time": x=year, y=word_count);
    - a summary per group: x a category, y a number, stat ("typical length by court": x=court_level,
      y=word_count, stat=median);
    - a count or a distribution: x only ("which statutes come up": x=statute; "how long are they": x=word_count);
    - a table of counts: x and y both categories ("who sued whom": x=second_party, y=first_party);
    - a number for each case: x=case, y a number.
    Add color (a category) or size (a number) only when the user asks about that too.

    Number fields: year, word_count, cited_count, relevance. The other fields are categories.

    Args:
        x: The first field.
        y: The second field; omit to count cases.
        color: Optional category shown as colour.
        size: Optional number shown as dot size.
        mark: bar, point, line, heatmap or tick; omit to let the app choose.
        stat: median, mean, min or max of y per x.
        evidence_ids: Limit the chart to these sources; omit for all sources.
    """
    return await chat_tools.design_chart(ctx.deps, x, y, color, size, mark, stat, evidence_ids)


async def open_case(ctx: RunContext[ChatDeps], evidence_id: str) -> str:
    """Read more of the case behind one source when its passage is too short to answer.

    Args:
        evidence_id: The source id, e.g. "e3".
    """
    return await chat_tools.open_case(ctx.deps, evidence_id)


TOOLS = [search_more, ask_fact, make_graph, make_chart, design_chart, open_case]


async def _while_actions_left(ctx: RunContext[ChatDeps], tool: ToolDefinition) -> ToolDefinition | None:
    """Stop offering tools once the message's actions are used up, or after as many turns: a refused call is
    not an action.  Being told "answer now" was not enough for some models (Nemotron 3.5): they kept calling
    until the request limit ended in an error."""
    most = ctx.deps.policy["max_tool_calls"]
    return tool if ctx.deps.actions < most and ctx.run_step <= most else None



class RouterDecision(BaseModel):
    action: Literal["answer", "search_more", "ask_fact", "make_graph", "make_chart", "open_case"] = Field(
        description="The one action to take before answering."
    )
    query: str | None = Field(None, description="search_more: the search query.")
    province: str | None = Field(
        None, description="search_more: another province (name), 'federal' or 'all', only if the user asks.")
    question: str | None = Field(None, description="ask_fact: the question to the user (max 20 words).")
    why: str | None = Field(None, description="ask_fact: why this fact changes the answer.")
    options: list[str] | None = Field(None, description="ask_fact: 2-4 answer choices, if any.")
    kind: GraphKind | None = Field(None, description="make_graph: the diagram kind.")
    title: str | None = Field(None, description="make_graph: short title.")
    focus: str | None = Field(None, description="make_graph: what the diagram must contain.")
    field: StatsField | None = Field(None, description="make_chart: the field to count by.")
    split_by: StatsField | None = Field(None, description="make_chart: optional second field to split by.")
    chart: ChartType | None = Field(None, description="make_chart: chart type; omit to let the app choose.")
    evidence_ids: list[str] | None = Field(
        None, description="make_graph / make_chart: source ids to use; open_case: the one source to read.")


class SentenceCheck(BaseModel):
    """One cited sentence against its passages.  The fields are written in this order: the quote and what is
    missing come before the verdict, so the verdict rests on them."""

    quote: str = Field(description="Exact words of the passages that support the main claim, at most 30; empty when none do.")
    missing: str = Field(description="The most important thing the sentence says that the passages do not; empty when nothing.")
    verdict: Literal["KEEP", "FIX", "DROP"]
    fixed: str = Field(description="For FIX: the sentence corrected to what the passages say. Empty otherwise.")


class UncitedLaw(BaseModel):
    unsupported: list[int] = Field(default_factory=list, description="Numbers of the sentences that state law.")


class Checked(NamedTuple):
    text: str
    removed: list[str]
    corrected: list[dict[str, str]]



def _model_and_settings() -> tuple[OpenAIChatModel, dict[str, Any]]:
    chat_cfg = load_prompt("explore_policy")["chat"]
    return llm_agent.make_model(timeout=chat_cfg.get("llm_timeout_s"), max_tokens=chat_cfg.get("max_output_tokens"))


def history_messages(history: list[tuple[str, str]]) -> list[ModelMessage]:
    msgs: list[ModelMessage] = []
    for role, text in history:
        if role == "user":
            msgs.append(ModelRequest(parts=[UserPromptPart(content=text)]))
        else:
            msgs.append(ModelResponse(parts=[TextPart(content=text)]))
    return msgs


EVIDENCE_MARKER = "\nEvidence:\n"


def system_prompt(deps: ChatDeps, prompt_ctx: dict[str, str], context: str, facts: str, summary: str) -> str:
    fields = ", ".join(stats.available_fields(deps.case_cards))
    base = {k: v for k, v in prompt_ctx.items() if k != "evidence"}
    return load_prompt("explore_views")["chat_agent"]["system"].format(
        **base,
        context=context or "the overview",
        facts=facts or "none yet",
        summary=summary or "none",
        stats_fields=fields,
        max_searches=deps.policy["max_searches"],
        evidence=chat_tools.passages_text(deps.prompt_passages, deps.policy["prompt_passage_chars"], deps.province),
    )


MODEL_STEPS = ("think", "think_more", "write")


def stream_handler(deps: ChatDeps):
    """Send answer text to the browser as the model writes it ({"event": "delta"}), and time the model's steps.

    Text written before a tool call is a draft (e.g. "Let me search…"): when the
    call starts, {"event": "delta_reset"} tells the browser to clear it.  The
    "done" event carries the final, citation-checked answer, which replaces the
    streamed text.

    Steps: "think" (or "think_more" after an action) runs until the model's first
    text or tool call; "write" runs from the first answer text to the end of the
    run (closed by the caller).  A draft cut short by a tool call is not used for
    estimates.
    """
    state = {"sent": False}
    clock = deps.clock

    async def handle(ctx: RunContext[ChatDeps], events: Any) -> None:
        async for event in events:
            text = ""
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                text = event.part.content
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                text = event.delta.content_delta
            elif isinstance(event, PartStartEvent) and isinstance(event.part, ToolCallPart):
                clock.end_kind("think", "think_more")
            elif isinstance(event, FunctionToolCallEvent):
                clock.end_kind("think", "think_more")
                clock.end_kind("write", ok=False)
                if state["sent"]:
                    deps.emit({"event": "delta_reset"})
                    state["sent"] = False
            elif isinstance(event, FunctionToolResultEvent) and not clock.is_open(*MODEL_STEPS):
                clock.start("think_more")
            if text:
                if not clock.is_open("write"):
                    clock.end_kind("think", "think_more")
                    clock.start("write")
                deps.emit({"event": "delta", "text": text})
                state["sent"] = True

    return handle


def _stream_kw(deps: ChatDeps) -> dict[str, Any]:
    return {"event_stream_handler": stream_handler(deps)} if deps.policy.get("stream", True) else {}


async def _run_agent(agent: Agent, prompt: str, deps: ChatDeps, label: str, **kw: Any) -> Any:
    return await views.run_agent(agent, prompt, deps.trace, label, deps=deps, **kw)


def system_prompt_refresh(system: str, deps: ChatDeps) -> str:
    """Replace the evidence block (last section of the prompt) with the current passages."""
    head = system.split(EVIDENCE_MARKER)[0] if EVIDENCE_MARKER in system else system
    passages = chat_tools.passages_text(deps.prompt_passages, deps.policy["prompt_passage_chars"], deps.province)
    return head + EVIDENCE_MARKER + passages


_TOOL_NAMES = "|".join(fn.__name__ for fn in TOOLS)
_TOOL_TEXT = re.compile(rf"\W*(?:<tool_call>|(?:{_TOOL_NAMES})\s*(?:[({{\[]|\w+=|$)"
                        r"|\{\s*\"(?:name|field|query|evidence_ids)\"\s*:)")
_TOOL_CALL = re.compile(rf"\b(?:{_TOOL_NAMES})\s*\([^()\n]*\)")
_TOOL_SENTENCE = re.compile(rf"[^.!?\n]*\b(?:{_TOOL_NAMES})\b[^.!?\n]*[.!?]?[ \t]*")


_CLAIMS_VIEW = re.compile(
    r"\b(?:the|this|here is (?:a|the)|here's (?:a|the))\s+(?:[\w-]+\s+){0,2}(?:chart|graph|diagram|tree|table|timeline)"
    r"\s+(?:(?:above|below)\s+)?(?:shows?|lays|walks|compares?|breaks|lists|displays)\b", re.I)


def _real_answer(ctx: RunContext[ChatDeps], text: str) -> str:
    """Output validator: ask again when the answer is a tool call written as text, names a tool, or describes a
    chart nobody made.  On the last attempt the parts that name a tool are cut."""
    if _TOOL_TEXT.match(text):
        problem = "You wrote a tool call as text. Call the tool itself, or answer in plain sentences."
    elif _TOOL_SENTENCE.search(text):
        problem = "Your answer names one of your tools. The user does not know them: call the tool, or answer without naming it."
    elif _CLAIMS_VIEW.search(text) and not ctx.deps.new_views:
        problem = ("Your answer describes a chart, table or diagram, but you did not make one for this message. "
                   "If the user asked for one, call the tool now. If you mean an earlier one or none is "
                   "needed, write the answer again.")
    else:
        return text
    if not ctx.last_attempt:
        ctx.deps.emit({"event": "delta_reset"})
        raise ModelRetry(problem)
    cut = _TOOL_CALL.sub("", text).strip()
    cut = "" if _TOOL_TEXT.match(cut) else _TOOL_SENTENCE.sub("", cut).strip()
    if cut != text:
        ctx.deps.emit({"event": "delta_reset"})
    return cut



async def run_tools(deps: ChatDeps, system: str, message: str, history: list[ModelMessage]) -> str:
    model, model_settings = _model_and_settings()
    agent = Agent(
        model,
        deps_type=ChatDeps,
        output_type=str,
        instructions=system,
        tools=[Tool(fn, takes_ctx=True, prepare=_while_actions_left) for fn in TOOLS],
        model_settings=model_settings,
    )
    agent.output_validator(_real_answer)
    limits = UsageLimits(request_limit=deps.policy["max_tool_calls"] + 3)
    deps.clock.start("think")
    ok = False
    try:
        out = await _run_agent(
            agent, message, deps, "chat_agent", message_history=history, usage_limits=limits, **_stream_kw(deps)
        )
        ok = True
        return out
    finally:
        deps.clock.end_kind(*MODEL_STEPS, ok=ok)


async def run_router(deps: ChatDeps, system: str, message: str, history: list[ModelMessage]) -> str:
    model, model_settings = _model_and_settings()
    router_system = system + "\n\n" + load_prompt("explore_views")["chat_router"]["system"]
    router = Agent(model, deps_type=ChatDeps, output_type=llm_agent.structured(RouterDecision),
                   instructions=router_system, model_settings=model_settings)
    step = deps.clock.start("think")
    try:
        decision: RouterDecision = await _run_agent(router, message, deps, "chat_router", message_history=history)
    except BaseException:
        deps.clock.end(step, ok=False)
        raise
    deps.clock.end(step)
    deps.log.append({"tool": "router", "args": decision.model_dump(exclude_none=True), "ok": True, "result": decision.action})

    result = ""
    if decision.action == "search_more" and decision.query:
        result = await chat_tools.search_more(deps, decision.query, decision.province)
    elif decision.action == "ask_fact" and decision.question:
        result = await chat_tools.ask_fact(deps, decision.question, decision.why or "", decision.options)
        if deps.asked is not None:
            return decision.why or "I need one more fact to answer this."
    elif decision.action == "make_graph" and decision.kind:
        result = await chat_tools.make_graph(
            deps, decision.kind, decision.title or "Diagram", decision.focus or message, decision.evidence_ids
        )
    elif decision.action == "make_chart" and decision.field:
        result = await chat_tools.make_chart(deps, decision.field, decision.chart, decision.split_by,
                                             decision.evidence_ids)
    elif decision.action == "open_case" and decision.evidence_ids:
        result = await chat_tools.open_case(deps, decision.evidence_ids[0])

    final_system = system_prompt_refresh(system, deps)
    if result:
        final_system += f"\n\nResult of the action taken for this message:\n{result}"
    final_system += ("\n\nThe action step is over: you have no tools now. Write only the answer text for the "
                     "user. Never write a tool call, function call or JSON.")
    writer = Agent(model, deps_type=ChatDeps, output_type=str, instructions=final_system, model_settings=model_settings)
    deps.clock.start("think_more" if result else "think")
    ok = False
    try:
        out = await _run_agent(writer, message, deps, "chat_answer", message_history=history, **_stream_kw(deps))
        ok = True
        return out
    finally:
        deps.clock.end_kind(*MODEL_STEPS, ok=ok)


async def summarize(old_summary: str, turns: list[tuple[str, str]]) -> str:
    """Short running summary of older chat turns (sources/facts/views are kept elsewhere)."""
    model, model_settings = _model_and_settings()
    cfg = load_prompt("explore_views")["chat_summary"]
    agent = Agent(model, output_type=str, instructions=cfg["system"], model_settings=model_settings)
    transcript = "\n".join(f"{r.upper()}: {t}" for r, t in turns)
    out = await agent.run(cfg["user"].format(summary=old_summary or "none", transcript=transcript))
    return out.output.strip()


MIN_ANSWER_WORDS = 12
NO_SUPPORT = ("The sources here do not clearly support an answer to this. Ask me to search for it, "
              "or try a narrower question.")


async def _check(name: str, output: type[BaseModel], passages: list[Any], deps: ChatDeps, **words: str) -> Any:
    """One call of the answer check: prompt *name* about *passages*."""
    cfg = load_prompt("explore_views")[name]
    model, model_settings = _model_and_settings()
    agent = Agent(model, output_type=llm_agent.structured(output), instructions=cfg["system"], model_settings=model_settings)
    shown = chat_tools.passages_text(passages, deps.policy["prompt_passage_chars"], deps.province)
    prompt = cfg["user"].format(passages=shown, said=deps.said or "(nothing)", **words)
    return await views.run_agent(agent, prompt, deps.trace, name)


async def _unsupported_law(sentences: list[str], passages: list[Any], deps: ChatDeps) -> set[int]:
    """Indexes of the *sentences* (none cites a source) that state law the passages do not."""
    if not sentences:
        return set()
    numbered = "\n".join(f"{k}. {t}" for k, t in enumerate(sentences, 1))
    out: UncitedLaw = await _check("chat_check_uncited", UncitedLaw, passages, deps, sentences=numbered)
    return {n - 1 for n in out.unsupported if 1 <= n <= len(sentences)}


async def verify(text: str, deps: ChatDeps) -> Checked:
    """Check the answer against the passages it cites, and correct or remove what they do not support.

    Every cited sentence gets its own call, all at the same time: reading one sentence against its own
    passages finds more than reading the whole answer at once.  A sentence that is partly right is rewritten
    to say only what the passages say.  Sentences that state law without a source are found in one more call
    and removed.  A check that fails leaves its sentence as it is.
    """
    units = answer_text.units(text, uncited_words=deps.policy.get("verify_uncited_words", 8))
    by_id = {p.evidence_id: p for p in deps.passages}
    cited = {u: known for u in units if (known := [i for i in u.ids if i in by_id])}
    uncited = [u for u in units if not u.ids]
    used = {i for known in cited.values() for i in known}
    read = [p for p in deps.passages if p.evidence_id in used] or deps.shown
    law, *checks = await asyncio.gather(
        _unsupported_law([f"{u.label}: {words}" if u.label else words for u in uncited
                          for words in [answer_text.plain(text, u)]], read, deps),
        *(_check("chat_check", SentenceCheck, [by_id[i] for i in known], deps, sentence=answer_text.plain(text, u),
                 heading=u.label or "none")
          for u, known in cited.items()), return_exceptions=True)
    for failed in (c for c in (law, *checks) if isinstance(c, BaseException)):
        logger.warning("chat answer check failed: %r", failed)

    changes: dict[answer_text.Unit, str] = {uncited[n]: "" for n in law} if isinstance(law, set) else {}
    for (u, known), c in zip(cited.items(), checks):
        if isinstance(c, SentenceCheck) and c.verdict != "KEEP":
            changes[u] = (answer_text.corrected(text, u, c.fixed, known) if c.verdict == "FIX" else None) or ""
    changes = {u: new for u, new in changes.items() if new != text[u.start:u.end]}
    if not changes:
        return Checked(text, [], [])
    out = answer_text.apply(text, {**answer_text.lost_citations(text, cited, changes), **changes})
    if answer_text.word_count(out) < MIN_ANSWER_WORDS and all(changes.get(u) == "" for u in cited):
        out = (out + "\n\n" if out else "") + NO_SUPPORT
    ordered = sorted(changes)
    return Checked(out, [text[u.start:u.end].strip() for u in ordered if not changes[u]],
                   [{"before": text[u.start:u.end].strip(), "after": changes[u]} for u in ordered if changes[u]])

