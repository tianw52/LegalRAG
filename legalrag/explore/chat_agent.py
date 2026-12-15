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

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    UserPromptPart,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.usage import UsageLimits

from legalrag.explore import chat_tools, stats, views
from legalrag.explore.chat_tools import CITE_RE, ChatDeps
from legalrag.prompts.loader import load_prompt
from legalrag.utils import llm_agent

GraphKind = Literal[chat_tools.GRAPH_KINDS]
StatsField = Literal[tuple(stats.METADATA_FIELDS | stats.CARD_FIELDS)]
logger = logging.getLogger(__name__)


# ── Tools (thin wrappers: the docstrings are what the model reads) ───────────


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


async def case_stats(
    ctx: RunContext[ChatDeps], field: StatsField, title: str, evidence_ids: list[str] | None = None,
    split_by: StatsField | None = None,
) -> str:
    """Count the distinct cases in the sources by one field and show a bar chart, for questions like
    "how many", "which courts", "what years", "how did cases end". Numbers are computed exactly by code.
    With split_by, each bar is split by a second field ("outcomes by court level", "years by outcome").

    Args:
        field: court, court_abbrev, jurisdiction, year, doc_type; court_level, outcome and succeeded
            (who the result favours) only when the system prompt lists them as available.
        title: Short chart title.
        evidence_ids: Limit the count to these sources; omit for all sources.
        split_by: Optional second field (same choices) to split each bar by; only when the user asks for
            two things at once.
    """
    return await chat_tools.case_stats(ctx.deps, field, title, evidence_ids, split_by)


async def open_case(ctx: RunContext[ChatDeps], evidence_id: str) -> str:
    """Read more of the case behind one source when its passage is too short to answer.

    Args:
        evidence_id: The source id, e.g. "e3".
    """
    return await chat_tools.open_case(ctx.deps, evidence_id)


TOOLS = [search_more, ask_fact, make_graph, case_stats, open_case]


# ── Router mode output ────────────────────────────────────────────────────────


class RouterDecision(BaseModel):
    action: Literal["answer", "search_more", "ask_fact", "make_graph", "case_stats", "open_case"] = Field(
        description="The one action to take before answering."
    )
    query: str | None = Field(None, description="search_more: the search query.")
    province: str | None = Field(
        None, description="search_more: another province (name), 'federal' or 'all', only if the user asks.")
    question: str | None = Field(None, description="ask_fact: the question to the user (max 20 words).")
    why: str | None = Field(None, description="ask_fact: why this fact changes the answer.")
    options: list[str] | None = Field(None, description="ask_fact: 2-4 answer choices, if any.")
    kind: GraphKind | None = Field(None, description="make_graph: the diagram kind.")
    title: str | None = Field(None, description="make_graph / case_stats: short title.")
    focus: str | None = Field(None, description="make_graph: what the diagram must contain.")
    field: StatsField | None = Field(None, description="case_stats: the field to count by.")
    split_by: StatsField | None = Field(None, description="case_stats: optional second field to split each bar by.")
    evidence_ids: list[str] | None = Field(
        None, description="make_graph / case_stats: source ids to use; open_case: the one source to read.")


class VerifyResult(BaseModel):
    unsupported: list[int] = Field(default_factory=list, description="Numbers of the unsupported sentences.")


# ── Model plumbing ────────────────────────────────────────────────────────────


def _model_and_settings() -> tuple[OpenAIChatModel, dict[str, Any]]:
    chat_cfg = load_prompt("explore_policy")["chat"]
    # chat waits less than the exploration: a stuck LLM server becomes an error the user can retry.
    # Streaming: the timeout is per read, so long answers are fine as long as tokens keep coming.
    return llm_agent.make_model(timeout=chat_cfg.get("llm_timeout_s"), max_tokens=chat_cfg.get("max_output_tokens"))


def history_messages(history: list[tuple[str, str]]) -> list[ModelMessage]:
    msgs: list[ModelMessage] = []
    for role, text in history:
        if role == "user":
            msgs.append(ModelRequest(parts=[UserPromptPart(content=text)]))
        else:
            msgs.append(ModelResponse(parts=[TextPart(content=text)]))
    return msgs


# the chat_agent prompt ends with this section; router mode replaces it after a search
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
        evidence=chat_tools.passages_text(deps.prompt_passages, deps.policy["prompt_passage_chars"]),
    )


def stream_handler(deps: ChatDeps):
    """Send answer text to the browser as the model writes it ({"event": "delta"}).

    Text written before a tool call is a draft (e.g. "Let me search…"): when the
    call starts, {"event": "delta_reset"} tells the browser to clear it.  The
    "done" event carries the final, citation-checked answer, which replaces the
    streamed text.
    """
    state = {"sent": False}

    async def handle(ctx: RunContext[ChatDeps], events: Any) -> None:
        async for event in events:
            text = ""
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                text = event.part.content
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                text = event.delta.content_delta
            elif isinstance(event, FunctionToolCallEvent) and state["sent"]:
                deps.emit({"event": "delta_reset"})
                state["sent"] = False
            if text:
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
    passages = chat_tools.passages_text(deps.prompt_passages, deps.policy["prompt_passage_chars"])
    return head + EVIDENCE_MARKER + passages


# ── Entry points ──────────────────────────────────────────────────────────────


async def run_tools(deps: ChatDeps, system: str, message: str, history: list[ModelMessage]) -> str:
    model, model_settings = _model_and_settings()
    agent = Agent(
        model,
        deps_type=ChatDeps,
        output_type=str,
        instructions=system,
        tools=[Tool(fn, takes_ctx=True) for fn in TOOLS],
        model_settings=model_settings,
    )
    limits = UsageLimits(request_limit=deps.policy["max_tool_calls"] + 3)
    return await _run_agent(
        agent, message, deps, "chat_agent", message_history=history, usage_limits=limits, **_stream_kw(deps)
    )


async def run_router(deps: ChatDeps, system: str, message: str, history: list[ModelMessage]) -> str:
    model, model_settings = _model_and_settings()
    router_system = system + "\n\n" + load_prompt("explore_views")["chat_router"]["system"]
    router = Agent(model, deps_type=ChatDeps, output_type=llm_agent.structured(RouterDecision),
                   instructions=router_system, model_settings=model_settings)
    decision: RouterDecision = await _run_agent(router, message, deps, "chat_router", message_history=history)
    deps.log.append({"tool": "router", "args": decision.model_dump(exclude_none=True), "ok": True, "result": decision.action})

    result = ""
    if decision.action == "search_more" and decision.query:
        result = await chat_tools.search_more(deps, decision.query, decision.province)
    elif decision.action == "ask_fact" and decision.question:
        result = await chat_tools.ask_fact(deps, decision.question, decision.why or "", decision.options)
        if deps.asked is not None:
            return decision.why or "I need one more fact to answer this."
        # refused (the user just answered a question): fall through and answer
    elif decision.action == "make_graph" and decision.kind:
        result = await chat_tools.make_graph(
            deps, decision.kind, decision.title or "Diagram", decision.focus or message, decision.evidence_ids
        )
    elif decision.action == "case_stats" and decision.field:
        result = await chat_tools.case_stats(deps, decision.field, decision.title or "", decision.evidence_ids,
                                             decision.split_by)
    elif decision.action == "open_case" and decision.evidence_ids:
        result = await chat_tools.open_case(deps, decision.evidence_ids[0])

    # The answer sees the updated sources (search may have added some) and the action's result.
    final_system = system_prompt_refresh(system, deps)
    if result:
        final_system += f"\n\nResult of the action taken for this message:\n{result}"
    final_system += ("\n\nThe action step is over: you have no tools now. Write only the answer text for the "
                     "user. Never write a tool call, function call or JSON.")
    writer = Agent(model, deps_type=ChatDeps, output_type=str, instructions=final_system, model_settings=model_settings)
    return await _run_agent(writer, message, deps, "chat_answer", message_history=history, **_stream_kw(deps))


async def summarize(old_summary: str, turns: list[tuple[str, str]]) -> str:
    """Short running summary of older chat turns (sources/facts/views are kept elsewhere)."""
    model, model_settings = _model_and_settings()
    cfg = load_prompt("explore_views")["chat_summary"]
    agent = Agent(model, output_type=str, instructions=cfg["system"], model_settings=model_settings)
    transcript = "\n".join(f"{r.upper()}: {t}" for r, t in turns)
    out = await agent.run(cfg["user"].format(summary=old_summary or "none", transcript=transcript))
    return out.output.strip()


# ── Answer check ──────────────────────────────────────────────────────────────

MIN_CITED_WORDS = 4  # shorter cited fragments ("See [e2].") are not checked
MIN_ANSWER_WORDS = 12  # below this after removals, the answer says the sources do not support it
NO_SUPPORT = ("The sources here do not clearly support an answer to this. Ask me to search for it, "
              "or try a narrower question.")

_SENT_SPLIT = re.compile(r"(?<!\bv\.)(?<!\bvs\.)(?<!\bNo\.)(?<!\bs\.)(?<=[.!?])\s+(?=[A-Z\"“*\[(])")
# uncited sentences never sent to the check: lead-ins ("…:"), talk about the sources, and advice to get help
_NOT_LAW = re.compile(r":\s*\**\s*$|\b(?:sources?|documents?|passages?|search(?:es)?|lawyer|legal aid|paralegal|"
                      r"court registry|registry|clinic|missing (?:detail|fact)|key (?:detail|fact|question))\b", re.I)


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÿ]+", CITE_RE.sub("", text)))


def cited_units(text: str, uncited_words: int = 0) -> list[tuple[int, int, list[str]]]:
    """(start, end, ids) of each sentence that cites sources; sentences never cross a line break.

    With ``uncited_words`` > 0, sentences without a citation that have at least that many words are
    included too (ids = []), so the check can catch law stated from general knowledge.
    """
    units: list[tuple[int, int, list[str]]] = []
    pos = 0
    for line in text.split("\n"):
        start = 0
        for piece in _SENT_SPLIT.split(line):
            idx = line.find(piece, start)
            ids = [i.strip() for m in CITE_RE.finditer(piece) for i in m.group(1).split(",")]
            words = _word_count(piece)
            if (ids and words >= MIN_CITED_WORDS) or (not ids and uncited_words and words >= uncited_words
                                         and not _NOT_LAW.search(piece)):
                units.append((pos + idx, pos + idx + len(piece), ids))
            start = idx + len(piece)
        pos += len(line) + 1
    return units


async def verify(text: str, deps: ChatDeps) -> tuple[str, list[str]]:
    """Remove cited sentences their passages do not support (one LLM call). Returns (text, removed).

    Keeps the text unchanged if the check fails or would remove everything that cites a source.
    """
    units = cited_units(text, uncited_words=deps.policy.get("verify_uncited_words", 8))
    if not any(u for _, _, u in units):
        return text, []
    by_id = {p.evidence_id: p for p in deps.passages}
    ids = sorted({i for _, _, u in units for i in u if i in by_id}, key=lambda i: int(i[1:]))
    if not ids:
        return text, []
    cfg = load_prompt("explore_views")["chat_verify"]
    passages = chat_tools.passages_text([by_id[i] for i in ids], deps.policy["prompt_passage_chars"])
    numbered = "\n".join(f"{k}. {text[a:b].strip()}" + ("" if u else "   (no citation)")
                         for k, (a, b, u) in enumerate(units, 1))
    try:
        model, model_settings = _model_and_settings()
        agent = Agent(model, output_type=llm_agent.structured(VerifyResult), instructions=cfg["system"],
                      model_settings=model_settings)
        user = cfg["user"].format(passages=passages, sentences=numbered)
        out: VerifyResult = await views.run_agent(agent, user, deps.trace, "chat_verify")
    except Exception as exc:  # noqa: BLE001 — an unchecked answer is better than no answer
        logger.warning("chat answer check failed: %r", exc)
        return text, []
    bad = sorted({n for n in out.unsupported if 1 <= n <= len(units)})
    cited_n = [k for k, (_, _, u) in enumerate(units, 1) if u]
    if len(cited_n) >= 2 and all(n in bad for n in cited_n):
        # every cited sentence flagged: more likely a failed check than a wholly wrong answer; an answer
        # with no cited sentence left is worse than one with a doubtful one
        logger.warning("chat answer check flagged all %d cited sentences; answer kept", len(cited_n))
        bad = [n for n in bad if n not in cited_n]
    if not bad:
        return text, []
    removed = [text[units[n - 1][0]:units[n - 1][1]].strip() for n in bad]
    for n in reversed(bad):
        a, b = units[n - 1][0], units[n - 1][1]
        text = text[:a] + text[b:]
    # tidy: double spaces, empty list items, blank runs
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"^\s*(?:[*\-•]|\d+[.)])\s*$", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # a removal inside bold text can leave a lone "**": drop the markers on that line
    text = "\n".join(ln.replace("**", "") if ln.count("**") % 2 else ln for ln in text.split("\n"))
    if _word_count(text) < MIN_ANSWER_WORDS:
        text = (text + "\n\n" if text else "") + NO_SUPPORT
    return text, removed

