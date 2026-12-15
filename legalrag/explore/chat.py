"""Chat panel: answer follow-up messages about one exploration, with actions.

The browser keeps the exploration state (sources, facts, views, chat threads)
and sends what the chat needs with each message, so the server stays
stateless and precomputed demos can be chatted with too.

The agent (chat_agent.py) may act before answering — search again, ask the
user one fact, build a graph, count cases, read more of a case — and every
action streams an event so the tabs update at once:

    {"event": "tool_status", "tool", "message"}      an action started
    {"event": "evidence_added", "items": [...]}       new passages (ids continue e21, e22 …)
    {"event": "fact_question", "id", "question", "why", "options"}
    {"event": "view_added", "view": {...}}            a graph for the "From chat" tab
    {"event": "summary", "text", "covers"}            summary of older turns (client caches it)
    {"event": "delta", "text"}                        answer text as the model writes it (raw)
    {"event": "delta_reset"}                          drop the streamed draft (a tool call followed)
    {"event": "done", "answer", "evidence_ids", "removed", "actions", "trace_id"}   final checked answer
                                                      (removed = cited sentences the check found unsupported)

Answers cite ``[eN]``; ids that are not sources of this exploration are removed.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from legalrag.explore import chat_agent, chat_tools
from legalrag.explore.chat_tools import CITE_RE, ChatDeps
from legalrag.explore.profile import UserProfile
from legalrag.explore.schemas import Evidence
from legalrag.explore.trace import Trace
from legalrag.explore.views import prompt_context
from legalrag.prompts.loader import load_prompt

logger = logging.getLogger(__name__)

MAX_RANGE_IDS = 30  # "[e1-e90]" expands to at most this many ids
FACT_PREFIX_CHARS = 60  # a message starting with the last fact question answers it
_RANGE = re.compile(r"\[e(\d+)\s*[-\u2013]\s*e?(\d+)\]")
# a model with no tools sometimes writes a fake call ("make_graph(type=..., data=[...])") as text
_FAKE_CALL = re.compile(r"^\s*(search_more|ask_fact|make_graph|case_stats|open_case)\s*\(.*?\)\s*$", re.M | re.S)
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_EVIDENCE_ID = re.compile(r"\be\d+\b")


HISTORY_TURN_CHARS = 8000


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str

    @field_validator("text", mode="before")
    @classmethod
    def _cut(cls, v: str) -> str:
        # an over-long earlier answer is cut, not rejected: rejecting it would break every later message
        return v[:HISTORY_TURN_CHARS] if isinstance(v, str) else v


class ChatFact(BaseModel):
    question: str = Field(max_length=500)
    answer: str = Field(max_length=500)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)     # the exploration's question
    message: str = Field(min_length=1, max_length=2000)
    context: str = Field("", max_length=300)                 # "Sources · R v Smith · e2"
    history: list[ChatTurn] = Field(default_factory=list)
    summary: str = Field("", max_length=4000)                # cached summary of older turns
    summary_covers: int = 0                                  # how many history turns it covers
    evidence: list[Evidence] = Field(default_factory=list, max_length=150)
    facts: list[ChatFact] = Field(default_factory=list, max_length=30)
    view_count: int = 0                                      # chat views already in the run
    scope: Literal["profile", "all"] = "profile"
    mode: Literal["tools", "router"] | None = None           # override explore_policy chat.mode (tests)
    user_id: str | None = None


CUT_NOTE = "(This answer was cut short because it was too long. Ask about one part at a time.)"


def cap_answer(text: str, max_chars: int) -> str:
    """Cut a runaway answer at the last line break (else word break) before max_chars and say so."""
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    cut = head.rfind("\n")
    if cut <= max_chars // 2:
        cut = head.rfind(" ")
    if cut > 0:
        head = head[:cut]
    head = re.sub(r"\s*\[[^\]]*$", "", head)  # a citation cut in half
    return head.rstrip() + "\n\n" + CUT_NOTE


def clean_citations(text: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    """Drop cited ids that aren't in the evidence; return (text, cited ids in order)."""
    cited: list[str] = []

    def keep(match: re.Match) -> str:
        ids = [i.strip() for i in match.group(1).split(",") if i.strip() in valid_ids]
        cited.extend(i for i in ids if i not in cited)
        return f"[{', '.join(ids)}]" if ids else ""

    def expand(match: re.Match) -> str:  # "[e1-e20]" → "[e1, e2, …]" (then filtered like any list)
        lo, hi = int(match.group(1)), int(match.group(2))
        hi = min(hi, lo + MAX_RANGE_IDS - 1)
        return "[" + ", ".join(f"e{i}" for i in range(lo, hi + 1)) + "]" if lo <= hi else ""

    text = _RANGE.sub(expand, _FAKE_CALL.sub("", _THINK.sub("", text)))
    text = CITE_RE.sub(keep, text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", text).strip(), cited


def _answers_last_fact(req: ChatRequest) -> bool:
    """The fact card sends "<question> <answer>" as the message; one question at a time is enough."""
    if not req.facts:
        return False
    last = req.facts[-1]
    message = req.message.strip()
    return message.startswith(last.question.strip()[:FACT_PREFIX_CHARS]) or message == last.answer.strip()


def _facts_text(facts: list[ChatFact]) -> str:
    return "\n".join(f"- {f.question} → {f.answer}" for f in facts)


async def _history(req: ChatRequest, emit) -> tuple[list[tuple[str, str]], str]:
    """Recent turns verbatim; older ones folded into a summary (computed once, cached by the client)."""
    keep = load_prompt("explore_policy")["chat"]["max_history"]
    turns = [(t.role, t.text) for t in req.history]
    if len(turns) <= keep:
        return turns, req.summary
    older_end = len(turns) - keep
    summary = req.summary
    if older_end > req.summary_covers:
        try:
            summary = await chat_agent.summarize(req.summary, turns[req.summary_covers:older_end])
            emit({"event": "summary", "text": summary, "covers": older_end})
        except Exception as exc:  # noqa: BLE001 — a missing summary only loses old chat text
            logger.warning("chat summary failed: %r", exc)
    return turns[older_end:], summary


def chat_passages(evidence: list[Evidence], context: str, limit: int) -> list[Evidence]:
    """At most *limit* passages: those of the case the user is looking at first, then by rank.

    The viewed case is the one owning any evidence id (``e12``) named in *context*.
    A run has up to 40 passages; sending all of them would crowd the model's context.
    """
    passages = [e for e in evidence if e.kind == "passage"]
    named = set(_EVIDENCE_ID.findall(context))
    focus_docs = {p.doc_id for p in passages if p.evidence_id in named}
    return sorted(passages, key=lambda p: (p.doc_id not in focus_docs, p.rank or 0))[:limit]


async def answer(
    req: ChatRequest, profile: UserProfile | None, engine: Any | None = None
) -> AsyncIterator[dict[str, Any]]:
    policy = load_prompt("explore_policy")
    chat_cfg = policy["chat"]
    mode = req.mode or chat_cfg["mode"]
    trace = Trace(req.message, profile.model_dump() if profile else None, f"chat:{mode}")
    trace.data["exploration_question"] = req.question
    if engine is not None:
        engine.traces.add(trace)

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    passages = [e for e in req.evidence if e.kind == "passage"]
    deps = ChatDeps(
        question=req.question, profile=profile, passages=list(passages),
        shown=chat_passages(passages, req.context, chat_cfg["max_passages"]), policy=chat_cfg, trace=trace,
        emit=queue.put_nowait, engine=engine, scope=req.scope, view_count=req.view_count,
        case_cards=chat_tools.load_case_cards(engine, [p.doc_id for p in passages if p.doc_id]),
        answering_fact=_answers_last_fact(req),
    )

    async def work() -> str:
        history, summary = await _history(req, queue.put_nowait)
        ctx = prompt_context(req.question, profile, "")
        system = chat_agent.system_prompt(deps, ctx, req.context, _facts_text(req.facts), summary)
        run = chat_agent.run_tools if mode == "tools" else chat_agent.run_router
        return await run(deps, system, req.message, chat_agent.history_messages(history))

    t0 = time.perf_counter()
    status = "error"
    task = asyncio.create_task(work())
    try:
        while True:
            getter = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                yield getter.result()
                continue
            getter.cancel()
            break
        while not queue.empty():
            yield queue.get_nowait()
        raw = task.result()  # re-raises an agent failure → app.py sends an "error" event
        text, cited = clean_citations(cap_answer(raw, chat_cfg["max_answer_chars"]), deps.valid_ids)
        removed: list[str] = []
        if chat_cfg.get("verify") and text and not deps.asked:
            yield {"event": "tool_status", "tool": "verify", "message": "Checking the answer against the sources"}
            text, removed = await chat_agent.verify(text, deps)
            text, cited = clean_citations(text, deps.valid_ids)
            if removed:
                deps.log.append({"tool": "verify", "args": {}, "ok": True,
                                 "result": f"removed {len(removed)} unsupported sentence(s)"})
        if not text:
            text = deps.asked["why"] if deps.asked else "I couldn't produce an answer from these sources."
        status = "done"
        yield {
            "event": "done",
            "answer": text,
            "evidence_ids": cited,
            "removed": removed,
            "actions": deps.log,
            "trace_id": trace.trace_id,
        }
    finally:
        if not task.done():
            task.cancel()
        trace.data["chat_actions"] = deps.log
        trace.finish(status)
        logger.info(
            "chat %s %.1fs | mode=%s | actions=%s | new_passages=%d | views=%d | message=%s",
            status, time.perf_counter() - t0, mode, ",".join(a["tool"] for a in deps.log) or "-",
            len(deps.new_passages), len(deps.new_views), req.message[:120],
        )
