"""Chat panel: answer follow-up messages about one exploration, with actions.

The browser keeps the exploration state (sources, facts, views, chat threads)
and sends what the chat needs with each message, so the server stays
stateless and precomputed demos can be chatted with too.

The agent (chat_agent.py) may act before answering — search again, ask the
user one fact, build a graph, count cases, read more of a case — and every
action streams an event so the tabs update at once:

    {"event": "step_start", "id", "kind", "message", "estimate"}   a step started (reading, an action,
                                                      writing, the answer check); estimate = usual time
                                                      from earlier runs (timing.py), or null
    {"event": "step_progress", "id", "text"}                      what an open step has produced so far (graphs)
    {"event": "step_end", "id", "kind", "duration_s", "ok"}       that step finished
    {"event": "evidence_added", "items": [...]}       new passages (ids continue e21, e22 …)
    {"event": "fact_question", "id", "question", "why", "options"}
    {"event": "view_added", "view": {...}}            a graph shown in the reply
    {"event": "summary", "text", "covers"}            summary of older turns (client caches it)
    {"event": "delta", "text"}                        answer text as the model writes it (raw)
    {"event": "delta_reset"}                          drop the streamed draft (a tool call followed)
    {"event": "done", "answer", "evidence_ids", "removed", "corrected", "actions", "trace_id", "total_s"}   final answer
                                                      (removed = sentences the sources do not support; corrected = [{before, after}])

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

from legalrag.explore import chat_agent, chat_tools, who_won
from legalrag.explore.chat_tools import CITE_RE, ChatDeps
from legalrag.explore.profile import UserProfile, Where
from legalrag.explore.schemas import Evidence
from legalrag.explore.timing import StepClock
from legalrag.explore.trace import Trace
from legalrag.explore.views import prompt_context
from legalrag.prompts.loader import load_prompt
from legalrag.utils.llm_agent import model_name

logger = logging.getLogger(__name__)

MAX_RANGE_IDS = 30
FACT_PREFIX_CHARS = 60
_RANGE = re.compile(r"\[e(\d+)\s*[-\u2013]\s*e?(\d+)\]")
_SOURCES = r"(?:sources?|cases|decisions?|judge?ments?|rulings?|passages?)\b"
_ABOUT_SOURCES = re.compile(
    rf"\bwhich (?:(?:one|single|of) )*(?:(?:the|these|those) )?(?:\w+ )?(?:{_SOURCES}|case\b)"
    rf"|\bwhat (?:do|did) (?:the|these|those|my) (?:\w+ )?{_SOURCES}", re.I)
_FAKE_CALL = re.compile(r"^\s*(search_more|ask_fact|make_graph|make_chart|design_chart|case_stats|open_case)\s*\(.*?\)\s*$", re.M | re.S)
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_EVIDENCE_ID = re.compile(r"\be\d+\b")


HISTORY_TURN_CHARS = 8000


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str

    @field_validator("text", mode="before")
    @classmethod
    def _cut(cls, v: str) -> str:
        return v[:HISTORY_TURN_CHARS] if isinstance(v, str) else v


class ChatFact(BaseModel):
    question: str = Field(max_length=500)
    answer: str = Field(max_length=500)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)     # the exploration's question
    message: str = Field(min_length=1, max_length=2000)
    context: str = Field("", max_length=300)                 # "Sources · R v Smith · e2"
    history: list[ChatTurn] = Field(default_factory=list)
    summary: str = Field("", max_length=4000)
    summary_covers: int = 0
    evidence: list[Evidence] = Field(default_factory=list, max_length=150)
    facts: list[ChatFact] = Field(default_factory=list, max_length=30)
    view_count: int = 0
    scope: Literal["profile", "all"] = "profile"
    where: Where | None = None                               # the exploration's own place, else the profile's
    mode: Literal["tools", "router"] | None = None
    user_id: str | None = None


SAID_TURNS, SAID_CHARS = 6, 500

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
    head = re.sub(r"\s*\[[^\]]*$", "", head)
    return head.rstrip() + "\n\n" + CUT_NOTE


_FAKE_SOURCE = re.compile(r"\s*\[(?:the\s+)?(?:chart|graph|counts?)(?:\s+data)?(?::[^\]\n]{0,80})?\]", re.I)


def clean_citations(text: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    """Drop cited ids that aren't in the evidence; return (text, cited ids in order)."""
    cited: list[str] = []

    def keep(match: re.Match) -> str:
        ids = [i.strip() for i in match.group(1).split(",") if i.strip() in valid_ids]
        cited.extend(i for i in ids if i not in cited)
        return f"[{', '.join(ids)}]" if ids else ""

    def expand(match: re.Match) -> str:
        lo, hi = int(match.group(1)), int(match.group(2))
        hi = min(hi, lo + MAX_RANGE_IDS - 1)
        return "[" + ", ".join(f"e{i}" for i in range(lo, hi + 1)) + "]" if lo <= hi else ""

    text = _RANGE.sub(expand, _FAKE_CALL.sub("", _THINK.sub("", text)))
    text = _FAKE_SOURCE.sub("", text)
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


def _said(req: ChatRequest) -> str:
    """What the user told us, in their own words: the question, their facts and their latest messages."""
    facts = [f"{f.question} {f.answer}" for f in req.facts]
    earlier = [t.text for t in req.history if t.role == "user"][-SAID_TURNS:]
    lines = (" ".join(s.split())[:SAID_CHARS] for s in (req.question, *facts, *earlier, req.message))
    return "\n".join(f"- {s}" for s in dict.fromkeys(lines))


async def _history(req: ChatRequest, emit, clock: StepClock | None = None) -> tuple[list[tuple[str, str]], str]:
    """Recent turns verbatim; older ones folded into a summary (computed once, cached by the client)."""
    keep = load_prompt("explore_policy")["chat"]["max_history"]
    turns = [(t.role, t.text) for t in req.history]
    if len(turns) <= keep:
        return turns, req.summary
    older_end = len(turns) - keep
    summary = req.summary
    if older_end > req.summary_covers:
        step = clock.start("summary") if clock else None
        try:
            summary = await chat_agent.summarize(req.summary, turns[req.summary_covers:older_end])
            emit({"event": "summary", "text": summary, "covers": older_end})
            if clock:
                clock.end(step)
        except Exception as exc:  # noqa: BLE001
            logger.warning("chat summary failed: %r", exc)
            if clock:
                clock.end(step, ok=False)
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
    trace.data["chat_steps"] = []
    clock = StepClock(queue.put_nowait, model=model_name(), record=trace.data["chat_steps"])
    passages = [e for e in req.evidence if e.kind == "passage"]
    deps = ChatDeps(
        question=req.question, profile=profile, passages=list(passages),
        shown=chat_passages(passages, req.context, chat_cfg["max_passages"]), policy=chat_cfg, trace=trace,
        emit=queue.put_nowait, engine=engine, scope=req.scope, view_count=req.view_count,
        case_cards=chat_tools.load_case_cards(engine, [p.doc_id for p in passages if p.doc_id]),
        answering_fact=_answers_last_fact(req), about_sources=bool(_ABOUT_SOURCES.search(req.message)), said=_said(req), clock=clock,
    )

    async def work() -> str:
        history, summary = await _history(req, queue.put_nowait, clock)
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
        raw = task.result()
        text, cited = clean_citations(cap_answer(raw, chat_cfg["max_answer_chars"]), deps.valid_ids)
        removed: list[str] = []
        corrected: list[dict[str, str]] = []
        if chat_cfg.get("verify") and text and not deps.asked:
            step = clock.start("verify")
            yield queue.get_nowait()
            text, removed, corrected = await chat_agent.verify(text, deps)
            clock.end(step)
            yield queue.get_nowait()
            text, cited = clean_citations(text, deps.valid_ids)
            if removed or corrected:
                deps.log.append({"tool": "verify", "args": {}, "ok": True,
                                 "result": f"removed {len(removed)}, corrected {len(corrected)} sentence(s)"})
        text = who_won.drop_guesses(text, deps.won)
        if not text:
            text = deps.asked["why"] if deps.asked else "I couldn't produce an answer from these sources."
        status = "done"
        trace.data["chat_total_s"] = round(time.perf_counter() - t0, 3)
        yield {
            "event": "done",
            "answer": text,
            "evidence_ids": cited,
            "removed": removed,
            "corrected": corrected,
            "actions": deps.log,
            "trace_id": trace.trace_id,
            "total_s": trace.data["chat_total_s"],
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
