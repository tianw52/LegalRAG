"""View builders.

* Built-in views (no LLM): case landscape, case timeline — derived from
  retrieval metadata, so they appear as soon as retrieval finishes.
* LLM views: fact toggles (pre-defined), the planner (agent decides which
  ad-hoc views to build), and one builder per ad-hoc catalog kind.

Prompts: legalrag/prompts/explore_views.yaml.  Schemas: explore/schemas.py.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    PartDeltaEvent,
    PartStartEvent,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    UserPromptPart,
)

from legalrag.explore import legal_test
from legalrag.explore.cases import band, group_cases
from legalrag.explore.profile import UserProfile, profile_options
from legalrag.explore.schemas import (
    ADHOC_OUTPUTS,
    Evidence,
    ExplorationPlan,
    FactLinksOutput,
    FactToggleOutput,
    LegalTestOutput,
    PlannedView,
    QueryRewriteOutput,
    View,
    YesFollows,
)
from legalrag.explore.trace import Trace
from legalrag.prompts.loader import load_prompt
from legalrag.utils.llm_agent import build_agent as _agent

logger = logging.getLogger(__name__)


# ── Built-in views ────────────────────────────────────────────────────────────


def case_landscape(
    evidence: list[Evidence],
    *,
    bands: dict[str, float] | None = None,
    cards: dict[str, dict[str, Any]] | None = None,
    judge: dict[str, Any] | None = None,
) -> View:
    """Every retrieved case and statute, in pipeline order (explore/cases.py rules).

    Sent twice per run: right after retrieval (rank order, no judge yet), then
    again once the case judge has run.  Each document carries ``relevance``
    (best passage score), ``band``, ``card`` (case cards index, or None),
    ``used_in_views`` (kept by the judge) and ``judge_rank``.
    """
    docs = group_cases(evidence)
    order = {d: i for i, d in enumerate(judge["order"])} if judge else {}
    kept = set(judge["kept"]) if judge else set()
    for d in docs:
        d["band"] = band(d["relevance"], bands) if bands else None
        d["card"] = (cards or {}).get(d["doc_id"])
        d["used_in_views"] = d["doc_id"] in kept
        d["judge_rank"] = order.get(d["doc_id"])
    if judge:  # kept cases first (judge order), then the rest by rank
        docs.sort(key=lambda d: (not d["used_in_views"], order.get(d["doc_id"], len(order)), d["best_rank"] or 0))
    return View(
        view_id="case_landscape",
        kind="case_landscape",
        source="builtin",
        title="Sources found",
        description="Cases and statutes behind this exploration, grouped by jurisdiction and court.",
        spec={
            "documents": docs,
            "relevance_bands": bands,
            "judged": judge is not None,
            "judge_fallback": judge.get("fallback") if judge else None,
        },
    )


def case_timeline(evidence: list[Evidence]) -> View:
    docs = [d for d in group_cases(evidence) if d["year"]]
    return View(
        view_id="case_timeline",
        kind="case_timeline",
        source="builtin",
        title="Decisions over time",
        description="When the retrieved decisions and statutes were issued.",
        spec={"documents": sorted(docs, key=lambda d: d["year"])},
    )


# ── LLM plumbing (agents: legalrag/utils/llm_agent.py) ─────────────────────────

async def run_agent(
    agent: Agent, user_prompt: str, trace: Trace | None = None, label: str = "llm", **kw: Any
) -> Any:
    """Run *agent* (extra keyword arguments go to ``agent.run``); if *trace* is given, record the
    full call, also on failure."""
    t = time.perf_counter()
    with capture_run_messages() as messages:
        try:
            result = await agent.run(user_prompt, **kw)
        except BaseException as exc:  # incl. CancelledError from a view timeout
            if trace:
                trace.add_llm_call(_llm_record(label, agent, messages, t, error=exc))
            raise
    if trace:
        trace.add_llm_call(_llm_record(label, agent, messages, t, output=result.output, usage=result.usage()))
    return result.output


def _llm_record(label: str, agent: Agent, messages: list, t0: float, *, output: Any = None,
                usage: Any = None, error: BaseException | None = None) -> dict[str, Any]:
    """Flatten an LLM exchange into a trace record (readable fields + raw messages)."""
    system, user, responses, thinking, retries = [], [], [], [], []
    for msg in messages:
        for part in msg.parts:
            if isinstance(part, SystemPromptPart):
                system.append(part.content)
            elif isinstance(part, UserPromptPart):
                user.append(part.content if isinstance(part.content, str) else str(part.content))
            elif isinstance(part, RetryPromptPart):
                retries.append(part.model_response())
            elif isinstance(part, ThinkingPart) and part.content.strip():
                thinking.append(part.content)  # skip the empty <think/> some servers emit
            elif isinstance(part, TextPart):
                responses.append(part.content)
    return {
        "label": label,
        "model": agent.model.model_name if hasattr(agent.model, "model_name") else str(agent.model),
        "duration_s": round(time.perf_counter() - t0, 3),
        "system_prompt": "\n\n".join(system),
        "user_prompt": "\n\n".join(user),
        "thinking": thinking,                 # empty when thinking is off (LLM_THINKING_OFF)
        "responses": responses,               # raw model text, one per attempt
        "validation_retries": retries,        # why an attempt was rejected, if any
        "output": output.model_dump() if hasattr(output, "model_dump") else output,
        "usage": {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "requests": getattr(usage, "requests", None),
        } if usage else None,
        "error": f"{error.__class__.__name__}: {error}".rstrip(": ") if error else None,
        "messages": ModelMessagesTypeAdapter.dump_python(messages, mode="json"),
    }


async def formulate(question: str, trace: Trace | None = None) -> QueryRewriteOutput:
    """Query rewrite for retrieval, using legalrag/prompts/formulator.yaml."""
    agent = _agent(QueryRewriteOutput, load_prompt("formulator")["system"])
    return await run_agent(agent, question, trace, "formulate")


def format_evidence(evidence: list[Evidence], limit: int) -> str:
    lines = []
    for ev in evidence[:limit]:
        if ev.kind != "passage":
            continue
        head = " · ".join(
            str(x) for x in (ev.citation, ev.case_name, ev.court, ev.jurisdiction, ev.year) if x
        )
        lines.append(f"[{ev.evidence_id}] {head}\n{ev.text.strip()}")
    return "\n\n".join(lines)


_OWN = re.compile(r"\bI\b|\b(?:me|my|mine|myself|we|us|our|ours)\b|\b(?:My|We|Our)\b")


def reader_rule(question: str) -> str:
    """How texts name the person a view is about.  Someone who asks about "a person who enters my home" is not that person."""
    if _OWN.search(question):
        return ('The question is about the reader\'s own situation: write "you" for the person who asked, and name '
                'anyone else ("your child", "the worker"). Never write "the user".')
    return ('The question is about the law in general: name people by their role ("the person", "the plaintiff", '
            '"the officer"). Do not write "you" or "your".')


def prompt_context(question: str, profile: UserProfile | None, evidence_text: str) -> dict[str, str]:
    opts = profile_options()
    fam = {f["key"]: f for f in opts["familiarity"]}
    goals = {g["key"]: g for g in opts["goals"]}
    provinces = {p["code"]: p["label"] for p in opts["provinces"]}
    p = profile
    return {
        "question": question,
        "reader": reader_rule(question),
        "evidence": evidence_text,
        "audience": fam.get(p.familiarity if p else "", fam["some"])["audience"],
        "goal_hint": goals.get(p.goal if p else "", goals["explore"])["planner_hint"],
        "interests": ", ".join(p.interests) if p and p.interests else "not specified",
        "province": provinces.get(p.province, "not specified") if p and p.province else "not specified",
    }


def ground(spec: Any, valid_ids: set[str]) -> dict[str, int]:
    """Strip evidence ids not in *valid_ids* (in place); count backed/unbacked items."""
    audit = {"backed_items": 0, "unbacked_items": 0, "invalid_ids_removed": 0}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "evidence_ids" in node:
                ids = [i for i in node["evidence_ids"] or [] if i in valid_ids]
                audit["invalid_ids_removed"] += len(node["evidence_ids"] or []) - len(ids)
                node["evidence_ids"] = ids
                audit["backed_items" if ids else "unbacked_items"] += 1
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(spec)
    return audit


# ── LLM views ─────────────────────────────────────────────────────────────────


async def fact_toggle(ctx: dict[str, str], valid_ids: set[str], trace: Trace | None = None) -> View:
    prompts = load_prompt("explore_views")
    cfg = prompts["fact_toggle"]
    agent = _agent(FactToggleOutput, prompts["preamble"].format(**ctx) + "\n" + cfg["system"])
    out = await run_agent(agent, cfg["user"].format(**ctx), trace, "fact_toggle")
    spec = out.model_dump()
    for i, fact in enumerate(spec["facts"], 1):
        fact["id"] = f"f{i}"  # unique ids for the UI's toggles (see schemas.Fact)
    audit = ground(spec, valid_ids)
    return View(
        view_id="fact_toggle",
        kind="fact_toggle",
        source="llm",
        title="Facts that matter",
        description="Toggle facts to see what the sources say would change.",
        spec=spec,
        audit=audit,
    )


async def plan(ctx: dict[str, str], trace: Trace | None = None) -> ExplorationPlan:
    prompts = load_prompt("explore_views")
    catalog = "\n".join(
        f"- {kind}: {c['description']}" for kind, c in prompts["catalog"].items()
    )
    max_views = load_prompt("explore_policy")["planner"]["max_extra_views"]
    system = prompts["preamble"].format(**ctx) + "\n" + prompts["planner"]["system"].format(
        **ctx, catalog=catalog, max_extra_views=max_views
    )
    out: ExplorationPlan = await run_agent(
        _agent(ExplorationPlan, system), prompts["planner"]["user"].format(**ctx), trace, "plan"
    )
    out.views = out.views[:max_views]
    return out


_PART_NAME = re.compile(r'"(?:label|event|question)"\s*:\s*("(?:[^"\\]|\\.)*")')


def part_reader(on_part: Callable[[int, str], None]) -> Callable[..., Awaitable[None]]:
    """Event stream handler that reports each part of a graph as the model finishes naming it: (count, name)."""
    state = {"text": "", "seen": 0}

    async def handle(ctx: Any, events: Any) -> None:
        async for event in events:
            if isinstance(event, PartStartEvent):
                state["text"], state["seen"] = "", 0
                part = event.part
                piece = part.content if isinstance(part, TextPart) else getattr(part, "args", None)
            elif isinstance(event, PartDeltaEvent):
                delta = event.delta
                piece = delta.content_delta if isinstance(delta, TextPartDelta) else getattr(delta, "args_delta", None)
            else:
                continue
            if not isinstance(piece, str) or not piece:
                continue
            state["text"] += piece
            names = _PART_NAME.findall(state["text"])
            if len(names) > state["seen"]:
                state["seen"] = len(names)
                on_part(len(names), json.loads(names[-1], strict=False))

    return handle


async def _turn_reversed(test: LegalTestOutput, trace: Trace | None, label: str) -> None:
    """Put results the model wrote under the opposite answer in their place; the test stays as it is if this fails."""
    cfg = load_prompt("explore_views")["legal_test_check"]
    agent = _agent(YesFollows, cfg["system"])

    async def ask(question: str, a: str, b: str) -> YesFollows:
        return await run_agent(agent, cfg["user"].format(question=question, a=a, b=b), trace, label)

    try:
        turned = await legal_test.turn_reversed(test, ask)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Legal test not checked: %r", exc)
        return
    if turned:
        logger.info("Legal test: answers swapped for %s", ", ".join(turned))


async def link_facts(test: View, facts: View, trace: Trace | None = None) -> View:
    """The legal test with each question tied to the fact it asks about, so the page keeps one answer for both."""
    cfg = load_prompt("explore_views")["legal_test_facts"]
    out: FactLinksOutput = await run_agent(_agent(FactLinksOutput, cfg["system"]), cfg["user"].format(
        questions="\n".join(f"{n['id']}: {n['label']}" for n in test.spec["items"] if n["node_type"] == "question"),
        facts="\n".join(f"{f['id']}: {f['text']}" for f in facts.spec["facts"]),
    ), trace, f"{test.view_id}:facts")
    linked = test.model_copy(deep=True)
    linked.audit["linked_facts"] = legal_test.link_facts(
        linked.spec["items"], out.links, {f["id"] for f in facts.spec["facts"]})
    return linked


async def build_adhoc(
    planned: PlannedView,
    index: int,
    ctx: dict[str, str],
    valid_ids: set[str],
    trace: Trace | None = None,
    on_part: Callable[[int, str], None] | None = None,
) -> View:
    prompts = load_prompt("explore_views")
    entry = prompts["catalog"][planned.kind]
    system = prompts["preamble"].format(**ctx) + "\n" + entry["system"]
    user = prompts["builder_user"].format(
        **ctx, view_title=planned.title, view_purpose=planned.purpose, view_focus=planned.focus
    )
    out = await run_agent(_agent(ADHOC_OUTPUTS[planned.kind], system), user, trace, f"adhoc_{index}:{planned.kind}",
                          **({"event_stream_handler": part_reader(on_part)} if on_part else {}))
    renderer = entry["renderer"]
    if planned.kind == "legal_test":
        await _turn_reversed(out, trace, f"adhoc_{index}:check")
        body = {"items": [n.model_dump() for n in legal_test.tree_items(out)]}
    else:
        body = out.model_dump()
    # Shape into the Demo renderer's spec format
    spec: dict[str, Any] = {"type": renderer}
    if renderer == "network":
        spec.update(layout="hierarchical", items=[], network=body)
    else:
        spec.update(body)
    audit = ground(spec, valid_ids)
    return View(
        view_id=f"adhoc_{index}",
        kind=planned.kind,
        source="agent",
        title=planned.title,
        description=planned.purpose,
        renderer=renderer,
        spec=spec,
        audit=audit,
    )
