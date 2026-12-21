"""Chat agent with actions, with the LLM replaced by a scripted FunctionModel.

Covers: event stream, new source ids, citation check, stats numbers from code,
graph grounding, ask_fact, action limits, router mode, history summary.
"""

import json

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from legalrag.explore import chat, chat_agent, chat_tools, stats, views
from legalrag.explore.schemas import Evidence, View


def ev(i, doc, juris="ON", year=2020, court="Ontario Superior Court of Justice"):
    return Evidence(evidence_id=f"e{i}", text=f"passage {i} about notice", rank=i, chunk_id=f"c{i}",
                    doc_id=doc, citation=f"{year} {doc}", case_name=f"Case {doc}", court=court,
                    jurisdiction=juris, year=year, doc_type="case")


EVIDENCE = [ev(1, "A"), ev(2, "A"), ev(3, "B", "federal", 2018, "Federal Court"), ev(4, "C", "ON", 2021)]


class FakeEngine:
    def __init__(self, score=0.9):
        from legalrag.explore.trace import TraceStore
        self.traces = TraceStore()
        self.calls = []
        self.provinces = []
        self.score = score

    def search_passages(self, query, profile, trace, *, exclude_chunk_ids, first_index, limit, scope="profile",
                        province=None):
        self.calls.append((query, first_index, set(exclude_chunk_ids)))
        self.provinces.append(province)
        found = [ev(first_index + k, f"N{k}", "BC", 2019) for k in range(2)]
        for e in found:
            e.rerank_score = self.score
        return found

    def document(self, doc_id):
        return {"text": "HEADER " + "x" * 100 + " the full reasons " * 50}


def script(steps):
    """FunctionModel that plays *steps* in order: ("tool", name, args) or ("text", str)."""
    calls = {"n": 0, "seen": []}

    def fn(messages, info: AgentInfo):
        calls["seen"].append(messages)
        step = steps[min(calls["n"], len(steps) - 1)]
        calls["n"] += 1
        if step[0] == "tool":
            return ModelResponse(parts=[ToolCallPart(step[1], step[2], tool_call_id=f"t{calls['n']}")])
        return ModelResponse(parts=[TextPart(step[1])])

    async def stream_fn(messages, info: AgentInfo):  # same script, streamed (chat streams answer text)
        resp = fn(messages, info)
        for part in resp.parts:
            if isinstance(part, ToolCallPart):
                yield {0: DeltaToolCall(name=part.tool_name, json_args=json.dumps(part.args) if isinstance(part.args, dict) else part.args,
                                        tool_call_id=part.tool_call_id)}
            else:
                half = len(part.content) // 2
                yield part.content[:half]
                yield part.content[half:]

    return FunctionModel(fn, stream_function=stream_fn), calls


@pytest.fixture
def use_model(monkeypatch):
    # tests run without case cards (no engine, so no cards index)
    monkeypatch.setattr(chat_tools, "load_case_cards", lambda engine, doc_ids: {})
    # the answer check has its own tests below; scripted conversations skip it

    async def no_check(text, deps):
        return text, []

    monkeypatch.setattr(chat_agent, "verify", no_check)

    def install(steps):
        model, calls = script(steps)
        monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (model, {}))
        return calls
    return install


async def collect(req, engine=None):
    return [e async for e in chat.answer(req, None, engine)]


def req(message, **kw):
    return chat.ChatRequest(question="Can my employer fire me without notice?", message=message,
                            evidence=EVIDENCE, **kw)


def events(out, name):
    return [e for e in out if e["event"] == name]


# ── stats ─────────────────────────────────────────────────────────────────────


def test_case_counts_are_per_distinct_case():
    res = stats.case_counts(EVIDENCE, "jurisdiction")
    assert res["total_cases"] == 3                      # A (2 passages), B, C
    bars = {b["label"]: b for b in res["bars"]}
    assert bars["Ontario"]["count"] == 2 and bars["Ontario"]["evidence_ids"] == ["e1", "e2", "e4"]
    assert bars["Federal"]["count"] == 1
    assert res["from_cards"] is False


def test_counts_say_when_values_are_case_card_labels():
    cards = {"A": {"outcome": {"group": "sent_back"}}, "B": {"outcome": {"group": "procedural_ruling"}},
             "C": {"outcome": {"group": "sent_back"}}}
    assert stats.case_counts(EVIDENCE, "outcome", cards)["from_cards"] is True
    assert stats.cross_counts(EVIDENCE, "jurisdiction", "outcome", cards)["from_cards"] is True


def test_case_counts_rejects_unknown_field():
    with pytest.raises(ValueError):
        stats.case_counts(EVIDENCE, "settlement_amount")


async def test_stats_chart_numbers_come_from_code(use_model):
    use_model([("tool", "case_stats", {"field": "jurisdiction", "title": "Where the cases are from"}),
               ("text", "Two of the three cases are from Ontario [e1, e4] and one is federal [e3] [e99].")])
    out = await collect(req("Which provinces are these cases from?"))
    view = events(out, "view_added")[0]["view"]
    assert view["view_id"] == "chat_1" and view["source"] == "chat" and view["kind"] == "stats_chart"
    assert [(b["label"], b["count"]) for b in view["spec"]["bars"]] == [("Ontario", 2), ("Federal", 1)]
    done = events(out, "done")[0]
    assert "e99" not in done["answer"]                  # invented id removed by the citation check
    assert done["evidence_ids"] == ["e1", "e4", "e3"]
    assert done["actions"][0]["tool"] == "case_stats"


async def test_stats_unknown_field_tells_model_no_data(use_model):
    calls = use_model([("tool", "case_stats", {"field": "outcome", "title": "Outcomes"}),
                       ("text", "Outcome data is not available for these sources.")])
    out = await collect(req("How did these cases end?"))
    assert not events(out, "view_added")               # no case cards → no outcome field
    returned = [p for m in calls["seen"][-1] for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert "cannot be counted" in returned[-1].content


# ── search ────────────────────────────────────────────────────────────────────


async def test_search_more_adds_sources_with_next_ids(use_model):
    use_model([("tool", "search_more", {"query": "constructive dismissal BC"}),
               ("text", "A BC case treats this as constructive dismissal [e5].")])
    engine = FakeEngine()
    out = await collect(req("What about constructive dismissal?"), engine)
    added = events(out, "evidence_added")[0]["items"]
    assert [p["evidence_id"] for p in added] == ["e5", "e6"]
    assert engine.calls[0][1] == 5 and engine.calls[0][2] == {"c1", "c2", "c3", "c4"}
    assert events(out, "done")[0]["evidence_ids"] == ["e5"]   # new source is citable
    assert events(out, "done")[0]["trace_id"] in engine.traces._items


async def test_search_limit(use_model):
    steps = [("tool", "search_more", {"query": f"q{i}"}) for i in range(3)] + [("text", "Done [e5].")]
    calls = use_model(steps)
    out = await collect(req("Search a lot"), FakeEngine())
    assert len(events(out, "evidence_added")) == 2      # max_searches = 2
    returned = [p.content for m in calls["seen"][-1] for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert "limit" in returned[-1].lower()


async def test_search_without_engine(use_model):
    use_model([("tool", "search_more", {"query": "x"}), ("text", "Not covered.")])
    out = await collect(req("Anything new?"), None)
    assert not events(out, "evidence_added")
    assert events(out, "done")[0]["actions"][0]["ok"] is False


# ── ask_fact ──────────────────────────────────────────────────────────────────


async def test_ask_fact_emits_question(use_model):
    use_model([("tool", "ask_fact", {"question": "How long did you work there?", "why": "Notice depends on length of service.",
                                     "options": ["Under 1 year", "1-5 years", "Over 5 years"]}),
               ("text", "The notice period depends on how long you worked there [e1].")])
    out = await collect(req("How much notice should I get?"))
    q = events(out, "fact_question")[0]
    assert q["question"].startswith("How long") and len(q["options"]) == 3 and q["id"].startswith("cf_")
    assert events(out, "done")[0]["answer"]


async def test_facts_and_summary_reach_prompt(use_model):
    calls = use_model([("text", "Fine [e1].")])
    r = req("And now?", facts=[chat.ChatFact(question="How long did you work there?", answer="6 years")])
    await collect(r)
    system = calls["seen"][0][-1].instructions
    assert "6 years" in system and "[e3]" in system


# ── graphs ────────────────────────────────────────────────────────────────────


def fake_view(backed):
    return View(view_id="adhoc_0", kind="comparison", source="agent", title="t", renderer="matrix",
                spec={"type": "matrix"}, audit={"backed_items": backed, "unbacked_items": 1})


async def test_make_graph_view_gets_chat_id(use_model, monkeypatch):
    async def build(planned, index, ctx, valid_ids, trace=None):
        assert planned.kind == "comparison" and "e3" in ctx["evidence"] and "e1" not in ctx["evidence"]
        return fake_view(4)
    monkeypatch.setattr(views, "build_adhoc", build)
    use_model([("tool", "make_graph", {"kind": "comparison", "title": "B vs C", "focus": "notice", "evidence_ids": ["e3", "e4"]}),
               ("text", "The comparison shows both cases [e3, e4].")])
    out = await collect(req("Compare cases B and C", view_count=2))
    view = events(out, "view_added")[0]["view"]
    assert view["view_id"] == "chat_3" and view["source"] == "chat"


async def test_make_graph_without_backed_items_is_hidden(use_model, monkeypatch):
    async def build(*a, **k):
        return fake_view(0)
    monkeypatch.setattr(views, "build_adhoc", build)
    use_model([("tool", "make_graph", {"kind": "legal_test", "title": "Test", "focus": "f"}), ("text", "Sorry.")])
    out = await collect(req("Show the test"))
    assert not events(out, "view_added")


async def test_action_limit(use_model, monkeypatch):
    async def build(*a, **k):
        return fake_view(3)
    monkeypatch.setattr(views, "build_adhoc", build)
    steps = [("tool", "make_graph", {"kind": "comparison", "title": f"g{i}", "focus": "f"}) for i in range(5)]
    use_model(steps + [("text", "Done [e1].")])
    out = await collect(req("Many graphs"))
    assert len(events(out, "view_added")) == 4            # max_tool_calls = 4


async def test_open_case(use_model):
    calls = use_model([("tool", "open_case", {"evidence_id": "e3"}), ("text", "The reasons say more [e3].")])
    await collect(req("Read more of case B"), FakeEngine())
    returned = [p.content for m in calls["seen"][-1] for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert "cite it as [e3]" in returned[-1]


# ── router mode ───────────────────────────────────────────────────────────────


async def test_router_mode_runs_one_action(use_model):
    decision = {"action": "case_stats", "field": "year", "title": "Years"}
    use_model([("text", json.dumps(decision)), ("text", "Cases span 2018 to 2021 [e3, e4].")])
    out = await collect(req("What years are these from?", mode="router"))
    view = events(out, "view_added")[0]["view"]
    assert [b["label"] for b in view["spec"]["bars"]] == ["2018", "2020", "2021"]
    assert events(out, "done")[0]["answer"].startswith("Cases span")


async def test_router_ask_fact_returns_why(use_model):
    decision = {"action": "ask_fact", "question": "Was it in writing?", "why": "Written notice is required."}
    use_model([("text", json.dumps(decision))])
    out = await collect(req("Was my notice valid?", mode="router"))
    assert events(out, "fact_question")[0]["question"] == "Was it in writing?"
    assert events(out, "done")[0]["answer"] == "Written notice is required."


# ── history ───────────────────────────────────────────────────────────────────


async def test_long_history_is_summarised_once(use_model, monkeypatch):
    seen = {}

    async def summarize(old, turns):
        seen["turns"] = turns
        return "User worked 6 years; notice discussed [e1]."
    monkeypatch.setattr(chat_agent, "summarize", summarize)
    calls = use_model([("text", "Yes [e1].")])
    history = [chat.ChatTurn(role="user" if i % 2 == 0 else "assistant", text=f"turn {i}") for i in range(10)]
    out = await collect(req("Next?", history=history))
    s = events(out, "summary")[0]
    assert s["covers"] == 2 and len(seen["turns"]) == 2
    system = calls["seen"][0][-1].instructions
    assert "worked 6 years" in system
    # client sends the cached summary back: no second summary call
    out2 = await collect(req("Next?", history=history, summary=s["text"], summary_covers=2))
    assert not events(out2, "summary")


async def test_agent_failure_raises(use_model, monkeypatch):
    def boom():
        raise RuntimeError("LLM down")
    monkeypatch.setattr(chat_agent, "_model_and_settings", boom)
    with pytest.raises(RuntimeError):
        await collect(req("hi"))


def test_clean_citations_expands_ranges():
    from legalrag.explore.chat import clean_citations

    text, cited = clean_citations("Not covered [e1-e4]. See [e2].", {"e1", "e2", "e3"})
    assert text == "Not covered [e1, e2, e3]. See [e2]."
    assert cited == ["e1", "e2", "e3"]


def test_clean_citations_drops_fake_tool_call_text():
    from legalrag.explore.chat import clean_citations

    raw = 'make_graph(type="table", data=[{"Case": "A [e3]"}])\n\nThe table shows two outcomes [e3].'
    text, cited = clean_citations(raw, {"e3"})
    assert text == "The table shows two outcomes [e3]."
    assert cited == ["e3"]


async def test_no_second_question_right_after_a_fact_answer(use_model):
    use_model([("tool", "ask_fact", {"question": "Did you have a contract?", "why": "It matters."}),
               ("text", "With six years of service, notice is longer [e1].")])
    fact = chat.ChatFact(question="How long did you work there?", answer="6 years")
    out = await collect(req("How long did you work there? 6 years", facts=[fact]))
    assert not events(out, "fact_question")
    done = events(out, "done")[0]
    assert done["answer"].startswith("With six years") and done["actions"][0]["ok"] is False


async def test_router_answers_instead_of_second_question(use_model):
    use_model([("text", '{"action": "ask_fact", "question": "Did you have a contract?", "why": "It matters."}'),
               ("text", "With six years of service, notice is longer [e1].")])
    fact = chat.ChatFact(question="How long did you work there?", answer="6 years")
    out = await collect(req("How long did you work there? 6 years", facts=[fact], mode="router"))
    assert not events(out, "fact_question")
    assert events(out, "done")[0]["answer"].startswith("With six years")


# ── streaming ────────────────────────────────────────────────────────────────


async def test_answer_text_streams_before_done(use_model):
    use_model([("text", "Notice depends on the contract [e1].")])
    out = await collect(req("How much notice?"))
    deltas = events(out, "delta")
    assert len(deltas) >= 2  # arrives in pieces, before the final event
    assert "".join(d["text"] for d in deltas) == "Notice depends on the contract [e1]."
    assert out.index(deltas[-1]) < out.index(events(out, "done")[0])
    assert events(out, "done")[0]["answer"] == "Notice depends on the contract [e1]."


async def test_draft_text_before_a_tool_call_is_reset(monkeypatch):
    calls = {"n": 0}

    def fn(messages, info):
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[TextPart("Let me search."),
                                        ToolCallPart("search_more", {"query": "bonus"}, tool_call_id="t1")])
        return ModelResponse(parts=[TextPart("Bonuses count [e5].")])

    async def stream_fn(messages, info):
        resp = fn(messages, info)
        for part in resp.parts:
            if isinstance(part, ToolCallPart):
                yield {1: DeltaToolCall(name=part.tool_name, json_args=json.dumps(part.args), tool_call_id=part.tool_call_id)}
            else:
                yield part.content

    model = FunctionModel(fn, stream_function=stream_fn)
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (model, {}))
    out = await collect(req("What about my bonus?"), FakeEngine())
    names = [e["event"] for e in out]
    assert names.index("delta_reset") > names.index("delta")
    after_reset = out[names.index("delta_reset") + 1:]
    assert "".join(e["text"] for e in after_reset if e["event"] == "delta") == "Bonuses count [e5]."
    assert events(out, "done")[0]["answer"] == "Bonuses count [e5]."


async def test_streaming_can_be_turned_off(use_model, monkeypatch):
    use_model([("text", "Plain answer [e1].")])
    real = chat.load_prompt

    def policy(name):
        data = real(name)
        if name == "explore_policy":
            data = {**data, "chat": {**data["chat"], "stream": False}}
        return data

    monkeypatch.setattr(chat, "load_prompt", policy)
    out = await collect(req("How much notice?"))
    assert not events(out, "delta")
    assert events(out, "done")[0]["answer"] == "Plain answer [e1]."


# ── other provinces, weak matches ────────────────────────────────────────────


def test_province_code_accepts_names_codes_and_all():
    from legalrag.explore.chat_tools import province_code
    assert province_code("Ontario") == "ON"
    assert province_code("bc") == "BC"
    assert province_code("all of Canada") == "all"
    assert province_code("federal") == "federal"
    assert province_code(None) is None
    with pytest.raises(ValueError):
        province_code("Texas")


async def test_search_in_another_province(use_model):
    use_model([("tool", "search_more", {"query": "notice", "province": "Ontario"}), ("text", "In Ontario [e5].")])
    engine = FakeEngine()
    out = await collect(req("What about Ontario?"), engine)
    assert engine.provinces == ["ON"]
    assert "in Ontario" in events(out, "tool_status")[0]["message"]


async def test_unknown_province_is_refused(use_model):
    use_model([("tool", "search_more", {"query": "notice", "province": "Texas"}), ("text", "Only Canada.")])
    engine = FakeEngine()
    out = await collect(req("What about Texas?"), engine)
    assert engine.calls == []
    action = events(out, "done")[0]["actions"][0]
    assert action["ok"] is False and "Unknown province" in action["result"]


async def test_weak_search_result_tells_the_model(use_model):
    calls = use_model([("tool", "search_more", {"query": "dog eviction"}), ("text", "Not covered.")])
    await collect(req("Can my landlord evict me for a dog?"), FakeEngine(score=0.05))
    tool_return = calls["seen"][1][-1].parts[0]
    assert isinstance(tool_return, ToolReturnPart) and "Coverage warning" in tool_return.content


# ── split bars (two fields) ──────────────────────────────────────────────────


def test_cross_counts_split_each_bar_by_second_field():
    cards = {"A": {"outcome": {"group": "sent_back"}}, "B": {"outcome": {"group": "procedural_ruling"}},
             "C": {"outcome": {"group": "sent_back"}}}
    res = stats.cross_counts(EVIDENCE, "jurisdiction", "outcome", cards)
    on = next(b for b in res["bars"] if b["label"] == "Ontario")
    assert on["count"] == 2 and [(s["label"], s["count"]) for s in on["segments"]] == [("Sent back", 2)]
    assert sorted(on["segments"][0]["evidence_ids"]) == ["e1", "e2", "e4"]
    assert res["series"] == ["Sent back", "Procedural ruling"]
    assert sum(s["count"] for b in res["bars"] for s in b["segments"]) == res["total_cases"] == 3
    assert "_ev_by_doc" not in stats.public(res)["bars"][0]


def test_cross_counts_fold_small_groups_into_other():
    evs = [ev(i, f"D{i}", year=2000 + i) for i in range(1, 10)]
    res = stats.cross_counts(evs, "jurisdiction", "year")
    assert len(res["series"]) == stats.MAX_SERIES and res["series"][-1] == "Other"
    assert sum(s["count"] for s in res["bars"][0]["segments"]) == 9


async def test_stats_split_by_reaches_chart(use_model):
    use_model([("tool", "case_stats", {"field": "jurisdiction", "title": "By place and year", "split_by": "year"}),
               ("text", "Ontario has 2 cases [e1].")])
    out = await collect(req("Cases by province and year?"))
    view = events(out, "view_added")[0]["view"]
    assert view["renderer"] == "stacked_bar" and view["spec"]["by"] == "year"
    assert all("segments" in b for b in view["spec"]["bars"])


async def test_graph_build_timeout_is_reported(use_model, monkeypatch):
    import asyncio

    async def slow(*a, **k):
        await asyncio.sleep(5)

    monkeypatch.setattr(views, "build_adhoc", slow)
    real = chat.load_prompt

    def policy(name):
        data = real(name)
        if name == "explore_policy":
            data = {**data, "chat": {**data["chat"], "graph_timeout_s": 0.05}}
        return data

    monkeypatch.setattr(chat, "load_prompt", policy)
    use_model([("tool", "make_graph", {"kind": "comparison", "title": "T", "focus": "f"}), ("text", "No graph [e1].")])
    out = await collect(req("Compare them"))
    act = events(out, "done")[0]["actions"][0]
    assert act["ok"] is False and "TimeoutError" in act["result"]


# ── answer check (verify) ────────────────────────────────────────────────────


def test_cited_units_split_per_line_and_keep_case_names():
    text = ("In Canada (Attorney General) v. Graham the worker had a reasonable alternative [e3]. "
            "Courts deny benefits for better pay [e7].\n* Ask for a leave of absence first [e3].\nNo citation here.")
    units = chat_agent.cited_units(text)
    assert [text[a:b] for a, b, _ in units] == [
        "In Canada (Attorney General) v. Graham the worker had a reasonable alternative [e3].",
        "Courts deny benefits for better pay [e7].",
        "* Ask for a leave of absence first [e3].",  # the list marker goes with it when removed
    ]
    assert units[1][2] == ["e7"]


def _verify_model(unsupported):
    from pydantic_ai.models.function import FunctionModel

    def fn(messages, info):
        return ModelResponse(parts=[TextPart(json.dumps({"unsupported": unsupported}))])
    return FunctionModel(fn)


def _deps():
    from legalrag.explore.chat_tools import ChatDeps
    from legalrag.explore.trace import Trace
    return ChatDeps(question="q", profile=None, passages=list(EVIDENCE), shown=list(EVIDENCE),
                    policy={"prompt_passage_chars": 500},
                    trace=Trace("q", None, "t"), emit=lambda e: None)


async def test_verify_removes_unsupported_sentences(monkeypatch):
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (_verify_model([2]), {}))
    text = ("Notice must be reasonable in these cases [e1]. Courts always award five years of pay [e2]. "
            "The worker in case B lost because he had other options [e3].")
    out, removed = await chat_agent.verify(text, _deps())
    assert removed == ["Courts always award five years of pay [e2]."]
    assert out == ("Notice must be reasonable in these cases [e1]. The worker in case B lost because he had "
                   "other options [e3].")


async def test_verify_keeps_text_when_check_fails(monkeypatch):
    def boom():
        raise RuntimeError("down")
    monkeypatch.setattr(chat_agent, "_model_and_settings", boom)
    text = "Notice must be reasonable in these cases [e1]."
    assert await chat_agent.verify(text, _deps()) == (text, [])


async def test_verify_all_removed_leaves_a_plain_note(monkeypatch):
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (_verify_model([1]), {}))
    out, removed = await chat_agent.verify("Courts always award five years of pay [e2].", _deps())
    assert removed and out == chat_agent.NO_SUPPORT


async def test_verify_checks_uncited_law(monkeypatch):
    seen = {}

    def fn(messages, info):
        seen["prompt"] = str(messages[-1].parts[-1].content)
        return ModelResponse(parts=[TextPart(json.dumps({"unsupported": [2]}))])
    from pydantic_ai.models.function import FunctionModel
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (FunctionModel(fn), {}))
    text = ("The sources do not cover pet clauses in British Columbia [e1]. "
            "Generally, in many jurisdictions landlords cannot evict tenants only for having a pet.")
    out, removed = await chat_agent.verify(text, _deps())
    assert "(no citation)" in seen["prompt"]
    assert removed == ["Generally, in many jurisdictions landlords cannot evict tenants only for having a pet."]
    assert out.startswith("The sources do not cover pet clauses in British Columbia [e1].") and "Generally" not in out


async def test_verify_keeps_answer_when_every_cited_sentence_is_flagged(monkeypatch):
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (_verify_model([1, 2, 3]), {}))
    text = ("Notice must be reasonable in these cases [e1]. Courts look at the length of service [e2]. "
            "The worker in case B lost because he had other options [e3].")
    assert await chat_agent.verify(text, _deps()) == (text, [])


def test_long_fact_question_loses_its_example_list():
    from legalrag.explore.chat_tools import shorten_question
    q = ("Did you have any other reasonable options before quitting, such as asking your employer for a leave of "
         "absence, a schedule change, or a transfer, or did you quit immediately without trying these steps?")
    assert shorten_question(q) == ("Did you have any other reasonable options before quitting, or did you quit "
                                   "immediately without trying these steps?")
    assert shorten_question("Did you ask for a leave first?") == "Did you ask for a leave first?"


def test_uncited_lead_ins_and_source_talk_are_not_checked():
    text = ("Regarding case outcomes, the data shows that out of eleven distinct cases reviewed:\n"
            "The updated sources confirm that the Sale of Goods Act applies to latent defect claims here.\n"
            "Since you are self-represented, contact the court registry or a legal aid clinic for the forms.\n"
            "You must swear an affidavit explaining exactly why the delay happened in your case.")
    units = chat_agent.cited_units(text, uncited_words=8)
    assert [text[a:b] for a, b, _ in units] == [
        "You must swear an affidavit explaining exactly why the delay happened in your case."]


async def test_verify_keeps_both_cited_sentences_when_both_are_flagged(monkeypatch):
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (_verify_model([1, 2]), {}))
    text = "Notice must be reasonable in these cases [e1]. The worker in case B lost because he had other options [e3]."
    assert await chat_agent.verify(text, _deps()) == (text, [])


async def test_verify_keeps_bold_balanced_and_case_abbreviations_whole(monkeypatch):
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (_verify_model([2]), {}))
    text = ("Notice must be reasonable in these cases and depends on the facts [e1].\n\n"
            "**Misconduct vs. disqualification:** misconduct always means a ban of five years [e2]. "
            "The worker in case B lost because he had other options [e3].")
    units = chat_agent.cited_units(text)
    assert text[units[1][0]:units[1][1]].startswith("**Misconduct vs. disqualification:**")
    out, removed = await chat_agent.verify(text, _deps())
    assert "**" not in out.split("\n")[-1] or out.split("\n")[-1].count("**") % 2 == 0


def test_long_history_turn_is_cut_not_rejected():
    from legalrag.explore.chat import ChatTurn
    turn = ChatTurn(role="assistant", text="x" * 12000)
    assert len(turn.text) == 8000


def test_runaway_answer_is_cut_at_a_break():
    from legalrag.explore.chat import CUT_NOTE, cap_answer
    text = "Intro line [e1].\n" + "\n".join(f"* ({i}) Evidence that the offender did thing number {i}." for i in range(400))
    out = cap_answer(text, 6000)
    assert len(out) <= 6000 + len(CUT_NOTE) + 2 and out.endswith(CUT_NOTE)
    assert out.split("\n\n")[0].splitlines()[-1].endswith(".")
    assert cap_answer("short [e1].", 6000) == "short [e1]."


def test_card_fields_read_tian_card_format():
    cards = {"A": {"court_level": "appeal", "outcome": {"group": "sent_back", "succeeded": "brought"}},
             "B": {"court_level": "superior", "outcome": {"group": "unknown", "succeeded": "unclear"}}}
    levels = {b["label"]: b["count"] for b in stats.case_counts(EVIDENCE, "court_level", cards)["bars"]}
    assert levels == {"Appeal courts": 1, "Superior courts": 1, "Unknown": 1}   # C has no card
    won = {b["label"]: b["count"] for b in stats.case_counts(EVIDENCE, "succeeded", cards)["bars"]}
    assert won == {"Side that brought the case": 1, "Unknown": 2}             # "unclear" counts as unknown


def test_prompt_shows_viewed_case_first_and_at_most_max_passages():
    from legalrag.explore.chat import chat_passages
    shown = chat_passages(EVIDENCE, "Sources · Case C · e4", 2)
    assert [p.evidence_id for p in shown] == ["e4", "e1"]
