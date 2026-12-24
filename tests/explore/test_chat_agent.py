"""Chat agent with actions, with the LLM replaced by a scripted FunctionModel.

Covers: event stream, new source ids, citation check, stats numbers from code,
graph grounding, ask_fact, action limits, router mode, history summary.
"""

import json

import pytest
from pydantic_ai.messages import (
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from legalrag.explore import answer_text, chat, chat_agent, chat_tools, stats, views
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

    async def stream_fn(messages, info: AgentInfo):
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


@pytest.fixture(autouse=True)
def _no_times_file(monkeypatch):
    """Step durations stay in memory: tests must not write logs/chat_step_times.jsonl."""
    from legalrag.explore import timing
    monkeypatch.setattr(timing, "_TIMES", timing.StepTimes(path=None))


@pytest.fixture
def use_model(monkeypatch):
    monkeypatch.setattr(chat_tools, "load_case_cards", lambda engine, doc_ids: {})

    async def no_check(text, deps):
        return chat_agent.Checked(text, [], [])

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



def test_case_counts_are_per_distinct_case():
    res = stats.case_counts(EVIDENCE, "jurisdiction")
    assert res["total_cases"] == 3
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
    use_model([("tool", "make_chart", {"field": "jurisdiction"}),
               ("text", "Two of the three cases are from Ontario [e1, e4] and one is federal [e3] [e99].")])
    out = await collect(req("Which provinces are these cases from?"))
    view = events(out, "view_added")[0]["view"]
    assert view["view_id"] == "chat_1" and view["source"] == "chat" and view["kind"] == "stats_chart"
    assert [(b["label"], b["count"]) for b in view["spec"]["bars"]] == [("Ontario", 2), ("Federal", 1)]
    done = events(out, "done")[0]
    assert "e99" not in done["answer"]
    assert done["evidence_ids"] == ["e1", "e4", "e3"]
    assert done["actions"][0]["tool"] == "make_chart"


async def test_stats_unknown_field_tells_model_no_data(use_model):
    calls = use_model([("tool", "make_chart", {"field": "outcome"}),
                       ("text", "Outcome data is not available for these sources.")])
    out = await collect(req("How did these cases end?"))
    assert not events(out, "view_added")
    returned = [p for m in calls["seen"][-1] for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert "cannot be counted" in returned[-1].content


CARDS = {d: {"court_level": lvl, "word_count": n, "cited_count": 2} for d, lvl, n in
         [("A", "superior", 4000), ("B", "federal", 9000), ("C", "superior", 6000)]}


async def test_design_chart_draws_the_fields_the_model_picked(use_model, monkeypatch):
    monkeypatch.setattr(chat_tools, "load_case_cards", lambda engine, ids: CARDS)
    use_model([("tool", "design_chart", {"x": "year", "y": "word_count", "color": "court_level"}),
               ("text", "The longest decision is the federal one [e3].")])
    out = await collect(req("Are newer decisions longer?"))
    view = events(out, "view_added")[0]["view"]
    assert view["kind"] == "stats_chart" and view["renderer"] == "vega" and view["spec"]["designed"]
    assert view["spec"]["total_cases"] == 3
    assert events(out, "done")[0]["actions"][0]["tool"] == "design_chart"


async def test_design_chart_says_why_a_design_cannot_be_drawn(use_model):
    calls = use_model([("tool", "design_chart", {"x": "year", "y": "word_count"}),
                       ("text", "The length of these decisions is not known [e1].")])
    out = await collect(req("Are newer decisions longer?"))
    assert not events(out, "view_added")
    returned = [p for m in calls["seen"][-1] for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert returned[-1].content.startswith("Chart not drawn: no value of word_count")



async def test_search_more_adds_sources_with_next_ids(use_model):
    use_model([("tool", "search_more", {"query": "constructive dismissal BC"}),
               ("text", "A BC case treats this as constructive dismissal [e5].")])
    engine = FakeEngine()
    out = await collect(req("What about constructive dismissal?"), engine)
    added = events(out, "evidence_added")[0]["items"]
    assert [p["evidence_id"] for p in added] == ["e5", "e6"]
    assert engine.calls[0][1] == 5 and engine.calls[0][2] == {"c1", "c2", "c3", "c4"}
    assert events(out, "done")[0]["evidence_ids"] == ["e5"]
    assert events(out, "done")[0]["trace_id"] in engine.traces._items


async def test_search_limit(use_model):
    steps = [("tool", "search_more", {"query": f"q{i}"}) for i in range(3)] + [("text", "Done [e5].")]
    calls = use_model(steps)
    out = await collect(req("Search a lot"), FakeEngine())
    assert len(events(out, "evidence_added")) == 2
    returned = [p.content for m in calls["seen"][-1] for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert "limit" in returned[-1].lower()


async def test_search_without_engine(use_model):
    use_model([("tool", "search_more", {"query": "x"}), ("text", "Not covered.")])
    out = await collect(req("Anything new?"), None)
    assert not events(out, "evidence_added")
    assert events(out, "done")[0]["actions"][0]["ok"] is False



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



def fake_view(backed):
    return View(view_id="adhoc_0", kind="comparison", source="agent", title="t", renderer="matrix",
                spec={"type": "matrix"}, audit={"backed_items": backed, "unbacked_items": 1})


async def test_make_graph_view_gets_chat_id(use_model, monkeypatch):
    async def build(planned, index, ctx, valid_ids, trace=None, **_):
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


@pytest.mark.parametrize("call", [
    ("open_case", {"evidence_id": "e1"}),
    ("make_chart", {"field": "year"}),
])
async def test_a_model_that_never_stops_calling_tools_still_answers(monkeypatch, call):
    """Tools are taken away after the last action, so the reply is an answer and not an error."""
    from pydantic_ai.models.function import FunctionModel

    def fn(messages, info):
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart(*call)])
        return ModelResponse(parts=[TextPart("Notice must be reasonable in these cases.")])

    async def no_check(text, deps):
        return chat_agent.Checked(text, [], [])
    monkeypatch.setattr(chat_agent, "verify", no_check)
    monkeypatch.setattr(chat_tools, "load_case_cards", lambda engine, doc_ids: {})
    monkeypatch.setitem(chat_agent.load_prompt("explore_policy")["chat"], "stream", False)
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (FunctionModel(fn), {}))
    out = await collect(req("What is the notice rule?", mode="tools"))
    assert not events(out, "error")
    assert events(out, "done")[0]["answer"].startswith("Notice must be reasonable")


async def test_action_limit(use_model, monkeypatch):
    async def build(*a, **k):
        return fake_view(3)
    monkeypatch.setattr(views, "build_adhoc", build)
    steps = [("tool", "make_graph", {"kind": "comparison", "title": f"g{i}", "focus": "f"}) for i in range(5)]
    use_model(steps + [("text", "Done [e1].")])
    out = await collect(req("Many graphs"))
    assert len(events(out, "view_added")) == 4


async def test_open_case(use_model):
    calls = use_model([("tool", "open_case", {"evidence_id": "e3"}), ("text", "The reasons say more [e3].")])
    await collect(req("Read more of case B"), FakeEngine())
    returned = [p.content for m in calls["seen"][-1] for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert "cite it as [e3]" in returned[-1]



async def test_router_mode_runs_one_action(use_model):
    decision = {"action": "make_chart", "field": "year"}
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


async def test_a_question_about_the_sources_is_answered(use_model):
    use_model([("tool", "ask_fact", {"question": "Did you have a contract?", "why": "It matters."}),
               ("text", "The first case matters most because it is about notice [e1].")])
    out = await collect(req("Going back to my question: which one source matters most for me, and why?"))
    assert not events(out, "fact_question")
    assert events(out, "done")[0]["answer"].startswith("The first case")


@pytest.mark.parametrize(("message", "about"), [
    ("Which case helps me the most?", True), ("Which of these decisions is binding?", True),
    ("What do these cases say about notice?", True), ("What happens in my case if I was fired?", False),
    ("Which province's rules apply to me?", False), ("Will I win my case?", False), ("What did my boss do wrong?", False),
])
def test_which_messages_are_about_the_sources(message, about):
    assert bool(chat._ABOUT_SOURCES.search(message)) is about


async def test_router_answers_instead_of_second_question(use_model):
    use_model([("text", '{"action": "ask_fact", "question": "Did you have a contract?", "why": "It matters."}'),
               ("text", "With six years of service, notice is longer [e1].")])
    fact = chat.ChatFact(question="How long did you work there?", answer="6 years")
    out = await collect(req("How long did you work there? 6 years", facts=[fact], mode="router"))
    assert not events(out, "fact_question")
    assert events(out, "done")[0]["answer"].startswith("With six years")



async def test_answer_text_streams_before_done(use_model):
    use_model([("text", "Notice depends on the contract [e1].")])
    out = await collect(req("How much notice?"))
    deltas = events(out, "delta")
    assert len(deltas) >= 2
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


LEAK = 'make_chart\n{\n  "field": "year"\n}'


async def test_a_tool_call_written_as_text_is_asked_for_again(use_model):
    use_model([("text", LEAK), ("tool", "make_chart", {"field": "year"}), ("text", "The chart shows the years.")])
    out = await collect(req("How many cases per year?"))
    assert events(out, "view_added")
    assert events(out, "done")[0]["answer"] == "The chart shows the years."


async def test_a_tool_call_as_text_is_never_shown(use_model):
    use_model([("text", LEAK), ("text", LEAK)])
    answer = events(await collect(req("How many cases per year?")), "done")[0]["answer"]
    assert "{" not in answer and "couldn't" in answer


@pytest.mark.parametrize("text", ["search_more[1]", "search_more", 'search_more query="right to counsel"'])
async def test_other_forms_of_a_tool_call_as_text(use_model, text):
    use_model([("text", text), ("text", "Notice must be reasonable.")])
    assert events(await collect(req("What is the rule?")), "done")[0]["answer"] == "Notice must be reasonable."


async def test_an_answer_behind_a_written_tool_call_is_kept(use_model):
    glued = 'search_more(query="material facts")Notice must be reasonable.'
    use_model([("text", glued), ("text", glued)])
    assert events(await collect(req("What is the rule?")), "done")[0]["answer"] == "Notice must be reasonable."


async def test_tool_names_are_not_shown(use_model):
    named = "search_more is unavailable right now, so I use the sources I have. Notice must be reasonable."
    use_model([("text", named), ("text", named)])
    assert events(await collect(req("What is the rule?")), "done")[0]["answer"] == "Notice must be reasonable."


async def test_a_chart_that_was_never_made_is_asked_for(use_model):
    use_model([("text", "The chart shows the breakdown."), ("tool", "make_chart", {"field": "year"}),
               ("text", "The chart shows the years.")])
    out = await collect(req("How many cases per year?"))
    assert len(events(out, "view_added")) == 1
    assert events(out, "done")[0]["answer"] == "The chart shows the years."


async def test_an_answer_about_an_earlier_chart_is_kept(use_model):
    use_model([("text", "The chart above shows that most cases are recent.")])
    assert events(await collect(req("What does it mean?")), "done")[0]["answer"].startswith("The chart above shows")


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
    assert "in Ontario" in next(e for e in events(out, "step_start") if e["kind"] == "search_more")["message"]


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
    use_model([("tool", "make_chart", {"field": "jurisdiction", "split_by": "year"}),
               ("text", "Ontario has 2 cases [e1].")])
    out = await collect(req("Cases by province and year?"))
    view = events(out, "view_added")[0]["view"]
    assert view["renderer"] == "vega" and view["spec"]["chart"] == "heatmap" and view["spec"]["by"] == "year"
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



def test_cited_units_split_per_line_and_keep_case_names():
    text = ("In Canada (Attorney General) v. Graham the worker had a reasonable alternative [e3]. "
            "Courts deny benefits for better pay [e7].\n* Ask for a leave of absence first [e3].\nNo citation here.")
    units = answer_text.units(text)
    assert [text[u.start:u.end] for u in units] == [
        "In Canada (Attorney General) v. Graham the worker had a reasonable alternative [e3].",
        "Courts deny benefits for better pay [e7].",
        "Ask for a leave of absence first [e3].",
    ]
    assert units[1].ids == ("e7",)


def _check_model(verdicts, uncited=()):
    """Answers each check call: *verdicts* maps a piece of the sentence to a verdict or to its corrected text."""
    from pydantic_ai.models.function import FunctionModel

    def fn(messages, info):
        prompt = str(messages[-1].parts[-1].content)
        if "Sentences:" in prompt:
            return ModelResponse(parts=[TextPart(json.dumps({"unsupported": list(uncited)}))])
        sentence = prompt.split("Sentence: ")[1]
        found = next((v for k, v in verdicts.items() if k in sentence), "KEEP")
        verdict, fixed = (found, "") if found in ("KEEP", "DROP") else ("FIX", found)
        return ModelResponse(parts=[TextPart(json.dumps({"quote": "", "missing": "", "verdict": verdict, "fixed": fixed}))])
    return FunctionModel(fn)


def use_check(monkeypatch, verdicts, uncited=()):
    monkeypatch.setattr(chat_agent, "_model_and_settings", lambda: (_check_model(verdicts, uncited), {}))


def _deps():
    from legalrag.explore.chat_tools import ChatDeps
    from legalrag.explore.trace import Trace
    return ChatDeps(question="q", profile=None, passages=list(EVIDENCE), shown=list(EVIDENCE),
                    policy={"prompt_passage_chars": 500},
                    trace=Trace("q", None, "t"), emit=lambda e: None)


TEXT = ("Notice must be reasonable in these cases [e1]. Courts always award five years of pay [e2]. "
        "The worker in case B lost because he had other options [e3].")


async def test_verify_removes_unsupported_sentences(monkeypatch):
    use_check(monkeypatch, {"five years": "DROP"})
    out = await chat_agent.verify(TEXT, _deps())
    assert out.removed == ["Courts always award five years of pay [e2]."] and out.corrected == []
    assert out.text == ("Notice must be reasonable in these cases [e1]. The worker in case B lost because he had "
                        "other options [e3].")


async def test_verify_corrects_a_sentence_and_keeps_its_citation(monkeypatch):
    use_check(monkeypatch, {"five years": "One court awarded five months of pay."})
    out = await chat_agent.verify(TEXT, _deps())
    assert "cases [e1]. One court awarded five months of pay [e2]. The worker" in out.text
    assert out.corrected == [{"before": "Courts always award five years of pay [e2].",
                              "after": "One court awarded five months of pay [e2]."}]
    assert out.removed == []


async def test_verify_keeps_list_marker_and_label_of_a_corrected_sentence(monkeypatch):
    use_check(monkeypatch, {"five years": "Pay: one court awarded 'five months' of pay"})
    text = "Two points matter here for you:\n* **Pay:** courts always award five years of pay [e2, e9].\n* Notice must be reasonable in all these cases [e1]."
    out = await chat_agent.verify(text, _deps())
    assert out.text.split("\n")[1] == "* **Pay:** one court awarded 'five months' of pay [e2]."


async def test_verify_keeps_text_when_check_fails(monkeypatch):
    def boom():
        raise RuntimeError("down")
    monkeypatch.setattr(chat_agent, "_model_and_settings", boom)
    text = "Notice must be reasonable in these cases [e1]."
    assert await chat_agent.verify(text, _deps()) == (text, [], [])


async def test_one_failed_check_leaves_the_others_working(monkeypatch):
    real = chat_agent._check

    async def flaky(*a, **words):
        if "Notice" in words.get("sentence", ""):
            raise RuntimeError("timeout")
        return await real(*a, **words)
    use_check(monkeypatch, {"five years": "DROP", "Notice": "DROP"})
    monkeypatch.setattr(chat_agent, "_check", flaky)
    out = await chat_agent.verify(TEXT, _deps())
    assert out.text.startswith("Notice must be") and len(out.removed) == 1


async def test_verify_all_removed_leaves_a_plain_note(monkeypatch):
    use_check(monkeypatch, {"five years": "DROP"})
    out = await chat_agent.verify("Courts always award five years of pay [e2].", _deps())
    assert out.removed and out.text == chat_agent.NO_SUPPORT


async def test_verify_checks_uncited_law(monkeypatch):
    use_check(monkeypatch, {}, uncited=[1])
    law = "Generally, in many jurisdictions landlords cannot evict tenants only for having a pet."
    out = await chat_agent.verify("The sources do not cover pet clauses in British Columbia [e1].\n\n" + law, _deps())
    assert out.removed == [law]
    assert out.text.startswith("The sources do not cover pet clauses in British Columbia [e1].") and "Generally" not in out.text


async def test_verify_keeps_bold_balanced_and_case_abbreviations_whole(monkeypatch):
    use_check(monkeypatch, {"misconduct always": "DROP"})
    text = ("Notice must be reasonable in these cases and depends on the facts [e1].\n\n"
            "**Misconduct vs. disqualification:** misconduct always means a ban of five years [e2]. "
            "The worker in case B lost because he had other options [e3].")
    out = await chat_agent.verify(text, _deps())
    assert out.removed == ["misconduct always means a ban of five years [e2]."]
    assert out.text.split("\n")[-1] == ("**Misconduct vs. disqualification:** The worker in case B lost because he had "
                                        "other options [e3].")


async def test_the_check_knows_what_the_user_said(monkeypatch):
    seen = []

    async def record(name, output, passages, deps, **words):
        seen.append(deps.said)
        return chat_agent.SentenceCheck(quote="", missing="", verdict="KEEP", fixed="")
    monkeypatch.setattr(chat_agent, "_check", record)
    deps = _deps()
    deps.said = chat._said(req("Which case matters most for me?", history=[
        {"role": "user", "text": "I quit in June."}, {"role": "assistant", "text": "Graham lost [e1]."}]))
    await chat_agent.verify("The case that matters most for you is Graham [e1].", deps)
    assert "- I quit in June.\n- Which case matters most for me?" in seen[0] and "Graham" not in seen[0]


async def test_an_answer_without_citations_is_checked_too(monkeypatch):
    use_check(monkeypatch, {}, uncited=[1])
    out = await chat_agent.verify("Your landlord can evict you at any time without any notice.", _deps())
    assert out.removed and out.text == chat_agent.NO_SUPPORT


async def test_a_short_supported_answer_gets_no_note(monkeypatch):
    use_check(monkeypatch, {"five years": "DROP"})
    out = await chat_agent.verify("Yes. You can appeal the order within 15 days [e1]. Courts always give five years [e2].", _deps())
    assert out.text == "Yes. You can appeal the order within 15 days [e1]."


def test_long_fact_question_loses_its_example_list():
    from legalrag.explore.chat_tools import shorten_question
    q = ("Did you have any other reasonable options before quitting, such as asking your employer for a leave of "
         "absence, a schedule change, or a transfer, or did you quit immediately without trying these steps?")
    assert shorten_question(q) == ("Did you have any other reasonable options before quitting, or did you quit "
                                   "immediately without trying these steps?")
    assert shorten_question("Did you ask for a leave first?") == "Did you ask for a leave first?"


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
    assert levels == {"Appeal courts": 1, "Superior courts": 1, "Unknown": 1}
    won = {b["label"]: b["count"] for b in stats.case_counts(EVIDENCE, "succeeded", cards)["bars"]}
    assert won == {"Side that brought the case": 1, "Unknown": 2}


def test_prompt_shows_viewed_case_first_and_at_most_max_passages():
    from legalrag.explore.chat import chat_passages
    shown = chat_passages(EVIDENCE, "Sources · Case C · e4", 2)
    assert [p.evidence_id for p in shown] == ["e4", "e1"]



@pytest.fixture
def fresh_times(monkeypatch):
    from legalrag.explore import timing
    store = timing.StepTimes(path=None)
    monkeypatch.setattr(timing, "_TIMES", store)
    return store


async def test_steps_cover_reading_actions_and_writing(use_model, fresh_times):
    use_model([("tool", "search_more", {"query": "probation"}), ("text", "On probation, notice is short [e5].")])
    out = await collect(req("What about probation?"), FakeEngine())
    starts = [e["kind"] for e in events(out, "step_start")]
    assert starts == ["think", "search_more", "think_more", "write", "verify"]
    ends = {e["id"]: e for e in events(out, "step_end")}
    assert {e["id"] for e in events(out, "step_start")} == set(ends)
    assert all(e["ok"] for e in ends.values())
    done = events(out, "done")[0]
    assert done["total_s"] >= 0
    assert fresh_times.estimate("search_more", "") is None


async def test_failed_action_step_is_not_used_for_estimates(use_model, fresh_times):
    use_model([("tool", "make_chart", {"field": "court", "evidence_ids": ["e999"]}),
               ("text", "Done.")])
    out = await collect(req("Count by court"))
    assert all(e["ok"] for e in events(out, "step_end") if e["kind"] != "make_chart")



async def test_few_cases_a_year_are_drawn_as_a_timeline(use_model):
    use_model([("tool", "make_chart", {"field": "year", "chart": "line"}),
               ("text", "Cases run from 2018 to 2021 [e3, e4].")])
    out = await collect(req("Show the years as a line"))
    view = events(out, "view_added")[0]["view"]
    assert view["renderer"] == "vega" and view["spec"]["chart"] == "timeline"
    vega = view["spec"]["vega_lite"]
    assert vega["mark"]["type"] == "circle"
    assert sorted(r["year"] for r in vega["data"]["values"]) == [2018, 2020, 2021]


async def test_too_few_cases_get_no_chart_and_the_counts_in_words(use_model):
    calls = use_model([("tool", "make_chart", {"field": "court", "evidence_ids": ["e3"]}),
                       ("text", "The one case is from the Federal Court [e3].")])
    out = await collect(req("Which court is e3 from? chart"))
    assert not events(out, "view_added")
    returned = [p.content for m in calls["seen"][-1] for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
    assert returned[0].startswith("No chart drawn: only 1 case") and "Federal Court: 1 case" in returned[0]


async def test_only_one_chart_per_message(use_model):
    use_model([("tool", "make_chart", {"field": "court"}),
               ("tool", "make_chart", {"field": "year"}),
               ("text", "Here are the courts [e1].")])
    out = await collect(req("Which courts?"))
    assert len(events(out, "view_added")) == 1
    assert [a["ok"] for a in events(out, "done")[0]["actions"]] == [True, False]


def test_chart_named_as_a_source_is_removed():
    text, cited = chat.clean_citations("Four cases went each way [chart]. Two were appeals [e1] [Chart data].", {"e1"})
    assert text == "Four cases went each way. Two were appeals [e1]." and cited == ["e1"]
    text, _ = chat.clean_citations("Most are federal [Chart: Source of EI decisions].", {"e1"})
    assert text == "Most are federal."


async def test_who_won_chart_is_titled_from_the_field_not_a_party(use_model, monkeypatch):
    cards = {"A": {"outcome": {"group": "sent_back", "succeeded": "brought"}},
             "B": {"outcome": {"group": "unknown", "succeeded": "unclear"}}}
    monkeypatch.setattr(chat_tools, "load_case_cards", lambda engine, doc_ids: cards)
    use_model([("tool", "make_chart", {"field": "succeeded"}),
               ("text", "The side that brought the case won once [e3].")])
    out = await collect(req("Who won? chart please"))
    view = events(out, "view_added")[0]["view"]
    assert view["title"] == "Cases by who the result favours" and view["spec"]["chart"] == "share"


async def test_a_chart_call_with_a_title_still_works_and_the_app_titles_it(use_model):
    use_model([("tool", "make_chart", {"field": "jurisdiction", "title": "How often the worker won"}),
               ("text", "Two cases are from Ontario [e1].")])
    out = await collect(req("Which provinces?"))
    assert [e["view"]["title"] for e in events(out, "view_added")] == ["Cases by jurisdiction"]


async def test_graph_progress_names_the_parts_as_they_are_written(use_model, monkeypatch):
    async def build(*a, on_part, **k):
        on_part(1, "Notice")
        on_part(2, "Damages")
        return fake_view(2)
    monkeypatch.setattr(views, "build_adhoc", build)
    use_model([("tool", "make_graph", {"kind": "comparison", "title": "T", "focus": "f"}), ("text", "Done [e1].")])
    out = await collect(req("Compare"))
    start = next(e for e in events(out, "step_start") if e["kind"] == "make_graph")
    progress = events(out, "step_progress")
    assert {e["id"] for e in progress} == {start["id"]}
    assert [e["text"] for e in progress][1:] == ["1 part so far: Notice", "2 parts so far: Damages"]


async def test_part_reader_counts_finished_names_only():
    seen = []

    async def stream(chunks):
        yield PartStartEvent(index=0, part=TextPart(content=chunks[0]))
        for c in chunks[1:]:
            yield PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=c))

    read = views.part_reader(lambda n, name: seen.append((n, name)))
    await read(None, stream(['{"nodes": [{"id": "a", "label": "Is it ', 'a \\"job\\"?"', ', "detail": "x"}, {"label": "Yes', '"}]}']))
    assert seen == [(1, 'Is it a "job"?'), (2, "Yes")]
    await read(None, stream(['{"nodes": [{"label": "Again"}]}']))
    assert seen[-1] == (1, "Again")
