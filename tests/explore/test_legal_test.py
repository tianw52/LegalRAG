"""From the questions and answers the model writes to the tree the page draws."""

import asyncio

import pytest

from legalrag.explore import views
from legalrag.explore.legal_test import tree_items, turn_reversed
from legalrag.explore.schemas import (
    FactLink, FactLinksOutput, LegalAnswer, LegalQuestion, LegalTestOutput, PlannedView, View, YesFollows,
)


def to(next_id):
    return LegalAnswer(next=next_id, result=None, outcome=None, detail="", evidence_ids=[])


def end(result, outcome="conditional", ids=("e1",)):
    return LegalAnswer(next=None, result=result, outcome=outcome, detail="Because.", evidence_ids=list(ids))


def ask(qid, question, yes, no):
    return LegalQuestion(id=qid, question=question, detail="d", evidence_ids=["e1"], yes=yes, no=no)


def tree(*questions):
    return [(n.id, n.parent, n.edge_label, n.label) for n in tree_items(LegalTestOutput(questions=list(questions)))]


def test_both_answers_hang_under_their_question():
    assert tree(ask("a", "Does the worker run a business?", end("Points to a contractor"), to("b")),
                ask("b", "Does the worker carry a risk of loss?", end("Points to a contractor"), end("No: points to an employee"))) == [
        ("a", None, None, "Does the worker run a business?"),
        ("a_yes", "a", "Yes", "Points to a contractor"),
        ("b", "a", "No", "Does the worker carry a risk of loss?"),
        ("b_yes", "b", "Yes", "Points to a contractor"),
        ("b_no", "b", "No", "Points to an employee")]


def points_to(result, next_id):
    return end(result).model_copy(update={"next": next_id})


def test_factors_show_what_each_answer_points_to_and_go_on():
    assert tree(ask("a", "Does the worker own the tools?", points_to("Points to a contractor", "b"), points_to("Points to an employee", "b")),
                ask("b", "Does the worker risk a loss?", end("Points to a contractor"), end("Points to an employee"))) == [
        ("a", None, None, "Does the worker own the tools?"),
        ("a_yes", "a", "Yes", "Points to a contractor"),
        ("a_no", "a", "No", "Points to an employee"),
        ("b", "a", "Either way", "Does the worker risk a loss?"),
        ("b_yes", "b", "Yes", "Points to a contractor"),
        ("b_no", "b", "No", "Points to an employee")]


def test_a_question_reached_twice_is_drawn_once():
    out = tree(ask("a", "Is it over ten years?", to("b"), to("c")), ask("b", "Is it over two years?", end("Too late"), to("c")),
               ask("c", "Was there a disability?", end("In time"), to("a")))
    assert [(row[2], row[3]) for row in out] == [
        (None, "Is it over ten years?"), ("Yes", "Is it over two years?"), ("Yes", "Too late"),
        ("No", "Was there a disability?"), ("Yes", "In time"), ("No", "Go to the question: Is it over ten years?"),
        ("No", "Go to the question: Was there a disability?")]


def test_answers_that_lead_nowhere_are_left_out():
    assert tree(ask("a", "Is it over ten years?", to("missing"), end("In time")), ask("z", "Is this one used?", end("x"), end("y"))) == [
        ("a", None, None, "Is it over ten years?"), ("a_no", "a", "No", "In time")]
    assert tree_items(LegalTestOutput(questions=[])) == []


async def test_the_view_has_the_format_the_page_draws(monkeypatch):
    out = LegalTestOutput(questions=[ask("a", "Is it over ten years?", end("Too late", "prohibited"), end("In time", ids=("e99",)))])

    async def fake_run(*a, **k):
        return out
    monkeypatch.setattr(views, "_agent", lambda *a, **k: None)
    monkeypatch.setattr(views, "run_agent", fake_run)
    ctx = views.prompt_context("q", None, "")
    view = await views.build_adhoc(PlannedView(kind="legal_test", title="t", purpose="p", focus="f", why_useful="w"), 0, ctx, {"e1"})
    assert view.spec["type"] == "decision_tree"
    assert [(i["edge_label"], i["outcome"], i["evidence_ids"]) for i in view.spec["items"]] == [
        (None, None, ["e1"]), ("Yes", "prohibited", ["e1"]), ("No", "conditional", [])]
    assert view.audit["unbacked_items"] == 1


def test_no_answer_is_lost_when_both_lead_back_to_an_earlier_question():
    out = tree(ask("a", "Is it over ten years?", to("b"), end("In time")), ask("b", "Was there a disability?", to("a"), to("a")))
    assert [(row[1], row[2], row[3]) for row in out[-3:]] == [
        ("b", "Yes", "Go to the question: Is it over ten years?"), ("b", "No", "Go to the question: Is it over ten years?"),
        ("a", "No", "In time")]


def test_source_ids_in_brackets_are_kept():
    answer = LegalAnswer(next=None, result="Too late", outcome=None, detail="", evidence_ids=["[e1]", "e2, e4", "(e1)", " "])
    assert answer.evidence_ids == ["e1", "e2", "e4"]


def turned(questions, belongs_to_yes, always=None):
    """The ids swapped when the reader says the text containing *belongs_to_yes* is the yes."""
    asked = []

    async def reader(question, a, b):
        asked.append(question)
        return YesFollows(yes_means="m", yes=always or ("A" if belongs_to_yes in a else "B"))

    test = LegalTestOutput(questions=questions)
    return asyncio.run(turn_reversed(test, reader)), test, asked


def test_a_result_under_the_opposite_answer_is_moved():
    q = ask("a", "Could the other driver have avoided it?", end("You are liable"), end("You may share the blame"))
    ids, test, asked = turned([q], "share the blame")
    assert ids == ["a"] and len(asked) == 2
    assert (test.questions[0].yes.result, test.questions[0].no.result) == ("You may share the blame", "You are liable")


def test_answers_stay_when_right_or_when_the_reader_only_prefers_one_place():
    q = ask("a", "Is it over two years?", end("Too late"), to("b"))
    last = ask("b", "Was there a disability?", end("In time"), end("Too late"))
    assert turned([q, last], "Too late", always="A")[0] == []
    assert turned([q, last], "Too late", always="unclear")[0] == []
    assert turned([q], "Too late")[0] == []


def test_two_further_questions_are_not_checked():
    q = ask("a", "Is it a Rule 24 motion?", to("b"), to("c"))
    ends = [ask(i, "Was it late?", end("Dismissed"), end("Goes on")) for i in ("b", "c")]
    assert "Is it a Rule 24 motion?" not in turned([q, *ends], "Dismissed")[2]


def test_only_an_answer_word_is_cut_from_a_result():
    out = tree(ask("a", "No-fault benefits apply?", end("No-contact order stays in place"), end("No - it is too late")))
    assert [row[3] for row in out] == ["No-fault benefits apply?", "No-contact order stays in place", "It is too late"]


def test_factors_keep_their_results_when_they_share_the_next_question():
    out = tree_items(LegalTestOutput(questions=[
        ask("a", "Is it a sale?", to("b"), to("c")), ask("b", "Is it new?", points_to("Points to A", "d"), points_to("Points to B", "d")),
        ask("c", "Is it paid?", points_to("Points to C", "d"), points_to("Points to D", "d")),
        ask("d", "Is it late?", end("Too late"), end("In time"))]))
    kept = {n.id: (n.label, n.detail) for n in out}
    assert kept["c_yes"] == ("Points to C", "Because. Then go to the question: Is it late?") and kept["c_no"][0] == "Points to D"
    assert kept["b_yes"][0] == "Points to A" and kept["d_yes"][0] == "Too late"


def test_a_result_on_the_way_to_the_next_question_is_not_lost():
    out = tree_items(LegalTestOutput(questions=[ask("a", "Is it a sale?", points_to("The Act applies", "b"), end("No claim")),
                                                ask("b", "Is it late?", end("Too late"), end("In time"))]))
    assert out[0].detail == "d With yes: The Act applies."


def test_a_result_that_only_says_go_on_is_not_shown():
    out = tree_items(LegalTestOutput(questions=[
        ask("a", "Is it a sale?", points_to("Proceed to check the date", "b"), end("No claim")),
        ask("b", "Was it signed?", points_to("Continue to the next step", "c"), points_to("Go to the next step", "c")),
        ask("c", "Is it late?", end("Proceed to trial"), end("In time"))]))
    assert [n.id for n in out] == ["a", "c", "c_yes", "c_no", "a_no"]
    assert out[0].detail == "d" and out[2].label == "Proceed to trial"


def test_a_question_that_decides_nothing_is_folded_away():
    out = tree_items(LegalTestOutput(questions=[
        ask("a", "Were there five years without a step?", to("b"), to("c")),
        ask("b", "Is there an exception?", end("The court must dismiss the action."), end("the court must dismiss the action")),
        ask("c", "Is the case complex?", to("d"), to("d")), ask("d", "Is there prejudice?", end("Dismissed"), end("It goes on"))]))
    assert [(n.id, n.parent, n.edge_label, n.label) for n in out] == [
        ("a", None, None, "Were there five years without a step?"), ("a_yes", "a", "Yes", "The court must dismiss the action."),
        ("d", "a", "No", "Is there prejudice?"), ("d_yes", "d", "Yes", "Dismissed"), ("d_no", "d", "No", "It goes on")]
    assert out[1].detail == "d Because." and out[1].evidence_ids == ["e1"]
    assert [row[0] for row in tree(ask("a", "Is it a civil case?", to("b"), to("b")), ask("b", "Is it late?", end("Barred"), end("In time")))] == [
        "b", "b_yes", "b_no"]


@pytest.mark.parametrize(("question", "own"), [
    ("My kid got into a fight.", True), ("Can I appeal?", True), ("What are our rights?", True),
    ("What are the penalties for someone who enters another person's home?", False), ("When is evidence of use admissible?", False),
])
def test_who_the_texts_talk_about(question, own):
    assert ("own situation" in views.reader_rule(question)) is own


async def test_questions_are_tied_to_the_facts_they_ask_about(monkeypatch):
    items = tree_items(LegalTestOutput(questions=[
        ask("a", "Did you enter without permission?", to("b"), end("No offence")),
        ask("b", "Were you told to leave?", end("An offence"), end("No offence"))]))
    test = View(view_id="adhoc_0", kind="legal_test", source="agent", title="t", spec={"items": [n.model_dump() for n in items]})
    facts = View(view_id="fact_toggle", kind="fact_toggle", source="llm", title="f",
                 spec={"facts": [{"id": "f1", "text": "You had permission."}, {"id": "f2", "text": "You were told to leave."}]})
    links = [FactLink(question_id=q, fact_id=f, when_true=w) for q, f, w in [
        ("a", "f1", "no"), ("a", "f2", "yes"),  # a question keeps its first fact
        ("b", "f1", "yes"), ("b", "f9", "yes"), ("b_yes", "f2", "yes"),  # used, unknown, not a question
        ("b", "f2", "yes")]]

    async def fake_run(*a, **k):
        return FactLinksOutput(links=links)
    monkeypatch.setattr(views, "_agent", lambda *a, **k: None)
    monkeypatch.setattr(views, "run_agent", fake_run)
    linked = await views.link_facts(test, facts)
    got = {n["id"]: (n["fact_id"], n["fact_answer"]) for n in linked.spec["items"]}
    assert got["a"] == ("f1", "no") and got["b"] == ("f2", "yes") and got["b_yes"] == (None, None)
    assert linked.audit["linked_facts"] == 2
    assert test.spec["items"][0]["fact_id"] is None  # the first copy went to the page already
