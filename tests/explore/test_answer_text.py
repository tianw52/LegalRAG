"""Cutting a chat answer into sentences and putting corrected ones back (explore/answer_text.py)."""

from __future__ import annotations

import pytest

from legalrag.explore.answer_text import apply, corrected, lost_citations, plain, units


def cut(text, uncited_words=0):
    return [text[u.start:u.end] for u in units(text, uncited_words)]


def without(text, *parts):
    """*text* after the sentences that contain one of *parts* are removed."""
    return apply(text, {u: "" for u in units(text, 1) if any(p in text[u.start:u.end] for p in parts)})


@pytest.mark.parametrize(("text", "sentences"), [
    ("Your landlord can evict you without notice. [e1] The rent can go up once every year.",
     ["Your landlord can evict you without notice. [e1]", "The rent can go up once every year."]),
    ("He lost his case on appeal. [e7] shows why the worker lost.",
     ["He lost his case on appeal.", "[e7] shows why the worker lost."]),
    ("The tribunal found that Mr. Smith was not owed any notice [e1]. He appealed that decision [e2].",
     ["The tribunal found that Mr. Smith was not owed any notice [e1].", "He appealed that decision [e2]."]),
    ("In R. v. K.J.M. the Court set out a test [e1]. See Smith v. Jones Ltd. Inc. for the rest [e2].",
     ["In R. v. K.J.M. the Court set out a test [e1].", "See Smith v. Jones Ltd. Inc. for the rest [e2]."]),
    ('The court said the tenant "must pay." The landlord may then change the locks [e1].',
     ['The court said the tenant "must pay."', "The landlord may then change the locks [e1]."]),
    ("Le locataire doit payer le loyer [e1]. À défaut il sera expulsé sans recours.",
     ["Le locataire doit payer le loyer [e1].", "À défaut il sera expulsé sans recours."]),
    ("The deadline is very short [e1]. 30 days after the order you lose the right.",
     ["The deadline is very short [e1].", "30 days after the order you lose the right."]),
    ("No. You cannot appeal after 30 days [e1].", ["No.", "You cannot appeal after 30 days [e1]."]),
])
def test_sentences(text, sentences):
    assert cut(text, 1) == sentences


def test_label_and_list_marker_are_not_part_of_the_sentence():
    text = "Two points:\n* **Time limit:** you have two years to sue [e1].\n2. **Notice**: it must be in writing [e2]."
    found = units(text)
    assert [(u.label, text[u.start:u.end]) for u in found] == [
        ("Time limit", "you have two years to sue [e1]."), ("Notice", "it must be in writing [e2].")]
    assert plain(text, found[0]) == "you have two years to sue."


@pytest.mark.parametrize(("sentence", "checked"), [
    ("Police may search your home at any time without a warrant.", True),
    ("You lose your claim if the documents are not filed within ten days.", True),
    ("The timeline for filing an appeal is thirty days in every province.", True),
    ("Your sources of income decide how much support you must pay.", True),
    ("The sources here do not cover pet clauses in British Columbia.", False),
    ("You should talk to a lawyer or a legal aid clinic about this.", False),
    ("Since you are self-represented, contact the court registry for the forms.", False),
    ("The chart shows that most of the cases come from Ontario.", False),
    ("If you are arrested, ask for a lawyer and police must stop all questioning until one arrives.", True),
    ("You have no right to talk to a lawyer until police have finished questioning you.", True),
])
def test_which_uncited_sentences_are_checked(sentence, checked):
    assert bool(units(sentence, uncited_words=8)) is checked


def test_one_citation_covers_its_paragraph():
    text = ("A driver who runs a red light broke the law. They must prove the other driver could have stopped [e3]. "
            "The judge decides which driver to believe in the end.\n\nMost courts will not make you pay costs at all.")
    assert [u.ids for u in units(text, uncited_words=8)] == [("e3",), ("e3",), ("e3",), ()]
    assert [u.ids for u in units(text)] == [("e3",)]


def test_a_condition_stays_when_one_of_its_sentences_goes():
    text = ("* **If you are a union member:** you cannot sue your employer at all [e1]. "
            "You must file within 30 days of the event [e2].")
    assert without(text, "cannot sue") == "* **If you are a union member:** You must file within 30 days of the event [e2]."


def test_a_line_goes_with_its_last_sentence_and_a_list_with_its_introduction():
    text = "Rules first [e1].\n\nYou have two options:\n* **Appeal:** you can appeal the order [e2].\n* You can pay the fine now [e3].\n\nAct soon."
    assert without(text, "can appeal") == ("Rules first [e1].\n\nYou have two options:\n* You can pay the fine now [e3].\n\nAct soon.")
    assert without(text, "can appeal", "can pay") == "Rules first [e1].\n\nAct soon."


def test_a_heading_goes_with_everything_under_it():
    text = "**1. Costs**\n\nYou always pay all the costs [e1].\n\n## Time\nYou have two years to sue [e2]."
    assert without(text, "pay all") == "## Time\nYou have two years to sue [e2]."
    assert without(text, "two years") == "**1. Costs**\n\nYou always pay all the costs [e1]."


def test_nothing_is_left_that_introduced_only_what_went():
    text = ("- **If you are in a union:**\n  - You must file a grievance within ten days [e1].\n"
            "- **If you are not in a union:**\n  - You may sue your employer in court [e2].")
    assert without(text, "grievance") == "- **If you are not in a union:**\n  - You may sue your employer in court [e2]."
    text = "First point here [e3].\n\nIf you are in a union:\nYou must file a grievance soon [e1].\n\n## Time\nYou have two years to sue [e2]."
    assert without(text, "grievance") == "First point here [e3].\n\n## Time\nYou have two years to sue [e2]."
    text = "## Costs\n### In court\nYou always pay all the costs [e1].\n## Time\nYou have two years to sue [e2]."
    assert without(text, "pay all") == "## Time\nYou have two years to sue [e2]."


def test_a_condition_stays_for_the_paragraph_that_is_left_under_it():
    text = "If you are in a union:\nYou must file a grievance soon [e1].\n\nYou may also call the labour board [e2]."
    assert without(text, "grievance") == "If you are in a union:\n\nYou may also call the labour board [e2]."


@pytest.mark.parametrize(("label", "fixed", "result"), [
    ("If you are in a union", "If you are not in a union: you may sue your employer in court.", None),
    ("If you are in a union", "If you are in a union: you may file a grievance.", "you may file a grievance [e1]."),
    ("Notice", "No notice is owed: the employer had just cause to end it.", "No notice is owed: the employer had just cause to end it [e1]."),
    ("Within 30 days", "Within days: you can appeal the order.", "Within days: you can appeal the order [e1]."),
    ("Time limits", "The time limit: you have two years to sue.", "you have two years to sue [e1]."),
])
def test_a_label_is_only_dropped_when_it_says_the_same(label, fixed, result):
    text = f"- **{label}:** you may never sue your employer for anything in court [e1]."
    assert corrected(text, units(text)[0], fixed, ["e1"]) == result


def test_table_rows():
    text = ("| Topic | Rule |\n|---|---|\n| Notice | Two weeks are required [e1]. Longer notice never applies [e2] |\n"
            "| Time limit | You have ten years to sue [e1] |")
    first, second = units(text)
    assert first.ids == ("e1", "e2")
    assert corrected(text, second, "| Time limit | You have two years to sue |", ["e1"]) == \
        "| Time limit | You have two years to sue [e1] |"
    assert corrected(text, second, "You have two years to sue.", ["e1"]) is None
    assert apply(text, {second: ""}).split("\n")[-1].startswith("| Notice")
    assert apply(text, {first: "", second: ""}) == ""


@pytest.mark.parametrize(("fixed", "result"), [
    ("Notice: it depends on how long you worked there", "it depends on how long you worked there [e1]."),
    ("Notice periods depend on how long you worked", "Notice periods depend on how long you worked [e1]."),
    ("The notice: it depends on how long you worked there", "it depends on how long you worked there [e1]."),
    ("The passages do not say how long the notice is", "The sources do not say how long the notice is [e1]."),
    ("In one case: the boss gave two weeks of pay", "In one case: the boss gave two weeks of pay [e1]."),
    ("* It depends on how long you worked there.", "It depends on how long you worked there [e1]."),
    ("", None), ("No.", None), ("One court awarded five months under a ", None), ("x " * 400, None),
])
def test_corrected(fixed, result):
    text = "- **Notice:** your boss must always give two weeks of pay [e1]."
    assert corrected(text, units(text)[0], fixed, ["e1"]) == result


def test_a_sentence_keeps_the_citation_it_relied_on():
    text = "The best case is Graham [e1]. He quit a part-time job, as you did. He had not asked for leave.\nSee also this other case [e2]."
    first, *kept, other = units(text, 5)
    cited = {u: list(u.ids) for u in (first, *kept, other)}
    assert lost_citations(text, cited, {first: ""}) == {kept[-1]: "He had not asked for leave [e1]."}
    assert lost_citations(text, cited, {first: "Graham is one such case [e1]."}) == {}
    assert lost_citations(text, cited, {other: ""}) == {}


def test_repeated_sentences_are_changed_one_by_one():
    text = "You have two years to sue [e1]. You have two years to sue [e1]."
    second = units(text)[1]
    assert apply(text, {second: "You may have less time [e1]."}) == "You have two years to sue [e1]. You may have less time [e1]."
