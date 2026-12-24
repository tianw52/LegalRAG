"""Charts the chat model designs: every value must come from the sources and the case cards."""

import pytest

from legalrag.explore import chart_design as cd
from legalrag.explore.schemas import Evidence

COURTS = [("superior", "BC", 2004, 5000), ("superior", "BC", 2010, 7000), ("appeal", "BC", 2012, 12000),
          ("appeal", "federal", 2015, 14000), ("tribunal", "federal", 2020, 3000), ("superior", "ON", 2021, None)]


def passage(i, doc, juris, year, doc_type="case", score=0.5):
    return Evidence(evidence_id=f"e{i}", text="t", rank=i, chunk_id=f"c{i}", doc_id=doc, citation=f"{year} {doc}",
                    case_name=f"Case {doc}", court="Court", jurisdiction=juris, year=year, doc_type=doc_type,
                    rerank_score=score)


@pytest.fixture
def table():
    passages = [passage(i, f"D{i}", j, y) for i, (_, j, y, _) in enumerate(COURTS)]
    passages.append(passage(90, "D0", "BC", 2004, score=0.9))
    passages.append(passage(91, "S1", "federal", 1985, doc_type="statute"))
    cards = {f"D{i}": {"court_level": lvl, "word_count": n, "cited_count": i,
                       "statutes": ["Divorce Act"] if i < 3 else []} for i, (lvl, _, _, n) in enumerate(COURTS)}
    return cd.case_table(passages, cards)


def values(chart):
    vega = chart["vega_lite"]
    return vega.get("data", {}).get("values") or next(l["data"]["values"] for l in vega["layer"] if "data" in l)


def test_one_row_per_case_and_no_statutes(table):
    assert len(table) == 6
    assert table[0]["relevance"] == 0.9 and table[0]["evidence_ids"] == ["e0", "e90"]
    assert table[5]["word_count"] is None


def test_two_numbers_make_a_scatter_and_missing_values_are_reported(table):
    chart = cd.design(table, cd.Design(x="year", y="word_count", color="court_level"))
    assert chart["mark"] == "point" and chart["total_cases"] == 5
    assert "1 of 6 cases left out" in chart["note"]
    assert sorted(v["y"] for v in values(chart)) == [3000, 5000, 7000, 12000, 14000]


def test_a_statistic_is_computed_by_code(table):
    chart = cd.design(table, cd.Design(x="court_level", y="word_count", stat="median"))
    assert "6,000" in chart["text"] and "13,000" in chart["text"]


def test_names_and_a_number_work_in_either_order(table):
    a = cd.design(table, cd.Design(x="court_level", y="word_count", stat="max"))
    b = cd.design(table, cd.Design(x="word_count", y="court_level", stat="max"))
    assert a["text"] == b["text"]


def test_two_names_count_cases_in_a_heatmap(table):
    chart = cd.design(table, cd.Design(x="jurisdiction", y="court_level"))
    assert chart["mark"] == "heatmap" and sum(v["count"] for v in values(chart)) == 6


def test_many_values_leave_the_rare_ones_out():
    passages = [passage(i, f"D{i}", "BC", 1980 + i) for i in range(20)]
    acts = [f"Act {i % 14}" for i in range(20)]
    cards = {f"D{i}": {"court_level": "appeal", "word_count": 1000 + i, "statutes": [act]} for i, act in enumerate(acts)}
    rows = cd.case_table(passages, cards)
    per_case = cd.design(rows, cd.Design(x="case", y="word_count", stat="median"))
    assert per_case["title"] == "Decision length (words) of each case" and len(values(per_case)) == 20
    per_act = cd.design(rows, cd.Design(x="statute", y="word_count", color="court", stat="median"))
    assert {v["category"] for v in values(per_act)} == {f"Act {i}" for i in range(6)}


@pytest.mark.parametrize("design, reason", [
    (cd.Design(x="case"), "counts once"),
    (cd.Design(x="judge"), "unknown field"),
    (cd.Design(x="outcome"), "no value of outcome"),
    (cd.Design(x="year", y="year"), "different fields"),
    (cd.Design(x="year", y="word_count", mark="pie"), "unknown mark"),
    (cd.Design(x="year", y="word_count", color="cited_count"), "must be a category"),
    (cd.Design(x="year", y="word_count", size="court_level"), "must be a number"),
    (cd.Design(x="jurisdiction", y="court_level", color="decade"), "drop color and size"),
])
def test_designs_that_cannot_be_drawn_say_what_to_change(table, design, reason):
    with pytest.raises(cd.DesignError, match=reason):
        cd.design(table, design)


def test_too_few_cases_is_refused(table):
    with pytest.raises(cd.DesignError):
        cd.design(table[:1], cd.Design(x="year", y="word_count"))


def test_two_decisions_with_one_name_are_two_rows(table):
    table[0]["case"] = table[1]["case"] = "Smith v Jones"
    chart = cd.design(table, cd.Design(x="case", y="word_count"))
    names = [v["category"] for v in values(chart)]
    assert len(set(names)) == len(names) == 5 and "Smith v Jones (2004 D0)" in names


def test_a_long_list_of_cases_says_that_it_is_cut(table):
    many = [{**table[0], "case": f"Case {i}", "citation": f"2004 X{i}", "word_count": i} for i in range(25)]
    chart = cd.design(many, cd.Design(x="case", y="word_count"))
    assert len(values(chart)) == 20 and "the 20 highest of 25 cases" in chart["note"]


def test_a_colour_that_repeats_a_case_is_refused(table):
    with pytest.raises(cd.DesignError, match="several statutes"):
        cd.design(table, cd.Design(x="case", y="word_count", color="statute"))


def test_a_statistic_that_is_not_drawn_is_named(table):
    assert "no median" in cd.design(table, cd.Design(x="year", y="word_count", stat="median"))["note"]
