"""Chat charts (legalrag/explore/charts.py): code supplies the data and picks a form the counts can carry."""

import pytest

from legalrag.explore import charts, stats
from legalrag.explore.schemas import Evidence


def ev(i, doc, juris="ON", year=2020):
    return Evidence(evidence_id=f"e{i}", kind="passage", doc_id=doc, rank=i, court="Court", jurisdiction=juris,
                    year=str(year), citation=f"{year} X {i}", text="t")


EVIDENCE = [ev(1, "A"), ev(2, "A"), ev(3, "B", "federal", 2018), ev(4, "C", "ON", 2021), ev(5, "D", "BC", 2018)]
CARDS = {"A": {"court_level": "superior", "outcome": {"group": "sent_back", "succeeded": "brought"}},
         "B": {"court_level": "appeal", "outcome": {"group": "sent_back", "succeeded": "answered"}},
         "C": {"court_level": "superior", "outcome": {"group": "procedural_ruling", "succeeded": "brought"}},
         "D": {"court_level": "tribunal", "outcome": {"group": "procedural_ruling", "succeeded": "brought"}}}


def many(n_per_year, years=(2018, 2019, 2020)):
    """n_per_year cases in each year (enough for columns), alternating ON / federal."""
    out, i = [], 0
    for y in years:
        for _ in range(n_per_year):
            i += 1
            out.append(ev(i, f"D{i}", "ON" if i % 2 else "federal", y))
    return out


def test_default_type_follows_the_fields():
    assert charts.choose_type(None, "court", None) == "bar"
    assert charts.choose_type("auto", "year", None) == "bar"
    assert charts.choose_type(None, "succeeded", None) == "share"
    assert charts.choose_type("donut", "outcome", None) == "share"
    assert charts.choose_type("line", "year", "court_level") == "stacked_bar"
    assert charts.choose_type(None, "outcome", "court_level") == "stacked_bar"


@pytest.mark.parametrize("chart,split", [("stacked_bar", None), ("heatmap", None), ("share", "year"),
                                         ("pie3d", None), ("timeline", None)])
def test_impossible_type_is_refused_with_a_reason(chart, split):
    with pytest.raises(charts.ChartError):
        charts.choose_type(chart, "court", split)


@pytest.mark.parametrize("chart", charts.CHART_TYPES)
def test_every_type_gets_the_counted_rows(chart):
    split = "court_level" if chart in charts.SPLIT_CHARTS else None
    field = "year" if chart in ("line", "timeline") else "jurisdiction"
    result = stats.cross_counts(EVIDENCE, field, split, CARDS) if split else stats.case_counts(EVIDENCE, field, CARDS)
    spec = charts.build(result, chart)
    values = spec["data"]["values"]
    assert sum(r["count"] for r in values) == result["total_cases"] == 4
    assert all(set(r) >= {"category", "count", "evidence_ids"} for r in values)
    assert spec["config"]["font"].startswith("Archivo")


def test_title_is_built_from_the_fields_and_never_names_a_party():
    assert charts.title_for(stats.case_counts(EVIDENCE, "succeeded", CARDS)) == "Cases by who the result favours"
    split = stats.cross_counts(EVIDENCE, "outcome", "court_level", CARDS)
    assert charts.title_for(split) == "Cases by outcome, split by court level"


def test_colours_follow_the_value_not_its_rank():
    assert charts.colors_for(["Appeal courts", "Superior courts"]) == charts.colors_for(
        ["Superior courts", "Appeal courts"])[::-1]
    assert charts.colors_for(["Side that brought the case"]) == ["#008C84"]
    assert charts.colors_for([stats.UNKNOWN, "Federal"]) == [charts.UNKNOWN_GREY, "#2F4FD8"]
    assert len(set(charts.colors_for(["Ontario", "Saskatchewan", "Yukon", "Federal"]))) == 4


def test_counts_are_printed_so_bars_need_no_count_axis():
    spec = charts.build(stats.case_counts(EVIDENCE, "jurisdiction", CARDS), "bar")
    assert spec["encoding"]["x"]["axis"] is None
    assert any(layer["mark"]["type"] == "text" for layer in spec["layer"])


def test_too_few_cases_are_said_in_words():
    assert charts.too_few(stats.case_counts(EVIDENCE[:3], "court", CARDS)) == "only 2 cases"
    assert "same court" in charts.too_few(stats.case_counts(EVIDENCE, "court", CARDS))
    assert charts.too_few(stats.case_counts(EVIDENCE, "jurisdiction", CARDS)) is None


def test_few_cases_a_year_become_a_timeline_with_one_dot_per_case():
    result = stats.case_counts(EVIDENCE, "year", CARDS)
    assert charts.fit_type("bar", result) == "timeline" and charts.fit_type("line", result) == "timeline"
    spec = charts.build(result, "timeline")
    assert sorted((r["year"], r["citation"]) for r in spec["data"]["values"]) == [
        (2018, "2018 X 3"), (2018, "2018 X 5"), (2020, "2020 X 1"), (2021, "2021 X 4")]
    assert {r["pos"] for r in spec["data"]["values"] if r["year"] == 2018} == {0, 1}


def test_split_timeline_has_a_row_per_group():
    result = stats.cross_counts(EVIDENCE, "year", "court_level", CARDS)
    assert charts.fit_type("stacked_bar", result) == "timeline"
    spec = charts.build(result, "timeline")
    assert spec["encoding"]["y"]["field"] == "group"
    assert {r["group"] for r in spec["data"]["values"]} == {"Superior courts", "Appeal courts", "Tribunals"}


def test_enough_cases_a_year_stay_columns_with_empty_years_filled():
    result = stats.case_counts(many(4, years=(2018, 2020)), "year")
    assert charts.fit_type("bar", result) == "bar"
    spec = charts.build(result, "bar")
    assert {r["category"]: r["count"] for r in spec["data"]["values"]} == {"2018": 4, "2019": 0, "2020": 4}
    assert spec["encoding"]["x"]["sort"] == "ascending"


def test_a_line_needs_a_year_with_enough_cases():
    assert charts.fit_type("line", stats.case_counts(many(4), "year")) == "bar"
    assert charts.fit_type("line", stats.case_counts(many(5), "year")) == "line"


def test_few_cases_split_by_a_second_field_become_a_heatmap():
    result = stats.cross_counts(EVIDENCE, "jurisdiction", "court_level", CARDS)
    assert charts.fit_type("stacked_bar", result) == "heatmap"
    assert charts.fit_type("grouped_bar", result) == "heatmap"
    big = stats.cross_counts(many(8), "jurisdiction", "year")
    assert charts.fit_type("stacked_bar", big) == "stacked_bar"


def test_share_bar_keeps_the_who_won_colours_and_order():
    spec = charts.build(stats.case_counts(EVIDENCE, "succeeded", CARDS), "share")
    scale = spec["layer"][0]["encoding"]["color"]["scale"]
    assert scale["domain"] == ["Side that brought the case", "Side that answered it"]
    assert scale["range"] == ["#008C84", "#C27A1A"]


def test_who_won_counts_warn_against_guessing_the_party():
    text = stats.counts_text(stats.case_counts(EVIDENCE, "succeeded", CARDS))
    assert "appellant" in text and "unless a cited passage says so" in text
    assert "appellant" not in stats.counts_text(stats.case_counts(EVIDENCE, "court", CARDS))
