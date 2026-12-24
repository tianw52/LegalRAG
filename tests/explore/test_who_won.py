"""Party names the data does not give are cut from "who won" answers; everything else stays."""

import pytest

from legalrag.explore import who_won

SIDES = {"Side that brought the case": 6, "Side that answered it": 10, "Unknown": 1}


@pytest.mark.parametrize("text, expected", [
    ("The side that answered the case (often the employer or government) won in 10 of 17 cases.",
     "The side that answered the case won in 10 of 17 cases."),
    ("6 went in favour of the employee (the side that brought the case).",
     "6 went in favour of the side that brought the case."),
    ("The \"side that answered\" (typically the government) won more often.", "The \"side that answered\" won more often."),
    ("The side that answered it, typically the employer, won 10.", "The side that answered it won 10."),
])
def test_guess_beside_the_side_is_cut(text, expected):
    assert who_won.drop_guesses(text) == expected


@pytest.mark.parametrize("text", [
    "The side that brought the case (the claimant or appellant) won in 10 cases.",
    "\"Side that brought the case\" is whoever started it, which could be either the employee or the employer.",
    "In [e3], the employee won because notice was missing.",
    "1.  **Notice**: the tenant must get notice in writing [e2].",
    "The employer must give two weeks of notice.",
])
def test_other_sentences_stay_as_written(text):
    assert who_won.drop_guesses(text, SIDES) == text


def test_wins_counted_by_party_are_replaced_by_the_counts():
    out = who_won.drop_guesses("Employees won 6 of the 17 cases. The employer won 10. Click a bar to see them.", SIDES)
    assert out == ("Of the 17 cases, in 6 the result favoured the side that brought the case, in 10 it favoured the "
                   "side that answered it and in 1 the result is not known. Click a bar to see them.")


def test_counts_from_a_single_and_a_split_chart():
    one = {"field": "succeeded", "bars": [{"label": "Side that answered it", "count": 4}]}
    split = {"field": "court_level", "by": "succeeded", "bars": [
        {"label": "Tribunals", "count": 3, "segments": [{"label": "Side that answered it", "count": 2},
                                                        {"label": "Side that brought the case", "count": 1}]},
        {"label": "Appeal courts", "count": 2, "segments": [{"label": "Side that answered it", "count": 2}]}]}
    assert who_won.counts(one) == {"Side that answered it": 4}
    assert who_won.counts(split) == {"Side that answered it": 4, "Side that brought the case": 1}
    assert who_won.counts({"field": "court_level", "bars": []}) == {}
