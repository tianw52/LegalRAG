"""Clean-up the output schemas do on what the model wrote."""

from legalrag.explore.schemas import ExplorationPlan


def test_questions_with_a_blank_are_left_out():
    plan = ExplorationPlan(topic="t", orientation="o", extra_views_reason="r", views=[], follow_up_questions=["What is delay?"],
                           lawyer_questions=["Will my reason, such as [insert reason], count?", "Is there a deadline?"])
    assert plan.lawyer_questions == ["Is there a deadline?"]
    assert plan.follow_up_questions == ["What is delay?"]

