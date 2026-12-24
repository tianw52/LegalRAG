"""LLM_THINKING_OFF (a server name or a JSON object), and texts cut by a double quote."""

import json

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from legalrag.utils.llm_agent import build_agent, cut_text, thinking_off


def test_server_names_and_json():
    assert thinking_off("vllm") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert thinking_off("none") is None
    assert thinking_off('{"reasoning_effort": "minimal"}') == {"reasoning_effort": "minimal"}


@pytest.mark.parametrize("bad", ["vlm", "[1]", ""])
def test_anything_else_is_an_error(bad):
    with pytest.raises(ValueError, match="LLM_THINKING_OFF"):
        thinking_off(bad)


class Answer(BaseModel):
    facts: list[dict[str, str]]


def answer(text):
    return Answer(facts=[{"why": text}])


@pytest.mark.parametrize("text", ["It is postponed only if you were under a ", "The claim ("])
def test_a_cut_text_is_found(text):
    assert cut_text(answer(text)) == text


@pytest.mark.parametrize("text", ["It is postponed.", "It is postponed. ", "under a 'disability'", "A fee (tax) ", ""])
def test_a_whole_text_is_not(text):
    assert cut_text(answer(text)) is None


def run_with(replies):
    seen = []

    def reply(messages, info):
        seen.append(messages)
        return ModelResponse(parts=[TextPart(json.dumps({"facts": [{"why": replies[len(seen) - 1]}]}))])

    out = build_agent(Answer, "Be brief.").run_sync("Why?", model=FunctionModel(reply)).output
    return out.facts[0]["why"], seen


def test_a_cut_text_is_asked_for_again():
    text, seen = run_with(["only if under a ", "only if under a 'disability'."])
    assert text == "only if under a 'disability'."
    assert "single quotes" in seen[0][0].parts[0].content
    assert "stops in the middle" in seen[1][-1].parts[0].content


def test_the_last_attempt_is_used_as_it_is():
    text, seen = run_with(["only if under a "] * 3)
    assert (text, len(seen)) == ("only if under a ", 3)
