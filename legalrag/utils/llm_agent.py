"""Structured-output LLM agents (pydantic-ai) shared by the explore app and ingestion.

``build_agent(output_type, system_prompt)`` returns an Agent that talks to the
OpenAI-compatible server in ``.env`` (``LLM_BASE_URL``; vLLM or Ollama) and
returns a validated ``output_type`` instance.  ``make_model()`` and
``structured()`` are its parts, for agents built elsewhere (the chat agent).  Behaviour comes from the ``llm:``
block of ``legalrag/prompts/explore_policy.yaml``: output mode (native JSON
schema by default), temperature, output-token cap, retries and timeouts.

``thinking_off`` turns ``LLM_THINKING_OFF`` (core/config.py) into the request-body
extras that switch "thinking" off: a name from ``THINKING_OFF``, or a JSON object for
models that need something else (``{"reasoning_effort": "minimal"}``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, NativeOutput, PromptedOutput, RunContext, ToolOutput
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from legalrag.core.config import settings
from legalrag.prompts.loader import load_prompt
from legalrag.utils.llm_client import get_async_client

OUTPUT_MODES = {"prompted": PromptedOutput, "native": NativeOutput, "tool": ToolOutput}

# LLM_THINKING_OFF (core/config.py): request body extras that switch Qwen3 thinking off
THINKING_OFF: dict[str, dict | None] = {
    "ollama": {"reasoning_effort": "none"},
    "vllm": {"chat_template_kwargs": {"enable_thinking": False}},
    "none": None,
}


def thinking_off(value: str) -> dict[str, Any] | None:
    """Request-body extras for an ``LLM_THINKING_OFF`` value; ``ValueError`` if it is neither."""
    if value in THINKING_OFF:
        return THINKING_OFF[value]
    try:
        extra = json.loads(value)
    except json.JSONDecodeError:
        extra = None
    if not isinstance(extra, dict):
        raise ValueError(f"LLM_THINKING_OFF must be one of {', '.join(THINKING_OFF)} or a JSON object, not {value!r}")
    return extra


def model_name(model: str | None = None) -> str:
    """The served model name: *model*, else ``EXPLORE_LLM_MODEL``, else ``LLM_MODEL``."""
    return model or settings.explore.llm_model or settings.llm.model


def make_model(
    *, model: str | None = None, timeout: float | None = None, max_tokens: int | None = None
) -> tuple[OpenAIChatModel, dict[str, Any]]:
    """The chat model and its settings from the ``llm:`` policy block.

    ``model`` overrides the served model name (default: ``EXPLORE_LLM_MODEL``,
    then ``LLM_MODEL``); ``timeout`` and ``max_tokens`` override ``llm.timeout``
    and ``llm.max_output_tokens``.
    """
    llm_cfg = load_prompt("explore_policy")["llm"]
    client = get_async_client().with_options(
        timeout=timeout or llm_cfg["timeout"], max_retries=llm_cfg["http_retries"]
    )
    chat_model = OpenAIChatModel(
        model_name(model),
        provider=OpenAIProvider(openai_client=client),
    )
    model_settings: dict[str, Any] = {
        "temperature": llm_cfg["temperature"],
        "max_tokens": max_tokens or llm_cfg["max_output_tokens"],
    }
    if extra := thinking_off(settings.llm.thinking_off):
        model_settings["extra_body"] = extra
    return chat_model, model_settings


def structured(output_type: type[BaseModel]) -> Any:
    """``output_type`` wrapped for the policy's output mode (``llm.output_mode``)."""
    return OUTPUT_MODES[load_prompt("explore_policy")["llm"]["output_mode"]](output_type)


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _texts(v)
    elif isinstance(value, list):
        for v in value:
            yield from _texts(v)


_CUT = re.compile(r"[^\s.!?:;)\]]\s+$|\s\($")


def is_cut(text: str) -> bool:
    """The text stops in the middle of a sentence."""
    return bool(_CUT.search(text))


def cut_text(output: BaseModel) -> str | None:
    """The first text of *output* that stops in the middle of a sentence, or None."""
    return next((t for t in _texts(output.model_dump()) if is_cut(t)), None)


def _whole_texts(ctx: RunContext, output: BaseModel) -> BaseModel:
    """Output validator: ask again when a text was cut; the last attempt is used as it is."""
    cut = cut_text(output)
    if cut and not ctx.last_attempt:
        raise ModelRetry(f"The text \"{cut[-60:]}\" stops in the middle, because a double quote ends a field. Write "
                         "the whole answer again, with 'single quotes' around quoted words.")
    return output


def build_agent(
    output_type: type[BaseModel],
    system_prompt: str,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
) -> Agent:
    """Agent returning ``output_type`` (``model`` and ``max_tokens`` as in ``make_model``)."""
    chat_model, model_settings = make_model(model=model, max_tokens=max_tokens)
    llm_cfg = load_prompt("explore_policy")["llm"]
    agent = Agent(
        chat_model,
        output_type=structured(output_type),
        system_prompt=system_prompt.rstrip() + "\n\n" + llm_cfg["quotes_rule"],
        model_settings=model_settings,
        output_retries=llm_cfg["retries"],
    )
    agent.output_validator(_whole_texts)
    return agent
