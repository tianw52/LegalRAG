"""Structured-output LLM agents (pydantic-ai) shared by the explore app and ingestion.

``build_agent(output_type, system_prompt)`` returns an Agent that talks to the
OpenAI-compatible server in ``.env`` (``LLM_BASE_URL``; vLLM or Ollama) and
returns a validated ``output_type`` instance.  ``make_model()`` and
``structured()`` are its parts, for agents built elsewhere (the chat agent).  Behaviour comes from the ``llm:``
block of ``legalrag/prompts/explore_policy.yaml``: output mode (native JSON
schema by default), temperature, output-token cap, retries and timeouts.

``THINKING_OFF`` maps ``LLM_THINKING_OFF`` (core/config.py) to the request-body
extras that switch Qwen3 "thinking" off on each server type.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput, PromptedOutput, ToolOutput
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
        model or settings.explore.llm_model or settings.llm.model,
        provider=OpenAIProvider(openai_client=client),
    )
    model_settings: dict[str, Any] = {
        "temperature": llm_cfg["temperature"],
        "max_tokens": max_tokens or llm_cfg["max_output_tokens"],
    }
    thinking_off = THINKING_OFF[settings.llm.thinking_off]
    if thinking_off:
        model_settings["extra_body"] = thinking_off
    return chat_model, model_settings


def structured(output_type: type[BaseModel]) -> Any:
    """``output_type`` wrapped for the policy's output mode (``llm.output_mode``)."""
    return OUTPUT_MODES[load_prompt("explore_policy")["llm"]["output_mode"]](output_type)


def build_agent(
    output_type: type[BaseModel],
    system_prompt: str,
    *,
    model: str | None = None,
    max_tokens: int | None = None,
) -> Agent:
    """Agent returning ``output_type`` (``model`` and ``max_tokens`` as in ``make_model``)."""
    chat_model, model_settings = make_model(model=model, max_tokens=max_tokens)
    return Agent(
        chat_model,
        output_type=structured(output_type),
        system_prompt=system_prompt,
        model_settings=model_settings,
        output_retries=load_prompt("explore_policy")["llm"]["retries"],
    )
