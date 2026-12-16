"""Chat model construction shared by the agent and the extraction pipeline."""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

# Runs locally through Ollama - free, no API key. Override with PRISM_MODEL / --model.
# Needs a model with tool-calling support: qwen3 (8b/14b/32b), llama3.1, mistral-nemo, ...
DEFAULT_MODEL = os.getenv("PRISM_MODEL", "qwen3:14b")


def thinking_enabled() -> bool:
    """Thinking mode is off by default: it's slower and didn't help these simple steps."""
    return os.getenv("PRISM_THINKING", "0").lower() in ("1", "true", "yes")


def make_llm(model: str = DEFAULT_MODEL, thinking: bool | None = None, **model_kwargs) -> BaseChatModel:
    """Create the chat model.

    Plain names (e.g. "qwen3:14b") run on a local Ollama server. "claude-*" names use the
    paid Anthropic API instead (needs ANTHROPIC_API_KEY and `pip install langchain-anthropic`).
    """
    if model.startswith("claude-"):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, max_tokens=16000, **model_kwargs)

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model,
        base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        num_ctx=16384,  # Ollama's default window is too small for several search results
        temperature=0.2,
        reasoning=thinking_enabled() if thinking is None else thinking,
        **model_kwargs,
    )
