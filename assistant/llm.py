"""LLM factory: every model runs locally (Ollama or any OpenAI-compatible local server)."""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings, get_settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    s = settings or get_settings()
    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=s.llm_model, base_url=s.llm_base_url, temperature=s.llm_temperature)
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=s.llm_model, base_url=s.llm_base_url, api_key=s.llm_api_key,
            temperature=s.llm_temperature,
        )
    raise ValueError(f"Unknown llm_provider: {s.llm_provider!r}")
