"""LLM provider factory. The provider is selected with ``LLM_PROVIDER`` in ``.env``."""

from __future__ import annotations

import logging
import os

from langchain_core.language_models import BaseChatModel

from .config import SUPPORTED_PROVIDERS, Settings

logger = logging.getLogger("it_support_agent.llm")


class LLMConfigurationError(RuntimeError):
    """Raised when the selected provider is unknown or its credentials are missing."""


def get_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider
    if provider not in SUPPORTED_PROVIDERS:
        raise LLMConfigurationError(
            f"Unknown LLM_PROVIDER '{provider}'. Use one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise LLMConfigurationError("OPENAI_API_KEY is not set. Add it to your .env file.")
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model=settings.openai_model, temperature=settings.temperature,
                           timeout=settings.request_timeout, max_retries=2)
    elif provider == "gemini":
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise LLMConfigurationError("GOOGLE_API_KEY is not set. Add it to your .env file.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=settings.gemini_model, temperature=settings.temperature,
            google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"), max_retries=2,
        )
    else:  # ollama - fully local, no API key
        from langchain_ollama import ChatOllama

        model = ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url,
                           temperature=settings.temperature)

    logger.info("Using LLM provider=%s model=%s", provider, settings.active_model)
    return model
