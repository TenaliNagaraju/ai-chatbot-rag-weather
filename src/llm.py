"""LLM factory supporting local Ollama (default) and OpenAI-compatible cloud APIs."""

from __future__ import annotations

from typing import List, Tuple

import requests
from langchain_core.language_models.chat_models import BaseChatModel

from src.config import AppConfig


def create_chat_model(config: AppConfig, temperature: float = 0.2) -> BaseChatModel:
    """Create a LangChain chat model for the configured provider."""
    if config.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=config.ollama_chat_model,
            base_url=config.ollama_base_url,
            temperature=temperature,
            timeout=config.request_timeout,
        )

    if not config.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it in your .env file, Streamlit Secrets, "
            "or the sidebar Settings panel when using an OpenAI-compatible cloud provider."
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=config.openai_model,
        base_url=config.openai_base_url,
        api_key=config.openai_api_key,
        temperature=temperature,
        timeout=config.request_timeout,
    )


def check_ollama_status(base_url: str, timeout: int = 3) -> Tuple[bool, List[str], str]:
    """Check whether local Ollama is reachable and return installed model names."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models, "Connected"
    except requests.RequestException as exc:
        return False, [], str(exc)
