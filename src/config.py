"""Configuration management supporting local .env and Streamlit secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOC_PATH = PROJECT_ROOT / "data" / "sample_handbook.txt"

load_dotenv(PROJECT_ROOT / ".env")


def _get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to Streamlit secrets."""
    value = os.getenv(key)
    if value is not None and value.strip() != "":
        return value.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass

    return default


def _get_int(key: str, default: int) -> int:
    raw = _get_setting(key, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration."""

    llm_provider: str
    ollama_base_url: str
    ollama_chat_model: str
    ollama_embed_model: str
    openai_base_url: str
    openai_api_key: str
    openai_model: str
    rag_chunk_size: int
    rag_chunk_overlap: int
    rag_top_k: int
    max_history_turns: int
    request_timeout: int

    @classmethod
    def from_env(
        cls,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None,
        base_url_override: Optional[str] = None,
        api_key_override: Optional[str] = None,
    ) -> "AppConfig":
        provider = (
            provider_override or _get_setting("LLM_PROVIDER", "ollama")
        ).lower()
        if provider not in {"ollama", "openai_compatible"}:
            provider = "ollama"

        ollama_url = (
            base_url_override
            if (provider == "ollama" and base_url_override)
            else _get_setting("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")

        openai_url = (
            base_url_override
            if (provider == "openai_compatible" and base_url_override)
            else _get_setting("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
        ).rstrip("/")

        chat_model = (
            model_override
            if (provider == "ollama" and model_override)
            else _get_setting("OLLAMA_CHAT_MODEL", "llama3.2")
        )

        cloud_model = (
            model_override
            if (provider == "openai_compatible" and model_override)
            else _get_setting("OPENAI_MODEL", "llama-3.1-8b-instant")
        )

        api_key = (
            api_key_override
            if api_key_override is not None and api_key_override.strip() != ""
            else _get_setting("OPENAI_API_KEY", "")
        )

        return cls(
            llm_provider=provider,
            ollama_base_url=ollama_url,
            ollama_chat_model=chat_model,
            ollama_embed_model=_get_setting("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            openai_base_url=openai_url,
            openai_api_key=api_key,
            openai_model=cloud_model,
            rag_chunk_size=_get_int("RAG_CHUNK_SIZE", 800),
            rag_chunk_overlap=_get_int("RAG_CHUNK_OVERLAP", 120),
            rag_top_k=_get_int("RAG_TOP_K", 4),
            max_history_turns=_get_int("MAX_HISTORY_TURNS", 6),
            request_timeout=_get_int("REQUEST_TIMEOUT", 30),
        )

    @property
    def active_model(self) -> str:
        return (
            self.ollama_chat_model
            if self.llm_provider == "ollama"
            else self.openai_model
        )
