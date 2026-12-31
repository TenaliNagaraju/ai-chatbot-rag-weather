"""Main chatbot orchestrator unifying routing, RAG Q&A, live weather, and fallbacks."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.config import AppConfig
from src.llm import create_chat_model
from src.prompts import GENERAL_PROMPT, RAG_PROMPT, WEATHER_FORMAT_PROMPT
from src.rag import RAGKnowledgeBase
from src.router import RouteDecision, extract_city_heuristic, route_query
from src.weather import WeatherLookupError, fetch_weather


@dataclass
class ChatResponse:
    """Standardized response envelope for every conversation turn."""

    answer: str
    mode: str  # "rag" | "weather" | "general" | "fallback"
    routing_reason: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    weather_data: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def format_history(messages: List[Dict[str, Any]], max_turns: int = 6) -> str:
    """Format the most recent conversation turns cleanly for prompts."""
    if not messages:
        return "None"

    recent = messages[-(max_turns * 2) :]
    lines: List[str] = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if len(content) > 500:
            content = content[:500] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "None"


def _invoke_text_chain(prompt, variables: dict, config: AppConfig, temperature: float = 0.2) -> str:
    llm = create_chat_model(config, temperature=temperature)
    chain = prompt | llm
    reply = chain.invoke(variables)
    return reply.content.strip() if isinstance(reply.content, str) else str(reply.content).strip()


def _llm_unavailable_message(config: AppConfig, error: Exception) -> str:
    if config.llm_provider == "ollama":
        return (
            "⚠️ **Could not connect to your local Ollama server.**\n\n"
            f"- **Endpoint:** `{config.ollama_base_url}`\n"
            f"- **Model:** `{config.ollama_chat_model}`\n"
            f"- **Details:** `{error}`\n\n"
            "**Quick fix:**\n"
            "1. Start Ollama (`ollama serve` or open the Ollama Desktop app).\n"
            f"2. Ensure the model is pulled: `ollama pull {config.ollama_chat_model}`\n"
            "3. Retry your question. *(Live Weather lookups still work via fallback!)*"
        )
    return (
        "⚠️ **Could not connect to the configured cloud LLM endpoint.**\n\n"
        f"- **Base URL:** `{config.openai_base_url}`\n"
        f"- **Model:** `{config.openai_model}`\n"
        f"- **Details:** `{error}`\n\n"
        "Check your `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and model name in the sidebar or Streamlit Secrets."
    )


def handle_chat_turn(
    query: str,
    history: List[Dict[str, Any]],
    kb: RAGKnowledgeBase,
    config: AppConfig,
    forced_mode: str = "auto",
) -> ChatResponse:
    """Process one user turn with structured routing, tool execution, and fallbacks."""
    start = time.perf_counter()
    chat_history = format_history(history, max_turns=config.max_history_turns)
    used_fallback = False

    if forced_mode in {"rag", "weather", "general"}:
        decision = RouteDecision(
            mode=forced_mode,  # type: ignore[arg-type]
            city=extract_city_heuristic(query) if forced_mode == "weather" else None,
            confidence=1.0,
            reason=f"Manually locked to {forced_mode.upper()} mode by user.",
            used_fallback=False,
        )
    else:
        decision = route_query(
            query=query,
            chat_history=chat_history,
            has_documents=kb.is_ready,
            config=config,
        )
        used_fallback = decision.used_fallback

    def _meta(extra: Optional[dict] = None) -> Dict[str, Any]:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        base = {
            "provider": config.llm_provider,
            "model": config.active_model,
            "latency_ms": elapsed_ms,
            "used_fallback": used_fallback,
            "confidence": round(decision.confidence, 2),
        }
        if extra:
            base.update(extra)
        return base

    # ---------------- WEATHER WORKFLOW ----------------
    if decision.mode == "weather":
        city = decision.city or extract_city_heuristic(query)
        if not city:
            return ChatResponse(
                answer=(
                    "🌤️ I detected a weather question, but I didn't catch the **city name**.\n\n"
                    "Try asking: *\"What's the weather in Bengaluru?\"* or *\"Forecast for London\"*."
                ),
                mode="weather",
                routing_reason=decision.reason,
                metadata=_meta({"tool": "open-meteo"}),
            )

        try:
            report = fetch_weather(city, timeout=min(config.request_timeout, 15))
        except WeatherLookupError as exc:
            used_fallback = True
            return ChatResponse(
                answer=f"⚠️ {exc}",
                mode="fallback",
                routing_reason=decision.reason,
                metadata=_meta({"tool": "open-meteo", "error": "weather_lookup_failed"}),
            )

        weather_dict = report.to_dict()
        source_entry = [
            {
                "tag": "Live API",
                "source": "Open-Meteo Weather API",
                "page": report.display_location,
                "score": 1.0,
                "excerpt": (
                    f"{report.emoji} {report.condition}, {report.temperature_c:.1f}°C, "
                    f"Humidity {report.humidity_pct}%, Wind {report.wind_speed_kmh:.1f} km/h "
                    f"(Observed {report.observation_time})"
                ),
            }
        ]

        try:
            answer = _invoke_text_chain(
                WEATHER_FORMAT_PROMPT,
                {
                    "query": query,
                    "weather_data": json.dumps(weather_dict, indent=2),
                },
                config,
                temperature=0.2,
            )
        except Exception:
            # Standardized deterministic formatting if the LLM is offline!
            used_fallback = True
            answer = report.to_markdown()

        return ChatResponse(
            answer=answer,
            mode="weather",
            routing_reason=decision.reason,
            sources=source_entry,
            weather_data=weather_dict,
            metadata=_meta({"tool": "open-meteo"}),
        )

    # ---------------- RAG DOCUMENT Q&A WORKFLOW ----------------
    if decision.mode == "rag":
        if not kb.is_ready:
            return ChatResponse(
                answer=(
                    "📄 No documents are loaded yet for **RAG Document Q&A**.\n\n"
                    "Upload a **PDF, TXT, or MD** file in the left sidebar — or click "
                    "**Load Sample Handbook** to test RAG immediately!"
                ),
                mode="rag",
                routing_reason="RAG requested with empty knowledge base.",
                metadata=_meta({"rag_backend": "none"}),
            )

        results = kb.retrieve(query, top_k=config.rag_top_k)
        if not results:
            used_fallback = True
            return ChatResponse(
                answer="I could not find relevant passages in the uploaded documents for that question.",
                mode="fallback",
                routing_reason=decision.reason,
                metadata=_meta({"rag_backend": kb.backend}),
            )

        context_text, sources = kb.format_context(results)
        try:
            answer = _invoke_text_chain(
                RAG_PROMPT,
                {
                    "context": context_text,
                    "chat_history": chat_history,
                    "query": query,
                },
                config,
                temperature=0.1,
            )
        except Exception as exc:
            used_fallback = True
            return ChatResponse(
                answer=_llm_unavailable_message(config, exc),
                mode="fallback",
                routing_reason=decision.reason,
                sources=sources,
                metadata=_meta({"rag_backend": kb.backend, "error": "llm_unavailable"}),
            )

        return ChatResponse(
            answer=answer,
            mode="rag",
            routing_reason=decision.reason,
            sources=sources,
            metadata=_meta({"rag_backend": kb.backend}),
        )

    # ---------------- GENERAL CHAT WORKFLOW ----------------
    try:
        answer = _invoke_text_chain(
            GENERAL_PROMPT,
            {
                "chat_history": chat_history,
                "query": query,
            },
            config,
            temperature=0.3,
        )
        return ChatResponse(
            answer=answer,
            mode="general",
            routing_reason=decision.reason,
            metadata=_meta(),
        )
    except Exception as exc:
        used_fallback = True
        return ChatResponse(
            answer=_llm_unavailable_message(config, exc),
            mode="fallback",
            routing_reason=decision.reason,
            metadata=_meta({"error": "llm_unavailable"}),
        )
