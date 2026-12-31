"""Structured prompt routing using LangChain with deterministic heuristic fallback."""

from __future__ import annotations

import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.config import AppConfig
from src.llm import create_chat_model
from src.prompts import ROUTER_PROMPT

RouteMode = Literal["weather", "rag", "general"]

WEATHER_KEYWORDS = (
    "weather",
    "temperature",
    "temp",
    "forecast",
    "rain",
    "raining",
    "rainy",
    "humidity",
    "wind",
    "sunny",
    "cloudy",
    "storm",
    "thunderstorm",
    "climate",
    "umbrella",
    "hot outside",
    "cold outside",
)

RAG_KEYWORDS = (
    "document",
    "documents",
    "pdf",
    "handbook",
    "policy",
    "file",
    "uploaded",
    "notes",
    "contract",
    "leave",
    "reimbursement",
    "sla",
    "helpdesk",
    "working hours",
    "according to",
    "in the text",
    "in the doc",
)


class RouteDecision(BaseModel):
    """Structured routing output schema."""

    mode: RouteMode = Field(description="Selected workflow mode.")
    city: Optional[str] = Field(default=None, description="City for weather lookup.")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    reason: str = Field(default="Intent classified automatically.")
    used_fallback: bool = Field(default=False)


def _extract_json_object(text: str) -> Optional[dict]:
    """Robustly pull the first JSON object from an LLM reply."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def extract_city_heuristic(query: str) -> Optional[str]:
    """Extract a likely city name from common weather phrasing."""
    patterns = [
        r"(?:weather|temperature|temp|forecast|rain|humidity|wind)\s+(?:in|for|at|of)\s+([A-Za-z][A-Za-z\s,.-]{1,40})",
        r"(?:in|at|for)\s+([A-Za-z][A-Za-z\s,.-]{1,40})\s+(?:weather|temperature|today|tomorrow|right now|now)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" ?.!,")
            candidate = re.sub(
                r"\b(today|tomorrow|now|right now|please|tonight|this week)\b",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip(" ,.-")
            if candidate:
                return candidate
    return None


def heuristic_route(query: str, has_documents: bool) -> RouteDecision:
    """Deterministic fallback router when LLM routing is unavailable or malformed."""
    q_lower = query.lower()

    if any(kw in q_lower for kw in WEATHER_KEYWORDS):
        city = extract_city_heuristic(query)
        return RouteDecision(
            mode="weather",
            city=city,
            confidence=0.78,
            reason="Detected weather-related keywords (heuristic router).",
            used_fallback=True,
        )

    if has_documents and any(kw in q_lower for kw in RAG_KEYWORDS):
        return RouteDecision(
            mode="rag",
            city=None,
            confidence=0.75,
            reason="Detected document/policy keywords with knowledge base loaded.",
            used_fallback=True,
        )

    return RouteDecision(
        mode="general",
        city=None,
        confidence=0.6,
        reason="No specific weather or document signal detected (heuristic router).",
        used_fallback=True,
    )


def route_query(
    query: str,
    chat_history: str,
    has_documents: bool,
    config: AppConfig,
) -> RouteDecision:
    """Route the user query using LangChain structured prompt routing with safe fallback."""
    try:
        llm = create_chat_model(config, temperature=0.0)
        chain = ROUTER_PROMPT | llm
        reply = chain.invoke(
            {
                "query": query,
                "chat_history": chat_history or "None",
                "has_documents": "Yes" if has_documents else "No",
            }
        )
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        payload = _extract_json_object(content)
        if not payload:
            return heuristic_route(query, has_documents)

        raw_mode = str(payload.get("mode", "general")).lower().strip()
        if raw_mode not in {"weather", "rag", "general"}:
            return heuristic_route(query, has_documents)

        if raw_mode == "rag" and not has_documents:
            return RouteDecision(
                mode="general",
                city=None,
                confidence=0.7,
                reason="Document Q&A requested, but no documents are loaded yet.",
            )

        city = payload.get("city")
        if isinstance(city, str):
            city = city.strip() or None
            if city and city.lower() in {"null", "none", "n/a"}:
                city = None
        else:
            city = None

        if raw_mode == "weather" and not city:
            city = extract_city_heuristic(query)

        confidence_raw = payload.get("confidence", 0.8)
        try:
            confidence = max(0.0, min(1.0, float(confidence_raw)))
        except (TypeError, ValueError):
            confidence = 0.8

        return RouteDecision(
            mode=raw_mode,  # type: ignore[arg-type]
            city=city,
            confidence=confidence,
            reason=str(payload.get("reason", "Classified by LangChain prompt router.")),
            used_fallback=False,
        )
    except Exception:
        return heuristic_route(query, has_documents)
