"""Unit tests for routing fallback, RAG chunking/retrieval, and weather formatting."""

from src.config import AppConfig
from src.rag import RAGKnowledgeBase, extract_documents_from_bytes
from src.router import extract_city_heuristic, heuristic_route
from src.weather import WeatherReport


def test_extract_city_heuristic():
    assert extract_city_heuristic("What's the weather in Bengaluru?") == "Bengaluru"
    assert extract_city_heuristic("Forecast for New York tomorrow") == "New York"
    assert extract_city_heuristic("hello there") is None


def test_heuristic_route_weather_rag_general():
    w = heuristic_route("Will it rain in Mumbai today?", has_documents=True)
    assert w.mode == "weather"
    assert w.city == "Mumbai"
    assert w.used_fallback is True

    r = heuristic_route("According to the handbook, what is the leave policy?", has_documents=True)
    assert r.mode == "rag"

    g = heuristic_route("Explain what a Python decorator is.", has_documents=True)
    assert g.mode == "general"


def test_rag_tfidf_fallback_retrieval():
    sample_text = (
        "Full-time employees receive 24 paid annual leave days per calendar year.\n\n"
        "IT Helpdesk SLA for critical outages is 1 hour response time."
    ).encode("utf-8")

    docs = extract_documents_from_bytes("policy.txt", sample_text)
    kb = RAGKnowledgeBase()
    cfg = AppConfig.from_env(provider_override="openai_compatible", api_key_override="test")
    summary = kb.build_index(docs, cfg)

    assert summary.backend == "tfidf_fallback"
    assert summary.chunk_count >= 1

    hits = kb.retrieve("annual leave days", top_k=2)
    assert len(hits) >= 1
    assert "24 paid annual leave" in hits[0][0].page_content


def test_weather_report_markdown_fallback():
    report = WeatherReport(
        city="Bengaluru",
        region="Karnataka",
        country="India",
        latitude=12.97,
        longitude=77.59,
        observation_time="2026-12-31T10:30",
        timezone="Asia/Kolkata",
        temperature_c=24.5,
        feels_like_c=25.0,
        humidity_pct=62,
        wind_speed_kmh=11.2,
        precipitation_mm=0.0,
        condition="Partly cloudy",
        emoji="⛅",
        daily_outlook=[],
    )
    md = report.to_markdown()
    assert "Bengaluru" in md
    assert "24.5°C" in md
    assert "62%" in md
