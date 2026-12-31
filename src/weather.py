"""Real-time weather lookup tool powered by Open-Meteo (free, no API key required)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WMO_WEATHER_CODES: Dict[int, tuple[str, str]] = {
    0: ("Clear sky", "☀️"),
    1: ("Mainly clear", "🌤️"),
    2: ("Partly cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Foggy", "🌫️"),
    48: ("Depositing rime fog", "🌫️"),
    51: ("Light drizzle", "🌦️"),
    53: ("Moderate drizzle", "🌦️"),
    55: ("Dense drizzle", "🌧️"),
    56: ("Light freezing drizzle", "🌧️"),
    57: ("Dense freezing drizzle", "🌧️"),
    61: ("Slight rain", "🌦️"),
    63: ("Moderate rain", "🌧️"),
    65: ("Heavy rain", "🌧️"),
    66: ("Light freezing rain", "🌧️"),
    67: ("Heavy freezing rain", "🌧️"),
    71: ("Slight snowfall", "🌨️"),
    73: ("Moderate snowfall", "❄️"),
    75: ("Heavy snowfall", "❄️"),
    77: ("Snow grains", "🌨️"),
    80: ("Slight rain showers", "🌦️"),
    81: ("Moderate rain showers", "🌧️"),
    82: ("Violent rain showers", "⛈️"),
    85: ("Slight snow showers", "🌨️"),
    86: ("Heavy snow showers", "❄️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm with slight hail", "⛈️"),
    99: ("Thunderstorm with heavy hail", "⛈️"),
}


@dataclass
class WeatherReport:
    """Standardized live weather report."""

    city: str
    region: str
    country: str
    latitude: float
    longitude: float
    observation_time: str
    timezone: str
    temperature_c: float
    feels_like_c: float
    humidity_pct: int
    wind_speed_kmh: float
    precipitation_mm: float
    condition: str
    emoji: str
    daily_outlook: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def display_location(self) -> str:
        parts = [p for p in [self.city, self.region, self.country] if p]
        return ", ".join(parts)

    def to_markdown(self) -> str:
        """Deterministic fallback formatter when an LLM is unavailable."""
        lines = [
            f"### {self.emoji} Live Weather — {self.display_location}",
            f"**{self.condition}** · **{self.temperature_c:.1f}°C** (feels like **{self.feels_like_c:.1f}°C**)",
            "",
            f"- **Humidity:** {self.humidity_pct}%",
            f"- **Wind:** {self.wind_speed_kmh:.1f} km/h",
            f"- **Precipitation:** {self.precipitation_mm:.1f} mm",
            f"- **Updated:** `{self.observation_time}` ({self.timezone})",
        ]
        if self.daily_outlook:
            lines.append("")
            lines.append("**3-Day Outlook:**")
            for day in self.daily_outlook:
                lines.append(
                    f"- `{day['date']}`: {day['emoji']} {day['condition']} "
                    f"({day['temp_min_c']:.1f}°C – {day['temp_max_c']:.1f}°C, "
                    f"rain chance {day['rain_prob_pct']}%)"
                )
        return "\n".join(lines)


class WeatherLookupError(Exception):
    """Raised when live weather lookup cannot be completed."""


def _describe_wmo(code: Optional[int]) -> tuple[str, str]:
    if code is None:
        return ("Unknown conditions", "🌡️")
    return WMO_WEATHER_CODES.get(int(code), (f"Weather code {code}", "🌡️"))


def fetch_weather(city: str, timeout: int = 12) -> WeatherReport:
    """Resolve a city via Open-Meteo geocoding and fetch current + 3-day weather."""
    cleaned_city = (city or "").strip()
    if not cleaned_city:
        raise WeatherLookupError(
            "Please include a city name (for example: `What's the weather in Bengaluru?`)."
        )

    try:
        geo_resp = requests.get(
            GEOCODING_URL,
            params={"name": cleaned_city, "count": 1, "language": "en", "format": "json"},
            timeout=timeout,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
    except requests.RequestException as exc:
        raise WeatherLookupError(
            f"Could not reach the geocoding service right now: {exc}"
        ) from exc

    results = geo_data.get("results") or []
    if not results:
        raise WeatherLookupError(
            f"I couldn't find a location matching **{cleaned_city}**. "
            "Please try another spelling or include the country (e.g., `Paris, France`)."
        )

    place = results[0]
    lat = float(place["latitude"])
    lon = float(place["longitude"])

    try:
        wx_resp = requests.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "precipitation,weather_code,wind_speed_10m"
                ),
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max"
                ),
                "forecast_days": 3,
                "timezone": "auto",
            },
            timeout=timeout,
        )
        wx_resp.raise_for_status()
        wx_data = wx_resp.json()
    except requests.RequestException as exc:
        raise WeatherLookupError(
            f"Could not fetch live weather data for **{cleaned_city}** right now: {exc}"
        ) from exc

    current = wx_data.get("current") or {}
    daily = wx_data.get("daily") or {}

    cond, emoji = _describe_wmo(current.get("weather_code"))
    outlook: List[Dict[str, Any]] = []
    dates = daily.get("time") or []
    max_temps = daily.get("temperature_2m_max") or []
    min_temps = daily.get("temperature_2m_min") or []
    codes = daily.get("weather_code") or []
    rain_probs = daily.get("precipitation_probability_max") or []

    for i, date_str in enumerate(dates[:3]):
        d_cond, d_emoji = _describe_wmo(codes[i] if i < len(codes) else None)
        outlook.append(
            {
                "date": date_str,
                "condition": d_cond,
                "emoji": d_emoji,
                "temp_min_c": float(min_temps[i]) if i < len(min_temps) else 0.0,
                "temp_max_c": float(max_temps[i]) if i < len(max_temps) else 0.0,
                "rain_prob_pct": int(rain_probs[i]) if i < len(rain_probs) and rain_probs[i] is not None else 0,
            }
        )

    return WeatherReport(
        city=str(place.get("name", cleaned_city)),
        region=str(place.get("admin1", "") or ""),
        country=str(place.get("country", "") or ""),
        latitude=lat,
        longitude=lon,
        observation_time=str(current.get("time", "")),
        timezone=str(wx_data.get("timezone", "UTC")),
        temperature_c=float(current.get("temperature_2m", 0.0)),
        feels_like_c=float(current.get("apparent_temperature", 0.0)),
        humidity_pct=int(current.get("relative_humidity_2m", 0)),
        wind_speed_kmh=float(current.get("wind_speed_10m", 0.0)),
        precipitation_mm=float(current.get("precipitation", 0.0)),
        condition=cond,
        emoji=emoji,
        daily_outlook=outlook,
    )
