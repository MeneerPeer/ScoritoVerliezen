"""Load Scorito platform config (API base URLs) from JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from losing_is_more_important.config import PROJECT_ROOT, resolve_path


DEFAULT_CONFIG_URL = "https://www.scorito.com/config.json"
DEFAULT_LOCAL_CONFIG = PROJECT_ROOT / "data" / "scorito_Config.json"


# WK-poule spellen en bijbehorende API-sleutels uit scorito_Config.json
GAME_TYPE_REGISTRY: dict[str, dict[str, str]] = {
    "footballTournamentPrediction": {
        "query_api": "footballTournamentPredictionApiQuery",
        "command_api": "footballTournamentPredictionApiCommand",
        "data_api": "footballTournamentApiQuery",
        "stats_api": "footballTournamentStatsApiQuery",
        "description": "WK toernooi voorspellen (groepen A–L, kampioen, topscorers)",
    },
    "footballTournamentManagerPrediction": {
        "query_api": "footballTournamentManagerPredictionApiQuery",
        "command_api": "footballTournamentManagerPredictionApiCommand",
        "data_api": "footballTournamentManagerApiQuery",
        "stats_api": "footballTournamentManagerPredictionStatsApiQuery",
        "description": "Toernooi-manager voorspelspel",
    },
    "footballPromoPrediction": {
        "query_api": "footballPromoPredictionQueryApi",
        "command_api": "footballPromoPredictionCommandApi",
        "data_api": "footballPromoQueryApi",
        "description": "Promo / sponsored voorspelspel",
    },
    "matchKing": {
        "query_api": "matchKingPredictionQuery",
        "command_api": "matchKingPredictionCommand",
        "data_api": "matchKingQuery",
        "description": "Match King (bijv. Eredivisie)",
    },
    "footballManagerPrediction": {
        "query_api": "footballManagerPredictionQueryApi",
        "command_api": "footballManagerPredictionCommandApi",
        "data_api": "footballManagerQueryApi",
        "description": "Football Manager voorspellen",
    },
}


class ScoritoApiConfigError(Exception):
    """Failed to load Scorito API configuration."""


def load_scorito_api_config(path: Path | None = None) -> dict[str, Any]:
    """
    Load Scorito API config from local JSON file.

    Falls back to live config.json from scorito.com if local file missing.
    """
    candidates = [
        path,
        DEFAULT_LOCAL_CONFIG,
        PROJECT_ROOT / "data" / "scorito_config.json",
    ]

    for candidate in candidates:
        if candidate and candidate.exists():
            with candidate.open(encoding="utf-8") as handle:
                return json.load(handle)

    return fetch_scorito_api_config()


def fetch_scorito_api_config(url: str = DEFAULT_CONFIG_URL) -> dict[str, Any]:
    """Fetch Scorito platform config from the website."""
    try:
        response = httpx.get(
            url,
            timeout=30,
            headers={"Accept": "application/json", "User-Agent": "losing-is-more-important/1.0"},
        )
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        raise ScoritoApiConfigError(
            f"Kan Scorito-config niet laden van {url}: {exc}",
        ) from exc


def get_api_base(api_config: dict[str, Any], api_key: str) -> str:
    """Resolve an API base URL from config by key."""
    value = api_config.get(api_key)
    if not value or not isinstance(value, str):
        raise ScoritoApiConfigError(f"API-sleutel niet gevonden in Scorito-config: {api_key}")
    return value.rstrip("/")


def resolve_game_type(game_type: str) -> dict[str, str]:
    """Look up game type metadata."""
    if game_type not in GAME_TYPE_REGISTRY:
        known = ", ".join(sorted(GAME_TYPE_REGISTRY))
        raise ScoritoApiConfigError(
            f"Onbekend game_type '{game_type}'. Kies uit: {known}",
        )
    return GAME_TYPE_REGISTRY[game_type]


def get_game_api_bases(api_config: dict[str, Any], game_type: str) -> dict[str, str]:
    """Resolve all API bases for a game type."""
    meta = resolve_game_type(game_type)
    bases: dict[str, str] = {}
    for role, api_key in meta.items():
        if role == "description":
            continue
        if api_key not in api_config:
            continue
        bases[role] = get_api_base(api_config, api_key)
        bases[api_key] = bases[role]

    if "query_api" not in bases:
        raise ScoritoApiConfigError(
            f"Geen query API gevonden voor game_type '{game_type}'. "
            f"Verwacht sleutel: {meta['query_api']}",
        )
    return bases


def format_endpoint(template: str, competition_id: str, api_bases: dict[str, str]) -> str:
    """
    Fill endpoint template placeholders.

    Supports {competition_id} and {api_key} placeholders matching scorito_Config.json keys.
    """
    url = template.format(competition_id=competition_id, **api_bases)
    if url.startswith("http"):
        return url
    # If template is just a path, prefix with query API base
    query_base = api_bases.get("query_api") or next(iter(api_bases.values()))
    return f"{query_base.rstrip('/')}/{url.lstrip('/')}"


def list_game_types() -> list[dict[str, str]]:
    """Return available game types for CLI display."""
    return [
        {"id": key, "description": meta["description"], "query_api": meta["query_api"]}
        for key, meta in GAME_TYPE_REGISTRY.items()
    ]


def save_local_config(api_config: dict[str, Any], path: Path | None = None) -> Path:
    """Persist fetched config to data/scorito_Config.json."""
    target = path or DEFAULT_LOCAL_CONFIG
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(api_config, handle, indent=2, ensure_ascii=False)
    return target
