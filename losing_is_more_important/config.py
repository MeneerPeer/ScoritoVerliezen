"""Configuration loading for the prediction pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class PoissonConfig(BaseModel):
    """Poisson model parameters."""

    base_total_goals: float = 2.6
    base_lambda: float = 1.3
    strength_factor: float = 0.004
    max_goals: int = 6
    min_lambda: float = 0.3
    max_lambda: float = 3.5


class ScoritoConfig(BaseModel):
    """Scorito API and scraping configuration."""

    # Pad naar geplukte scorito_Config.json (of auto-fetch van scorito.com/config.json)
    config_file: str = "data/scorito_Config.json"
    game_type: str = "footballTournamentPrediction"
    # WK 2026 Scorito IDs
    football_event_id: int | None = 750
    football_market_phase_id: int | None = 458
    football_round_of_32_market_phase_id: int | None = 459
    ftm_game_id: int | None = 301
    base_url: str = "https://www.scorito.com"
    teams_endpoint: str = (
        "{footballApi}/footballGeneric/v2.0/teams/event/{football_event_id}"
    )
    matches_endpoint: str = (
        "{footballApi}/footballGeneric/v2.0/matches/marketphase/{football_market_phase_id}"
    )
    latest_player_lineup_endpoint: str = (
        "{footballApi}/footballGeneric/v2.0/latestplayerlineup"
    )
    # Volledig speelschema incl. knock-out (104 wedstrijden); poule-only = marketphase/458
    all_matches_endpoint: str = (
        "{footballApi}/footballGeneric/v2.0/matches/event/{football_event_id}"
    )
    group_rankings_endpoint: str = (
        "{footballApi}/footballGeneric/v2.0/eventrankings/{football_event_id}"
    )
    players_endpoint: str = "{footballTournamentApiQuery}/player/v1.0/{ftm_game_id}"
    endpoint_candidates: list[str] = Field(default_factory=list)
    json_match_paths: list[str] = Field(
        default_factory=lambda: ["Content", "matches", "data", "results"],
    )
    json_field_mapping: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "match_id": ["id", "match_id", "matchId", "MatchId", "fixtureId"],
            "home_team": [
                "home_team", "homeTeam", "home", "team_home", "homeTeamName",
                "HomeTeamId", "homeCountry.name", "home.name",
            ],
            "away_team": [
                "away_team", "awayTeam", "away", "team_away", "awayTeamName",
                "AwayTeamId", "awayCountry.name", "away.name",
            ],
            "group": ["group", "group_name", "groupName", "pool", "groupLetter"],
            "stage": ["stage", "round", "phase", "EventRoundId", "roundName"],
        },
    )
    html_selectors: dict[str, str] = Field(default_factory=dict)
    cache_file: str = "data/cache/scorito_matches.json"
    cache_ttl_hours: int = 24
    request_timeout_seconds: int = 30
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0
    # Scorito MatchDate heeft geen timezone; default UTC → Europe/Amsterdam
    match_date_source_timezone: str = "UTC"


class TeamNormalizationConfig(BaseModel):
    """Team name alias mapping."""

    aliases: dict[str, str] = Field(default_factory=dict)


class TournamentConfig(BaseModel):
    """World Cup tournament structure."""

    groups: list[str] = Field(
        default_factory=lambda: list("ABCDEFGHIJKL"),
    )
    teams_per_group: int = 4
    advance_per_group: int = 2
    knockout_stages: list[str] = Field(
        default_factory=lambda: [
            "Round of 32",
            "Round of 16",
            "Quarter-final",
            "Semi-final",
            "Final",
        ],
    )


class RoundOf32Config(BaseModel):
    """Round of 32 prediction settings."""

    top_scorers_count: int = 4
    stage_label: str = "Achtste finale"
    allowed_positions: list[str] = Field(
        default_factory=lambda: ["DF", "DM", "CB", "LB", "RB"],
    )
    max_per_country: int = 1
    min_expected_minutes: float = 180.0


class TopScorersConfig(BaseModel):
    """Anti-topscorer selection weights."""

    count: int = 6
    weight_low_expected_goals: float = 3.0
    weight_low_minutes: float = 1.5
    weight_no_penalty: float = 1.0
    weight_underdog_country: float = 2.0
    weight_defensive_position: float = 0.5
    unlikely_positions: list[str] = Field(
        default_factory=lambda: ["GK", "DF", "DM", "CB", "LB", "RB"],
    )


class OutputConfig(BaseModel):
    """Output file names and CSV settings for Excel."""

    predictions_file: str = "predictions.csv"
    scorito_predictions_file: str = "predictions_scorito.csv"
    champion_file: str = "champion_prediction.csv"
    top_scorers_file: str = "top_scorer_predictions.csv"
    round_of_32_predictions_file: str = "round_of_32_predictions.csv"
    round_of_32_scorito_predictions_file: str = "round_of_32_predictions_scorito.csv"
    round_of_32_top_scorers_file: str = "round_of_32_top_scorer_predictions.csv"
    # Excel (NL/EU): puntkomma + UTF-8 BOM + komma als decimaal
    csv_separator: str = ";"
    csv_encoding: str = "utf-8-sig"
    csv_decimal: str = ","


class AppConfig(BaseModel):
    """Full application configuration."""

    poisson: PoissonConfig = Field(default_factory=PoissonConfig)
    scorito: ScoritoConfig = Field(default_factory=ScoritoConfig)
    team_normalization: TeamNormalizationConfig = Field(
        default_factory=TeamNormalizationConfig,
    )
    tournament: TournamentConfig = Field(default_factory=TournamentConfig)
    round_of_32: RoundOf32Config = Field(default_factory=RoundOf32Config)
    top_scorers: TopScorersConfig = Field(default_factory=TopScorersConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


class EnvSettings(BaseSettings):
    """Environment variables for Scorito session."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    scorito_cookie: str = ""
    scorito_session_header: str = ""
    scorito_user_agent: str = "Mozilla/5.0 (compatible; losing-is-more-important/1.0)"
    scorito_referer: str = "https://www.scorito.com/"


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load YAML configuration from disk."""
    path = config_path or DEFAULT_CONFIG_PATH
    if not path.exists():
        return AppConfig()

    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    return AppConfig.model_validate(raw)


def resolve_path(relative: str, base: Path | None = None) -> Path:
    """Resolve a path relative to project root."""
    root = base or PROJECT_ROOT
    candidate = Path(relative)
    if candidate.is_absolute():
        return candidate
    return root / candidate


def load_env_settings() -> EnvSettings:
    """Load environment settings from .env."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        return EnvSettings(_env_file=str(env_path))
    return EnvSettings()
