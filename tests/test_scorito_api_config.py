"""Tests for Scorito API config loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from losing_is_more_important.scorito_api_config import (
    GAME_TYPE_REGISTRY,
    format_endpoint,
    get_api_base,
    get_game_api_bases,
    load_scorito_api_config,
    resolve_game_type,
)


@pytest.fixture
def sample_config(tmp_path: Path) -> Path:
    """Minimal scorito config JSON."""
    data = {
        "footballTournamentPredictionApiQuery": "https://ftm-prediction-query.scorito.com",
        "footballTournamentApiQuery": "https://ftm-query.scorito.com",
        "websiteUrl": "https://www.scorito.com",
    }
    path = tmp_path / "scorito_Config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestScoritoApiConfig:
    """Scorito platform config tests."""

    def test_load_local_config(self, sample_config: Path) -> None:
        """Load config from local JSON file."""
        cfg = load_scorito_api_config(sample_config)
        assert cfg["footballTournamentPredictionApiQuery"] == (
            "https://ftm-prediction-query.scorito.com"
        )

    def test_get_api_base(self, sample_config: Path) -> None:
        """Resolve API base by key."""
        cfg = load_scorito_api_config(sample_config)
        assert get_api_base(cfg, "footballTournamentApiQuery") == "https://ftm-query.scorito.com"

    def test_game_type_bases(self, sample_config: Path) -> None:
        """Resolve all bases for WK poule game type."""
        cfg = load_scorito_api_config(sample_config)
        bases = get_game_api_bases(cfg, "footballTournamentPrediction")
        assert bases["query_api"] == "https://ftm-prediction-query.scorito.com"
        assert bases["data_api"] == "https://ftm-query.scorito.com"

    def test_format_endpoint(self, sample_config: Path) -> None:
        """Format endpoint template with placeholders."""
        cfg = load_scorito_api_config(sample_config)
        bases = get_game_api_bases(cfg, "footballTournamentPrediction")
        url = format_endpoint(
            "{footballTournamentPredictionApiQuery}/games/{competition_id}/matches",
            "12345",
            bases,
        )
        assert url == "https://ftm-prediction-query.scorito.com/games/12345/matches"

    def test_unknown_game_type(self) -> None:
        """Unknown game type raises error."""
        with pytest.raises(Exception):
            resolve_game_type("nonexistent")

    def test_registry_has_wk_type(self) -> None:
        """WK poule game type is registered."""
        assert "footballTournamentPrediction" in GAME_TYPE_REGISTRY
