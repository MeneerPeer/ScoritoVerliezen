"""Tests for Scorito HTTP client."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from losing_is_more_important.config import AppConfig, ScoritoConfig
from losing_is_more_important.scorito_client import ScoritoClient
from losing_is_more_important.scorito_exceptions import (
    ScoritoAuthError,
    ScoritoIncompleteDataError,
    ScoritoRateLimitError,
)


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    """Test config with temp cache and isolated Scorito API config."""
    api_config = {
        "footballTournamentPredictionApiQuery": "https://test-prediction.scorito.com",
        "footballTournamentApiQuery": "https://test-query.scorito.com",
    }
    api_path = tmp_path / "scorito_Config.json"
    api_path.write_text(json.dumps(api_config), encoding="utf-8")

    return AppConfig(
        scorito=ScoritoConfig(
            config_file=str(api_path),
            game_type="footballTournamentPrediction",
            football_event_id=None,
            football_market_phase_id=None,
            ftm_game_id=None,
            base_url="https://www.scorito.com",
            matches_endpoint="/api/competition/{competition_id}/matches",
            cache_file=str(tmp_path / "cache.json"),
            cache_ttl_hours=24,
            max_retries=2,
            retry_backoff_seconds=0,
        ),
    )


def _mock_response(
    status_code: int = 200,
    json_data: dict | None = None,
    text: str = "",
    url: str = "https://www.scorito.com/api/competition/123/matches",
    content_type: str = "application/json",
) -> httpx.Response:
    """Create mock httpx response."""
    request = httpx.Request("GET", url)
    if json_data is not None:
        content = json.dumps(json_data).encode()
    else:
        content = text.encode()
    return httpx.Response(
        status_code=status_code,
        content=content,
        request=request,
        headers={"content-type": content_type},
    )


class TestScoritoClient:
    """Scorito client tests with mocked HTTP."""

    def test_fetch_matches_json(self, config: AppConfig) -> None:
        """Parse matches from JSON response."""
        json_data = {
            "matches": [
                {
                    "id": "m1",
                    "homeTeam": "Netherlands",
                    "awayTeam": "Germany",
                    "group": "A",
                },
                {
                    "id": "m2",
                    "home_team": "France",
                    "away_team": "Spain",
                    "group": "B",
                },
            ],
        }
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _mock_response(json_data=json_data)

        with ScoritoClient(config=config, client=mock_client) as client:
            matches = client.fetch_matches(
                "https://www.scorito.com/competition/123",
                use_cache=False,
            )

        assert len(matches) == 2
        assert matches[0].home_team == "Netherlands"
        assert matches[0].away_team == "Germany"
        assert matches[0].group == "A"

    def test_fetch_matches_html_fallback(self, config: AppConfig) -> None:
        """Parse matches from HTML when JSON unavailable."""
        html = """
        <html><body>
            <div class="match">
                <span class="home-team">Brazil</span>
                <span class="away-team">Argentina</span>
            </div>
        </body></html>
        """
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _mock_response(
            text=html,
            content_type="text/html",
        )

        with ScoritoClient(config=config, client=mock_client) as client:
            matches = client.fetch_matches(
                "https://www.scorito.com/competition/456",
                use_cache=False,
            )

        assert len(matches) == 1
        assert matches[0].home_team == "Brazil"
        assert matches[0].away_team == "Argentina"

    def test_auth_error_401(self, config: AppConfig) -> None:
        """Raise ScoritoAuthError on 401."""
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _mock_response(status_code=401)

        with ScoritoClient(config=config, client=mock_client) as client:
            with pytest.raises(ScoritoAuthError):
                client.fetch_matches(
                    "https://www.scorito.com/competition/123",
                    use_cache=False,
                )

    def test_auth_error_403(self, config: AppConfig) -> None:
        """Raise ScoritoAuthError on 403."""
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _mock_response(status_code=403)

        with ScoritoClient(config=config, client=mock_client) as client:
            with pytest.raises(ScoritoAuthError):
                client.fetch_matches(
                    "https://www.scorito.com/competition/123",
                    use_cache=False,
                )

    def test_rate_limit(self, config: AppConfig) -> None:
        """Raise ScoritoRateLimitError on 429."""
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _mock_response(status_code=429)

        with ScoritoClient(config=config, client=mock_client) as client:
            with pytest.raises(ScoritoRateLimitError):
                client.fetch_matches(
                    "https://www.scorito.com/competition/123",
                    use_cache=False,
                )

    def test_empty_response(self, config: AppConfig) -> None:
        """Raise on empty JSON matches."""
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _mock_response(json_data={"matches": []})

        with ScoritoClient(config=config, client=mock_client) as client:
            with pytest.raises(ScoritoIncompleteDataError):
                client.fetch_matches(
                    "https://www.scorito.com/competition/123",
                    use_cache=False,
                )

    def test_cache_roundtrip(self, config: AppConfig) -> None:
        """Cache saves and loads matches."""
        json_data = {
            "matches": [
                {"id": "c1", "homeTeam": "USA", "awayTeam": "Mexico", "group": "C"},
            ],
        }
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _mock_response(json_data=json_data)

        with ScoritoClient(config=config, client=mock_client) as client:
            matches1 = client.fetch_matches(
                "https://www.scorito.com/competition/789",
            )
            matches2 = client.fetch_matches(
                "https://www.scorito.com/competition/789",
            )

        assert len(matches1) == 1
        assert len(matches2) == 1
        mock_client.get.assert_called_once()

    def test_extract_competition_id(self, config: AppConfig) -> None:
        """Extract ID from URL."""
        with ScoritoClient(config=config) as client:
            assert client.extract_competition_id(
                "https://www.scorito.com/competition/999/wk-poule",
            ) == "999"

    def test_incomplete_match_data(self, config: AppConfig) -> None:
        """Skip matches missing team names in JSON."""
        json_data = {
            "matches": [
                {"id": "bad", "homeTeam": "", "awayTeam": "Germany"},
                {"id": "good", "homeTeam": "Netherlands", "awayTeam": "Belgium", "group": "A"},
            ],
        }
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = _mock_response(json_data=json_data)

        with ScoritoClient(config=config, client=mock_client) as client:
            matches = client.fetch_matches(
                "https://www.scorito.com/competition/123",
                use_cache=False,
            )

        assert len(matches) == 1
        assert matches[0].home_team == "Netherlands"
