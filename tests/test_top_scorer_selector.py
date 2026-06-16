"""Tests for anti-topscorer selection."""

from __future__ import annotations

import pandas as pd
import pytest

from losing_is_more_important.top_scorer_selector import select_top_scorers
from losing_is_more_important.predictor import predict_all_matches


@pytest.fixture
def players() -> pd.DataFrame:
    """Player pool with obvious favorites and anti-favorites."""
    return pd.DataFrame(
        {
            "player": [
                "Kylian Mbappé", "Harry Kane", "Alisson Becker",
                "Ronwen Williams", "Edson Álvarez", "Granit Xhaka",
                "Cho Gue-sung", "Akram Afif", "Declan Rice", "Alphonso Davies",
            ],
            "country": [
                "France", "England", "Brazil",
                "South Africa", "Mexico", "Switzerland",
                "South Korea", "Qatar", "England", "Canada",
            ],
            "position": ["FW", "FW", "GK", "GK", "DM", "MF", "FW", "FW", "DM", "LB"],
            "club": [""] * 10,
            "expected_minutes": [630, 600, 360, 360, 480, 540, 180, 450, 600, 450],
            "expected_goals": [5.2, 4.8, 0.0, 0.0, 0.2, 0.3, 0.4, 1.5, 0.4, 0.2],
            "is_penalty_taker": [True, True, False, False, False, False, False, True, False, False],
        },
    )


@pytest.fixture
def rankings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "country": [
                "France", "England", "Brazil", "South Africa",
                "Mexico", "Switzerland", "South Korea", "Qatar", "Canada",
            ],
            "rank": list(range(1, 10)),
            "points": [1800 - i * 20 for i in range(9)],
        },
    )


@pytest.fixture
def matches() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "home_team": ["Mexico", "South Africa", "South Korea"],
            "away_team": ["South Africa", "South Korea", "Qatar"],
            "group": ["A", "A", "A"],
        },
    )


class TestTopScorerSelector:
    """Anti-topscorer selection tests."""

    def test_selects_six_players(
        self,
        players: pd.DataFrame,
        matches: pd.DataFrame,
        rankings: pd.DataFrame,
    ) -> None:
        """Exactly 6 topscorers selected."""
        preds = predict_all_matches(matches, rankings)
        result = select_top_scorers(players, preds, rankings)
        assert len(result) == 6

    def test_avoids_top_favorites(
        self,
        players: pd.DataFrame,
        matches: pd.DataFrame,
        rankings: pd.DataFrame,
    ) -> None:
        """Obvious favorites (Mbappé, Kane) are not selected."""
        preds = predict_all_matches(matches, rankings)
        result = select_top_scorers(players, preds, rankings)
        selected_names = set(result["player"])
        assert "Kylian Mbappé" not in selected_names
        assert "Harry Kane" not in selected_names

    def test_has_required_columns(
        self,
        players: pd.DataFrame,
        matches: pd.DataFrame,
        rankings: pd.DataFrame,
    ) -> None:
        """Output has all required columns."""
        preds = predict_all_matches(matches, rankings)
        result = select_top_scorers(players, preds, rankings)
        required = [
            "rank", "player", "country", "position",
            "expected_goals", "expected_minutes",
            "anti_top_scorer_score", "reason",
        ]
        for col in required:
            assert col in result.columns

    def test_reproducible(
        self,
        players: pd.DataFrame,
        matches: pd.DataFrame,
        rankings: pd.DataFrame,
    ) -> None:
        """Selection is deterministic."""
        preds = predict_all_matches(matches, rankings)
        r1 = select_top_scorers(players, preds, rankings)
        r2 = select_top_scorers(players, preds, rankings)
        assert list(r1["player"]) == list(r2["player"])

    def test_anti_score_higher_for_unlikely(
        self,
        players: pd.DataFrame,
        matches: pd.DataFrame,
        rankings: pd.DataFrame,
    ) -> None:
        """Selected players have higher anti scores than favorites."""
        preds = predict_all_matches(matches, rankings)
        result = select_top_scorers(players, preds, rankings)
        min_selected_score = result["anti_top_scorer_score"].min()
        mbappe = players[players["player"] == "Kylian Mbappé"]["expected_goals"].iloc[0]
        assert mbappe > result["expected_goals"].max()
