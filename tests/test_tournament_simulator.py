"""Tests for tournament simulation."""

from __future__ import annotations

import pandas as pd
import pytest

from losing_is_more_important.champion_selector import select_champion
from losing_is_more_important.predictor import predict_all_matches
from losing_is_more_important.tournament_simulator import (
    simulate_group_stage,
    simulate_tournament,
)


@pytest.fixture
def rankings() -> pd.DataFrame:
    """Rankings for 8 teams in 2 groups."""
    return pd.DataFrame(
        {
            "country": [
                "Mexico", "South Africa", "South Korea", "Qatar",
                "Canada", "Switzerland", "Netherlands", "Germany",
            ],
            "rank": [15, 45, 22, 46, 27, 17, 7, 9],
            "points": [1630, 1475, 1587, 1470, 1565, 1618, 1694, 1664],
        },
    )


@pytest.fixture
def group_matches() -> pd.DataFrame:
    """Round-robin for group A (4 teams = 6 matches)."""
    teams = ["Mexico", "South Africa", "South Korea", "Qatar"]
    rows = []
    idx = 0
    for i, home in enumerate(teams):
        for away in teams[i + 1:]:
            rows.append(
                {
                    "match_id": f"A{idx}",
                    "home_team": home,
                    "away_team": away,
                    "group": "A",
                },
            )
            idx += 1
    return pd.DataFrame(rows)


class TestTournamentSimulator:
    """Tournament simulation tests."""

    def test_group_standings(self, group_matches: pd.DataFrame, rankings: pd.DataFrame) -> None:
        """Group stage produces standings."""
        preds = predict_all_matches(group_matches, rankings)
        standings = simulate_group_stage(preds)
        assert "A" in standings
        assert len(standings["A"]) == 4
        # Sorted by points
        points = [s.points for s in standings["A"]]
        assert points == sorted(points, reverse=True)

    def test_full_simulation_produces_champion(
        self,
        group_matches: pd.DataFrame,
        rankings: pd.DataFrame,
    ) -> None:
        """Full simulation yields a champion."""
        preds = predict_all_matches(group_matches, rankings)
        result = simulate_tournament(preds, rankings)
        assert result.champion != ""
        assert result.champion in [
            "Mexico", "South Africa", "South Korea", "Qatar",
            "Canada", "Switzerland", "Netherlands", "Germany",
        ]

    def test_knockout_no_draws(self, group_matches: pd.DataFrame, rankings: pd.DataFrame) -> None:
        """Knockout matches have no draws."""
        preds = predict_all_matches(group_matches, rankings)
        result = simulate_tournament(preds, rankings)
        for match in result.knockout_matches:
            assert match.home_goals != match.away_goals

    def test_champion_from_twisted_scores(
        self,
        group_matches: pd.DataFrame,
        rankings: pd.DataFrame,
    ) -> None:
        """Champion selector uses twisted simulation."""
        preds = predict_all_matches(group_matches, rankings)
        champion = select_champion(preds, rankings)
        assert champion["champion"] != ""
        assert champion["total_twisted_wins"] >= 0
        assert "reason" in champion
        assert "path_to_final" in champion

    def test_champion_reproducible(
        self,
        group_matches: pd.DataFrame,
        rankings: pd.DataFrame,
    ) -> None:
        """Champion selection is deterministic."""
        preds = predict_all_matches(group_matches, rankings)
        c1 = select_champion(preds, rankings)
        c2 = select_champion(preds, rankings)
        assert c1["champion"] == c2["champion"]
