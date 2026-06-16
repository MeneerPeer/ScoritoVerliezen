"""Tests for champion selector."""

from __future__ import annotations

import pandas as pd

from losing_is_more_important.champion_selector import select_champion
from losing_is_more_important.predictor import predict_all_matches


def test_champion_has_required_fields() -> None:
    """Champion output has all required columns."""
    rankings = pd.DataFrame(
        {
            "country": ["Mexico", "South Africa", "South Korea", "Qatar"],
            "rank": [15, 45, 22, 46],
            "points": [1630, 1475, 1587, 1470],
        },
    )
    matches = pd.DataFrame(
        {
            "match_id": ["A0", "A1", "A2"],
            "home_team": ["Mexico", "South Africa", "South Korea"],
            "away_team": ["South Africa", "South Korea", "Qatar"],
            "group": ["A", "A", "A"],
        },
    )
    preds = predict_all_matches(matches, rankings)
    champion = select_champion(preds, rankings)

    required = [
        "champion",
        "reason",
        "path_to_final",
        "total_twisted_wins",
        "total_twisted_goals_for",
        "total_twisted_goals_against",
    ]
    for field in required:
        assert field in champion
