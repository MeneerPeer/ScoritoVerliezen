"""Tests for prediction pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from losing_is_more_important.predictor import predict_all_matches, predict_match


@pytest.fixture
def rankings() -> pd.DataFrame:
    """Minimal FIFA rankings for testing."""
    return pd.DataFrame(
        {
            "country": ["Netherlands", "Germany", "France", "Spain", "Mexico", "South Africa"],
            "rank": [7, 9, 2, 3, 15, 45],
            "points": [1694, 1664, 1867, 1863, 1630, 1475],
        },
    )


@pytest.fixture
def matches() -> pd.DataFrame:
    """Sample group matches."""
    return pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "home_team": ["Netherlands", "France"],
            "away_team": ["Germany", "Spain"],
            "group": ["A", "B"],
        },
    )


class TestPredictor:
    """Full prediction pipeline tests."""

    def test_predict_match_no_draw(self, rankings: pd.DataFrame) -> None:
        """Single match prediction has no draws."""
        pred = predict_match("m1", "Netherlands", "Germany", rankings)
        assert pred.model_home_goals != pred.model_away_goals
        assert pred.twisted_home_goals != pred.twisted_away_goals

    def test_twist_flips_model(self, rankings: pd.DataFrame) -> None:
        """Twisted score is flip of model score."""
        pred = predict_match("m1", "Netherlands", "Germany", rankings)
        assert pred.twisted_home_goals == pred.model_away_goals
        assert pred.twisted_away_goals == pred.model_home_goals

    def test_predict_all_matches(self, matches: pd.DataFrame, rankings: pd.DataFrame) -> None:
        """Batch prediction works."""
        preds = predict_all_matches(matches, rankings)
        assert len(preds) == 2
        for p in preds:
            assert p.twisted_home_goals != p.twisted_away_goals

    def test_reproducible(self, rankings: pd.DataFrame) -> None:
        """Same input gives same output."""
        p1 = predict_match("m1", "Netherlands", "Germany", rankings)
        p2 = predict_match("m1", "Netherlands", "Germany", rankings)
        assert p1.model_home_goals == p2.model_home_goals
        assert p1.twisted_home_goals == p2.twisted_home_goals

    def test_missing_team_raises(self, rankings: pd.DataFrame) -> None:
        """Missing FIFA team raises error."""
        with pytest.raises(Exception):
            predict_all_matches(
                pd.DataFrame(
                    {
                        "match_id": ["x"],
                        "home_team": ["Unknownland"],
                        "away_team": ["Germany"],
                    },
                ),
                rankings,
            )
