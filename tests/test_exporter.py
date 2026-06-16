"""Tests for Scorito export format."""

from __future__ import annotations

from losing_is_more_important.exporter import build_scorito_predictions_df
from losing_is_more_important.predictor import MatchPrediction


def test_scorito_export_includes_group_and_datetime() -> None:
    preds = [
        MatchPrediction(
            match_id="1",
            home_team="Mexico",
            away_team="South Africa",
            model_home_goals=2,
            model_away_goals=0,
            twisted_home_goals=0,
            twisted_away_goals=2,
            model_winner="Mexico",
            twisted_winner="South Africa",
            confidence=0.15,
            group="A",
            match_date="2026-06-11T19:00:00",
        ),
    ]
    df = build_scorito_predictions_df(preds)
    assert list(df.columns) == ["groep", "datum", "tijd", "home_team", "away_team", "prediction"]
    assert df.iloc[0]["groep"] == "A"
    assert df.iloc[0]["datum"] == "11-06-2026"
    assert df.iloc[0]["tijd"] == "21:00"
    assert df.iloc[0]["prediction"] == "0-2"
