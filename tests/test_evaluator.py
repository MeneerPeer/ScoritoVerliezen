"""Tests for prediction evaluation."""

from __future__ import annotations

import pandas as pd

from losing_is_more_important.evaluator import (
    evaluate_predictions,
    format_evaluation_report,
    is_match_finished,
    match_winner,
    played_matches_from_records,
)
from losing_is_more_important.scorito_models import MatchRecord


def test_is_match_finished() -> None:
    assert is_match_finished({"Status": 2}) is True
    assert is_match_finished({"Status": 0}) is False


def test_match_winner() -> None:
    assert match_winner(2, 0, "Mexico", "South Africa") == "Mexico"
    assert match_winner(1, 1, "Canada", "Bosnia") == "DRAW"


def test_evaluate_predictions_computes_metrics() -> None:
    predictions = pd.DataFrame(
        [
            {
                "match_id": "1",
                "home_team": "Mexico",
                "away_team": "South Africa",
                "model_home_goals": 2,
                "model_away_goals": 0,
                "twisted_home_goals": 0,
                "twisted_away_goals": 2,
                "model_winner": "Mexico",
                "twisted_winner": "South Africa",
                "group": "A",
            },
            {
                "match_id": "2",
                "home_team": "Canada",
                "away_team": "Bosnia",
                "model_home_goals": 1,
                "model_away_goals": 0,
                "twisted_home_goals": 0,
                "twisted_away_goals": 1,
                "model_winner": "Canada",
                "twisted_winner": "Bosnia",
                "group": "B",
            },
            {
                "match_id": "3",
                "home_team": "Haiti",
                "away_team": "Scotland",
                "model_home_goals": 0,
                "model_away_goals": 1,
                "twisted_home_goals": 1,
                "twisted_away_goals": 0,
                "model_winner": "Scotland",
                "twisted_winner": "Haiti",
                "group": "C",
            },
        ],
    )
    records = [
        MatchRecord(
            match_id="1",
            home_team="Mexico",
            away_team="Zuid-Afrika",
            raw={"Status": 2, "HomeScore": 2, "AwayScore": 0},
        ),
        MatchRecord(
            match_id="2",
            home_team="Canada",
            away_team="Bosnië",
            raw={"Status": 2, "HomeScore": 1, "AwayScore": 1},
        ),
        MatchRecord(
            match_id="3",
            home_team="Haïti",
            away_team="Schotland",
            raw={"Status": 2, "HomeScore": 0, "AwayScore": 1},
        ),
        MatchRecord(
            match_id="4",
            home_team="France",
            away_team="Senegal",
            raw={"Status": 0, "HomeScore": 0, "AwayScore": 0},
        ),
    ]

    assert played_matches_from_records(records) == {
        "1": (2, 0),
        "2": (1, 1),
        "3": (0, 1),
    }

    summary = evaluate_predictions(predictions, records)
    assert summary.played == 3
    assert summary.exact_model == 2
    assert summary.exact_twisted == 0
    assert summary.model_winner_all == 2
    assert summary.model_winner_decided == 2
    assert summary.decided == 2
    assert summary.actual_draws == 1
    assert summary.mae_total == round((0 + 1 + 0) / 3, 2)
    assert summary.predicted_model_goals == 4
    assert summary.predicted_twisted_goals == 4
    assert summary.actual_goals == 5

    report = format_evaluation_report(summary, title="Test")
    assert "Gespeeld: 3 wedstrijden" in report
    assert "Model voorspeld:     4" in report
    assert "Werkelijk gescoord:  5" in report
    assert "Mexico - South Africa" in report
