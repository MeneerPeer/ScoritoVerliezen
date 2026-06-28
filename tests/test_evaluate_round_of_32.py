"""Tests for Round of 32 evaluation."""

from __future__ import annotations

import pandas as pd

from losing_is_more_important.evaluator import evaluate_predictions, format_evaluation_report
from losing_is_more_important.scorito_models import MatchRecord


def test_evaluate_round_of_32_predictions() -> None:
    predictions = pd.DataFrame(
        [
            {
                "match_id": "64328",
                "home_team": "South Africa",
                "away_team": "Canada",
                "model_home_goals": 0,
                "model_away_goals": 1,
                "twisted_home_goals": 1,
                "twisted_away_goals": 0,
                "model_winner": "Canada",
                "twisted_winner": "South Africa",
                "group": "",
                "stage": "Achtste finale",
            },
            {
                "match_id": "64347",
                "home_team": "Brazil",
                "away_team": "Japan",
                "model_home_goals": 2,
                "model_away_goals": 0,
                "twisted_home_goals": 0,
                "twisted_away_goals": 2,
                "model_winner": "Brazil",
                "twisted_winner": "Japan",
                "group": "",
                "stage": "Achtste finale",
            },
        ],
    )
    records = [
        MatchRecord(
            match_id="64328",
            home_team="Zuid-Afrika",
            away_team="Canada",
            stage="Achtste finale",
            raw={"Status": 2, "HomeScore": 1, "AwayScore": 0},
        ),
        MatchRecord(
            match_id="64347",
            home_team="Brazilië",
            away_team="Japan",
            stage="Achtste finale",
            raw={"Status": 0, "HomeScore": 0, "AwayScore": 0},
        ),
    ]

    summary = evaluate_predictions(predictions, records)
    assert summary.played == 1
    assert summary.exact_twisted == 1
    assert summary.predicted_model_goals == 1
    assert summary.predicted_twisted_goals == 1
    assert summary.actual_goals == 1

    report = format_evaluation_report(summary, title="Evaluatie achtste finales")
    assert "Evaluatie achtste finales" in report
    assert "(Achtste finale)" in report
    assert "Werkelijk gescoord:  1" in report
