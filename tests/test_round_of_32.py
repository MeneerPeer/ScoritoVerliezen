"""Tests for Round of 32 pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from losing_is_more_important.exporter import export_round_of_32_predictions
from losing_is_more_important.predictor import MatchPrediction, predict_all_matches
from losing_is_more_important.scorito_football_api import lineup_players_to_dataframe_rows
from losing_is_more_important.top_scorer_selector import (
    TopScorerSelectorError,
    select_round_of_32_top_scorers,
)


def test_lineup_players_filtered_to_qualified_teams() -> None:
    lineup = [
        {"PlayerId": 1, "TeamId": 42, "MatchDate": "2026-06-20", "LineUpStatus": 2},
        {"PlayerId": 2, "TeamId": 99, "MatchDate": "2026-06-20", "LineUpStatus": 1},
        {"PlayerId": 3, "TeamId": 42, "MatchDate": "2026-06-20", "LineUpStatus": 0},
    ]
    players_by_id = {
        1: {
            "PlayerId": 1,
            "ShortName": "A. Test",
            "TeamId": 42,
            "Position": 2,
            "CareerCaps": 10,
            "CareerGoals": 0,
            "IsActive": True,
            "ClubName": "Ajax",
        },
        2: {
            "PlayerId": 2,
            "ShortName": "B. Other",
            "TeamId": 99,
            "Position": 8,
            "CareerCaps": 10,
            "CareerGoals": 5,
            "IsActive": True,
            "ClubName": "Club",
        },
    }
    team_lookup = {42: "Nederland", 99: "Eliminated"}

    rows = lineup_players_to_dataframe_rows(
        lineup,
        players_by_id,
        team_lookup,
        qualified_team_ids={42},
    )

    assert len(rows) == 1
    assert rows[0]["player"] == "A. Test"
    assert rows[0]["country"] == "Nederland"
    assert rows[0]["expected_minutes"] == 630.0


def test_lineup_skips_inactive_players() -> None:
    lineup = [
        {"PlayerId": 1, "TeamId": 42, "MatchDate": "2026-06-20", "LineUpStatus": 2},
    ]
    players_by_id = {
        1: {
            "PlayerId": 1,
            "ShortName": "Inactive",
            "TeamId": 42,
            "Position": 2,
            "CareerCaps": 10,
            "CareerGoals": 0,
            "IsActive": False,
            "ClubName": "Ajax",
        },
    }

    rows = lineup_players_to_dataframe_rows(
        lineup,
        players_by_id,
        {42: "Nederland"},
        qualified_team_ids={42},
    )
    assert rows == []


def test_select_round_of_32_top_scorers() -> None:
    players = pd.DataFrame(
        {
            "player": ["GK1", "DF1", "DF2", "DM1", "MF1", "FW1", "DF3", "DF4"],
            "country": [
                "Netherlands", "Netherlands", "Germany", "Germany",
                "France", "France", "Morocco", "Japan",
            ],
            "position": ["GK", "DF", "DF", "DM", "MF", "FW", "DF", "DF"],
            "club": [""] * 8,
            "expected_minutes": [630.0] * 8,
            "expected_goals": [0.0, 0.0, 0.1, 0.1, 0.5, 4.0, 0.0, 0.0],
            "is_penalty_taker": [False] * 8,
        },
    )
    preds = [
        MatchPrediction(
            match_id="r1",
            home_team="Netherlands",
            away_team="Germany",
            model_home_goals=1,
            model_away_goals=0,
            twisted_home_goals=0,
            twisted_away_goals=1,
            model_winner="Netherlands",
            twisted_winner="Germany",
            confidence=0.12,
            stage="Achtste finale",
        ),
        MatchPrediction(
            match_id="r2",
            home_team="France",
            away_team="Morocco",
            model_home_goals=1,
            model_away_goals=0,
            twisted_home_goals=0,
            twisted_away_goals=1,
            model_winner="France",
            twisted_winner="Morocco",
            confidence=0.12,
            stage="Achtste finale",
        ),
        MatchPrediction(
            match_id="r3",
            home_team="Brazil",
            away_team="Japan",
            model_home_goals=2,
            model_away_goals=0,
            twisted_home_goals=0,
            twisted_away_goals=2,
            model_winner="Brazil",
            twisted_winner="Japan",
            confidence=0.12,
            stage="Achtste finale",
        ),
    ]
    rankings = pd.DataFrame(
        {
            "country": ["Netherlands", "Germany", "France", "Morocco", "Japan", "Brazil"],
            "rank": [1, 2, 3, 4, 5, 6],
            "points": [1800, 1700, 1600, 1500, 1400, 1300],
        },
    )

    result = select_round_of_32_top_scorers(
        players,
        preds,
        rankings,
        qualified_countries={"Nederland", "Duitsland", "Frankrijk", "Marokko", "Japan", "Brazilië"},
    )

    assert len(result) == 4
    assert "GK1" not in set(result["player"])
    assert "MF1" not in set(result["player"])
    assert "FW1" not in set(result["player"])
    assert set(result["position"]).issubset({"DF", "DM", "CB", "LB", "RB"})
    assert len(set(result["country"])) == 4


def test_select_round_of_32_requires_defensive_players() -> None:
    players = pd.DataFrame(
        {
            "player": ["FW1"],
            "country": ["France"],
            "position": ["FW"],
            "club": [""],
            "expected_minutes": [630.0],
            "expected_goals": [0.0],
            "is_penalty_taker": [False],
        },
    )
    with pytest.raises(TopScorerSelectorError):
        select_round_of_32_top_scorers(
            players,
            [],
            pd.DataFrame({"country": ["France"], "rank": [1], "points": [1600]}),
            qualified_countries={"Frankrijk"},
        )


def test_export_round_of_32_predictions(tmp_path) -> None:
    preds = [
        MatchPrediction(
            match_id="64328",
            home_team="South Africa",
            away_team="Canada",
            model_home_goals=1,
            model_away_goals=2,
            twisted_home_goals=2,
            twisted_away_goals=1,
            model_winner="Canada",
            twisted_winner="South Africa",
            confidence=0.12,
            group=None,
            stage="Achtste finale",
            match_date="2026-06-28T19:00:00",
        ),
    ]
    paths = export_round_of_32_predictions(preds, tmp_path)
    assert paths["predictions"].name == "round_of_32_predictions.csv"
    assert paths["scorito"].name == "round_of_32_predictions_scorito.csv"

    scorito_df = pd.read_csv(paths["scorito"], sep=";")
    assert scorito_df.iloc[0]["groep"] == "Achtste finale"
