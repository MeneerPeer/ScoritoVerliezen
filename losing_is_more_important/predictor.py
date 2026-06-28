"""Main prediction pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from losing_is_more_important.config import AppConfig, load_config
from losing_is_more_important.fifa_strength import TeamNotFoundError, compute_lambdas
from losing_is_more_important.losing_twist import apply_twist, twist_winner
from losing_is_more_important.poisson_model import predict_score, winner


@dataclass
class MatchPrediction:
    """Complete prediction for a single match."""

    match_id: str
    home_team: str
    away_team: str
    model_home_goals: int
    model_away_goals: int
    twisted_home_goals: int
    twisted_away_goals: int
    model_winner: str
    twisted_winner: str
    confidence: float
    group: str | None = None
    stage: str | None = None
    match_date: str | None = None


class PredictorError(Exception):
    """Prediction pipeline error."""


def predict_match(
    match_id: str,
    home_team: str,
    away_team: str,
    rankings: pd.DataFrame,
    config: AppConfig | None = None,
    *,
    group: str | None = None,
    stage: str | None = None,
    match_date: str | None = None,
) -> MatchPrediction:
    """Predict a single match with Poisson model and losing twist."""
    cfg = config or load_config()

    if not home_team or not away_team:
        raise PredictorError(f"Incomplete wedstrijd {match_id}: ontbrekende teamnamen.")

    home_lambda, away_lambda = compute_lambdas(home_team, away_team, rankings, cfg)
    model = predict_score(home_lambda, away_lambda, cfg)
    twisted = apply_twist(model.home_goals, model.away_goals)

    return MatchPrediction(
        match_id=match_id,
        home_team=home_team,
        away_team=away_team,
        model_home_goals=model.home_goals,
        model_away_goals=model.away_goals,
        twisted_home_goals=twisted.home_goals,
        twisted_away_goals=twisted.away_goals,
        model_winner=winner(
            model.home_goals,
            model.away_goals,
            home_team,
            away_team,
        ),
        twisted_winner=twist_winner(
            twisted.home_goals,
            twisted.away_goals,
            home_team,
            away_team,
        ),
        confidence=model.confidence,
        group=group,
        stage=stage,
        match_date=match_date,
    )


def predict_all_matches(
    matches: pd.DataFrame,
    rankings: pd.DataFrame,
    config: AppConfig | None = None,
) -> list[MatchPrediction]:
    """
    Predict all matches in DataFrame.

    Skips incomplete rows and raises on missing FIFA teams.
    """
    cfg = config or load_config()
    predictions: list[MatchPrediction] = []
    errors: list[str] = []

    for _, row in matches.iterrows():
        home = str(row["home_team"]).strip()
        away = str(row["away_team"]).strip()
        match_id = str(row["match_id"])

        if not home or not away:
            errors.append(f"Wedstrijd {match_id}: ontbrekende teamnamen")
            continue

        try:
            pred = predict_match(
                match_id=match_id,
                home_team=home,
                away_team=away,
                rankings=rankings,
                config=cfg,
                group=str(row["group"]) if pd.notna(row.get("group")) else None,
                stage=str(row["stage"]) if pd.notna(row.get("stage")) else None,
                match_date=str(row["match_date"]) if pd.notna(row.get("match_date")) else None,
            )
            predictions.append(pred)
        except TeamNotFoundError as exc:
            errors.append(str(exc))

    if errors and not predictions:
        raise PredictorError("\n".join(errors))

    if errors:
        # Warn but continue with valid matches
        import warnings

        warnings.warn(
            f"Waarschuwingen bij voorspelling:\n" + "\n".join(errors),
            stacklevel=2,
        )

    return predictions


def predictions_to_dataframe(predictions: list[MatchPrediction]) -> pd.DataFrame:
    """Convert predictions to DataFrame for export."""
    rows = [
        {
            "match_id": p.match_id,
            "home_team": p.home_team,
            "away_team": p.away_team,
            "model_home_goals": p.model_home_goals,
            "model_away_goals": p.model_away_goals,
            "twisted_home_goals": p.twisted_home_goals,
            "twisted_away_goals": p.twisted_away_goals,
            "model_winner": p.model_winner,
            "twisted_winner": p.twisted_winner,
            "confidence": round(p.confidence, 4),
            "group": p.group or "",
            "stage": p.stage or "",
            "match_date": p.match_date or "",
        }
        for p in predictions
    ]
    return pd.DataFrame(rows)
