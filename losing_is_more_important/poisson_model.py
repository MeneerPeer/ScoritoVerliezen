"""Poisson distribution model for football score predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

from losing_is_more_important.config import AppConfig, load_config


@dataclass(frozen=True)
class ScoreOutcome:
    """A single score outcome with probability."""

    home_goals: int
    away_goals: int
    probability: float


@dataclass(frozen=True)
class ScorePrediction:
    """Model prediction before and after twist."""

    home_goals: int
    away_goals: int
    confidence: float
    home_lambda: float
    away_lambda: float


def build_score_matrix(
    home_lambda: float,
    away_lambda: float,
    max_goals: int | None = None,
    config: AppConfig | None = None,
) -> np.ndarray:
    """
    Build Poisson score probability matrix.

    Returns matrix[home_goals, away_goals] for goals 0..max_goals.
    """
    cfg = config or load_config()
    limit = max_goals if max_goals is not None else cfg.poisson.max_goals

    matrix = np.zeros((limit + 1, limit + 1))
    for h in range(limit + 1):
        for a in range(limit + 1):
            matrix[h, a] = poisson.pmf(h, home_lambda) * poisson.pmf(a, away_lambda)

    # Normalize (truncated distribution)
    total = matrix.sum()
    if total > 0:
        matrix /= total

    return matrix


def matrix_to_outcomes(matrix: np.ndarray) -> list[ScoreOutcome]:
    """Convert score matrix to sorted list of outcomes."""
    outcomes: list[ScoreOutcome] = []
    for h in range(matrix.shape[0]):
        for a in range(matrix.shape[1]):
            prob = float(matrix[h, a])
            if prob > 0:
                outcomes.append(ScoreOutcome(h, a, prob))
    outcomes.sort(key=lambda o: o.probability, reverse=True)
    return outcomes


def is_draw(home_goals: int, away_goals: int) -> bool:
    """Check if score is a draw."""
    return home_goals == away_goals


def pick_best_non_draw(outcomes: list[ScoreOutcome]) -> ScoreOutcome:
    """
    Pick the most probable non-draw outcome.

    Draws are never selected as final predictions.
    """
    for outcome in outcomes:
        if not is_draw(outcome.home_goals, outcome.away_goals):
            return outcome

    # Fallback: should not happen with valid matrix
    raise ValueError("Geen niet-gelijke uitslag gevonden in scorematrix.")


def predict_score(
    home_lambda: float,
    away_lambda: float,
    config: AppConfig | None = None,
) -> ScorePrediction:
    """
    Predict the most likely non-draw score.

    Uses Poisson model, excludes draws from final selection.
    """
    cfg = config or load_config()
    matrix = build_score_matrix(home_lambda, away_lambda, config=cfg)
    outcomes = matrix_to_outcomes(matrix)
    best = pick_best_non_draw(outcomes)

    return ScorePrediction(
        home_goals=best.home_goals,
        away_goals=best.away_goals,
        confidence=best.probability,
        home_lambda=home_lambda,
        away_lambda=away_lambda,
    )


def winner(home_goals: int, away_goals: int, home_team: str, away_team: str) -> str:
    """Determine winner from score."""
    if home_goals > away_goals:
        return home_team
    if away_goals > home_goals:
        return away_team
    return "Draw"
