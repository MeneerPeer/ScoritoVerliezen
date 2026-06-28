"""Poisson distribution model for football score predictions."""

from __future__ import annotations

import math
from dataclasses import dataclass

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


def poisson_pmf(k: int, lam: float) -> float:
    """Poisson probability mass function without scipy."""
    return math.exp(-lam) * lam**k / math.factorial(k)


def build_score_matrix(
    home_lambda: float,
    away_lambda: float,
    max_goals: int | None = None,
    config: AppConfig | None = None,
) -> list[list[float]]:
    """
    Build Poisson score probability matrix.

    Returns matrix[home_goals][away_goals] for goals 0..max_goals.
    """
    cfg = config or load_config()
    limit = max_goals if max_goals is not None else cfg.poisson.max_goals
    size = limit + 1

    matrix = [[0.0] * size for _ in range(size)]
    for h in range(size):
        home_prob = poisson_pmf(h, home_lambda)
        for a in range(size):
            matrix[h][a] = home_prob * poisson_pmf(a, away_lambda)

    total = sum(cell for row in matrix for cell in row)
    if total > 0:
        matrix = [[cell / total for cell in row] for row in matrix]

    return matrix


def matrix_to_outcomes(matrix: list[list[float]]) -> list[ScoreOutcome]:
    """Convert score matrix to sorted list of outcomes."""
    outcomes: list[ScoreOutcome] = []
    for h, row in enumerate(matrix):
        for a, prob in enumerate(row):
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
