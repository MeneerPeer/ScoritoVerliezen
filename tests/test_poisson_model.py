"""Tests for Poisson score model."""

from __future__ import annotations

import pytest

from losing_is_more_important.poisson_model import (
    build_score_matrix,
    is_draw,
    matrix_to_outcomes,
    pick_best_non_draw,
    predict_score,
)


class TestPoissonModel:
    """Poisson distribution model tests."""

    def test_score_matrix_shape(self) -> None:
        """Matrix has correct dimensions."""
        matrix = build_score_matrix(1.3, 1.1, max_goals=6)
        assert len(matrix) == 7
        assert all(len(row) == 7 for row in matrix)

    def test_score_matrix_sums_to_one(self) -> None:
        """Normalized matrix sums to ~1."""
        matrix = build_score_matrix(1.3, 1.1)
        total = sum(cell for row in matrix for cell in row)
        assert abs(total - 1.0) < 0.01

    def test_score_matrix_values_non_negative(self) -> None:
        """All probabilities are non-negative."""
        matrix = build_score_matrix(2.0, 0.5)
        assert all(cell >= 0 for row in matrix for cell in row)

    def test_pick_best_non_draw_skips_draws(self) -> None:
        """Best non-draw is selected even if draw is most likely."""
        from losing_is_more_important.poisson_model import ScoreOutcome

        outcomes = [
            ScoreOutcome(1, 1, 0.25),
            ScoreOutcome(2, 1, 0.20),
            ScoreOutcome(1, 0, 0.15),
        ]
        best = pick_best_non_draw(outcomes)
        assert not is_draw(best.home_goals, best.away_goals)
        assert best.home_goals == 2
        assert best.away_goals == 1

    def test_predict_no_draw(self) -> None:
        """Prediction never returns a draw."""
        for home_l, away_l in [(1.3, 1.3), (2.0, 0.5), (0.8, 2.5), (1.5, 1.5)]:
            pred = predict_score(home_l, away_l)
            assert pred.home_goals != pred.away_goals

    def test_stronger_team_favored(self) -> None:
        """Stronger team (higher lambda) tends to score more."""
        pred = predict_score(2.5, 0.8)
        assert pred.home_goals >= pred.away_goals

    def test_outcomes_sorted_by_probability(self) -> None:
        """Outcomes are sorted descending by probability."""
        matrix = build_score_matrix(1.3, 1.1)
        outcomes = matrix_to_outcomes(matrix)
        probs = [o.probability for o in outcomes]
        assert probs == sorted(probs, reverse=True)

    def test_confidence_between_zero_and_one(self) -> None:
        """Confidence is a valid probability."""
        pred = predict_score(1.3, 1.1)
        assert 0 < pred.confidence <= 1.0
