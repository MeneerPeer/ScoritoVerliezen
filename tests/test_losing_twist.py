"""Tests for the losing twist."""

from __future__ import annotations

import pytest

from losing_is_more_important.losing_twist import (
    LosingTwistError,
    apply_twist,
    twist_winner,
)


class TestLosingTwist:
    """Losing twist transformation tests."""

    @pytest.mark.parametrize(
        ("home", "away", "expected_home", "expected_away"),
        [
            (2, 1, 1, 2),
            (3, 0, 0, 3),
            (1, 0, 0, 1),
            (4, 2, 2, 4),
        ],
    )
    def test_flip_scores(
        self,
        home: int,
        away: int,
        expected_home: int,
        expected_away: int,
    ) -> None:
        """Scores are flipped correctly."""
        result = apply_twist(home, away)
        assert result.home_goals == expected_home
        assert result.away_goals == expected_away
        assert result.original_home == home
        assert result.original_away == away

    def test_draw_rejected(self) -> None:
        """Draws cannot be twisted."""
        with pytest.raises(LosingTwistError, match="Gelijkspel"):
            apply_twist(1, 1)

    def test_negative_rejected(self) -> None:
        """Negative scores rejected."""
        with pytest.raises(LosingTwistError, match="negatief"):
            apply_twist(-1, 2)

    def test_twist_winner_flips(self) -> None:
        """Winner after twist is the original loser."""
        twisted = apply_twist(2, 1)
        winner = twist_winner(twisted.home_goals, twisted.away_goals, "Home", "Away")
        assert winner == "Away"

    def test_total_goals_preserved(self) -> None:
        """Total goals remain the same after twist."""
        for home, away in [(2, 1), (3, 0), (4, 2)]:
            result = apply_twist(home, away)
            assert home + away == result.home_goals + result.away_goals
