"""The losing twist — flip predicted scores so logical winners lose."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TwistedScore:
    """Score after applying the losing twist."""

    home_goals: int
    away_goals: int
    original_home: int
    original_away: int


class LosingTwistError(Exception):
    """Invalid score for twisting."""


def validate_score(home_goals: int, away_goals: int) -> None:
    """Validate score is suitable for twisting."""
    if home_goals < 0 or away_goals < 0:
        raise LosingTwistError("Scores mogen niet negatief zijn.")
    if home_goals == away_goals:
        raise LosingTwistError(
            "Gelijkspel mag niet door de pipeline komen. "
            "Kies eerst een niet-gelijke uitslag.",
        )


def apply_twist(home_goals: int, away_goals: int) -> TwistedScore:
    """
    Apply the losing twist: flip the score.

    Examples:
        2-1 → 1-2
        3-0 → 0-3
        1-0 → 0-1
    """
    validate_score(home_goals, away_goals)

    return TwistedScore(
        home_goals=away_goals,
        away_goals=home_goals,
        original_home=home_goals,
        original_away=away_goals,
    )


def twist_winner(
    home_goals: int,
    away_goals: int,
    home_team: str,
    away_team: str,
) -> str:
    """Determine winner after twist."""
    if away_goals > home_goals:
        return away_team
    return home_team
