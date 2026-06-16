"""FIFA ranking strength calculations."""

from __future__ import annotations

import pandas as pd

from losing_is_more_important.config import AppConfig, load_config


class TeamNotFoundError(Exception):
    """Team not found in FIFA rankings."""


def lookup_team_points(team: str, rankings: pd.DataFrame) -> float:
    """Look up FIFA points for a team."""
    match = rankings[rankings["country"].str.lower() == team.lower()]
    if match.empty:
        raise TeamNotFoundError(
            f"Team '{team}' niet gevonden in FIFA-ranking. "
            "Voeg toe aan data/fifa_rankings.csv of config.yaml aliases.",
        )
    return float(match.iloc[0]["points"])


def lookup_team_rank(team: str, rankings: pd.DataFrame) -> int:
    """Look up FIFA rank for a team."""
    match = rankings[rankings["country"].str.lower() == team.lower()]
    if match.empty:
        raise TeamNotFoundError(f"Team '{team}' niet gevonden in FIFA-ranking.")
    return int(match.iloc[0]["rank"])


def compute_strength_diff(
    home_team: str,
    away_team: str,
    rankings: pd.DataFrame,
) -> float:
    """
    Compute strength difference (home points - away points).

    Positive means home team is stronger.
    """
    home_points = lookup_team_points(home_team, rankings)
    away_points = lookup_team_points(away_team, rankings)
    return home_points - away_points


def compute_lambdas(
    home_team: str,
    away_team: str,
    rankings: pd.DataFrame,
    config: AppConfig | None = None,
) -> tuple[float, float]:
    """
    Compute Poisson lambda values for home and away teams.

    Stronger team gets higher expected goals. Total goals target ~base_total_goals.
    """
    cfg = config or load_config()
    poisson = cfg.poisson

    home_points = lookup_team_points(home_team, rankings)
    away_points = lookup_team_points(away_team, rankings)
    point_diff = home_points - away_points

    # Base split: equal strength → equal lambda
    half_total = poisson.base_total_goals / 2.0

    # Adjust based on point difference
    home_adj = point_diff * poisson.strength_factor
    away_adj = -point_diff * poisson.strength_factor

    home_lambda = half_total + home_adj + 0.15  # small home advantage
    away_lambda = half_total + away_adj - 0.15

    home_lambda = max(poisson.min_lambda, min(poisson.max_lambda, home_lambda))
    away_lambda = max(poisson.min_lambda, min(poisson.max_lambda, away_lambda))

    # Renormalize to keep total near base_total_goals
    total = home_lambda + away_lambda
    if total > 0:
        scale = poisson.base_total_goals / total
        home_lambda *= scale
        away_lambda *= scale

    return round(home_lambda, 4), round(away_lambda, 4)
