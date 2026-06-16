"""Anti-topscorer selection — pick unlikely goal scorers."""

from __future__ import annotations

import pandas as pd

from losing_is_more_important.config import AppConfig, load_config
from losing_is_more_important.tournament_simulator import TournamentResult, simulate_tournament
from losing_is_more_important.predictor import MatchPrediction


class TopScorerSelectorError(Exception):
    """Top scorer selection failed."""


def _normalize_expected(series: pd.Series) -> pd.Series:
    """Normalize a series to 0-1 range for scoring."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(0.5, index=series.index)
    return (series - min_val) / (max_val - min_val)


def compute_anti_top_scorer_score(
    players: pd.DataFrame,
    deep_run_countries: set[str],
    config: AppConfig | None = None,
) -> pd.DataFrame:
    """
    Compute anti-topscorer score for each player.

    Higher score = less logical as topscorer = better pick for our philosophy.
    """
    cfg = config or load_config()
    ts = cfg.top_scorers

    df = players.copy()

    # Lower expected goals = higher score
    norm_goals = _normalize_expected(df["expected_goals"])
    goal_score = (1.0 - norm_goals) * ts.weight_low_expected_goals

    # Lower minutes = higher score
    norm_minutes = _normalize_expected(df["expected_minutes"])
    minute_score = (1.0 - norm_minutes) * ts.weight_low_minutes

    # Non penalty takers preferred
    penalty_score = (~df["is_penalty_taker"].astype(bool)).astype(float) * ts.weight_no_penalty

    # Countries that go far in twisted sim but player isn't a scorer
    country_deep = df["country"].isin(deep_run_countries).astype(float)
    underdog_score = country_deep * ts.weight_underdog_country

    # Defensive positions less logical
    unlikely = df["position"].isin(ts.unlikely_positions).astype(float)
    position_score = unlikely * ts.weight_defensive_position

    df["anti_top_scorer_score"] = (
        goal_score + minute_score + penalty_score + underdog_score + position_score
    ).round(4)

    return df


def _deep_run_countries(
    tournament: TournamentResult,
    config: AppConfig,
) -> set[str]:
    """Identify countries that advance far in twisted simulation."""
    countries: set[str] = set()

    for standings in tournament.group_standings.values():
        advance = config.tournament.advance_per_group
        for standing in standings[:advance]:
            countries.add(standing.team)

    for match in tournament.knockout_matches:
        countries.add(match.home_team)
        countries.add(match.away_team)

    if tournament.champion:
        countries.add(tournament.champion)

    return countries


def select_top_scorers(
    players: pd.DataFrame,
    predictions: list[MatchPrediction],
    rankings: pd.DataFrame,
    config: AppConfig | None = None,
) -> pd.DataFrame:
    """
    Select 6 anti-topscorers.

    Prefers players with low expected goals, limited minutes,
    no penalty duty, from countries that go far in twisted simulation.
    """
    cfg = config or load_config()
    count = cfg.top_scorers.count

    if players.empty:
        raise TopScorerSelectorError(
            "Geen spelers beschikbaar. Lever data/players.csv aan of "
            "configureer Scorito players endpoint.",
        )

    tournament = simulate_tournament(predictions, rankings, cfg)
    deep_countries = _deep_run_countries(tournament, cfg)

    scored = compute_anti_top_scorer_score(players, deep_countries, cfg)

    # Sort by anti score descending, then by player name for determinism
    scored = scored.sort_values(
        ["anti_top_scorer_score", "player"],
        ascending=[False, True],
    )

    # Avoid picking obvious favorites: exclude top expected_goals quartile
    threshold = scored["expected_goals"].quantile(0.75)
    candidates = scored[scored["expected_goals"] <= threshold]

    if len(candidates) < count:
        candidates = scored

    selected = candidates.head(count).copy()
    selected["rank"] = range(1, len(selected) + 1)

    selected["reason"] = selected.apply(
        lambda r: _build_reason(r, deep_countries),
        axis=1,
    )

    columns = [
        "rank",
        "player",
        "country",
        "position",
        "expected_goals",
        "expected_minutes",
        "anti_top_scorer_score",
        "reason",
    ]
    return selected[columns].reset_index(drop=True)


def _build_reason(row: pd.Series, deep_countries: set[str]) -> str:
    """Build human-readable reason for selection."""
    parts = ["Anti-favoriet: lage verwachting doelpunten"]
    if row["expected_minutes"] < 300:
        parts.append("beperkte speelminuten")
    if not row.get("is_penalty_taker", False):
        parts.append("geen penaltynemer")
    if row["country"] in deep_countries:
        parts.append(f"land ({row['country']}) komt ver in twisted simulatie")
    if row["position"] in ("GK", "DF", "CB", "LB", "RB", "DM"):
        parts.append("defensieve positie")
    return "; ".join(parts) + "."
