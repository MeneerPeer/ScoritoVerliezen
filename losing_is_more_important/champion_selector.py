"""Champion selection from tournament simulation."""

from __future__ import annotations

import pandas as pd

from losing_is_more_important.config import AppConfig, load_config
from losing_is_more_important.predictor import MatchPrediction
from losing_is_more_important.tournament_simulator import (
    TournamentResult,
    compute_champion_stats,
    simulate_tournament,
)


class ChampionSelectorError(Exception):
    """Champion selection failed."""


def select_champion(
    predictions: list[MatchPrediction],
    rankings: pd.DataFrame,
    config: AppConfig | None = None,
) -> dict:
    """
    Select tournament champion from twisted simulation.

    The champion is the team that wins the simulated knockout bracket
    based entirely on twisted predictions.
    """
    cfg = config or load_config()

    if not predictions:
        raise ChampionSelectorError("Geen voorspellingen om kampioen uit te kiezen.")

    result: TournamentResult = simulate_tournament(predictions, rankings, cfg)

    if not result.champion:
        raise ChampionSelectorError(
            "Simulatie leverde geen kampioen op. Controleer groepsdata.",
        )

    stats = compute_champion_stats(
        result.champion,
        predictions,
        result.knockout_matches,
    )

    path_parts = []
    for match in result.knockout_matches:
        if match.winner == result.champion:
            opponent = (
                match.away_team
                if match.home_team == result.champion
                else match.home_team
            )
            path_parts.append(
                f"{match.stage}: vs {opponent} ({match.home_goals}-{match.away_goals})",
            )

    path_to_final = " → ".join(path_parts) if path_parts else "Groepsfase"

    return {
        "champion": result.champion,
        "reason": (
            f"Wint toernooi-simulatie op basis van omgedraaide voorspellingen. "
            f"{stats['total_twisted_wins']} twisted overwinningen in "
            f"{stats['total_twisted_goals_for']}-{stats['total_twisted_goals_against']} "
            f"doelsaldo."
        ),
        "path_to_final": path_to_final,
        "total_twisted_wins": stats["total_twisted_wins"],
        "total_twisted_goals_for": stats["total_twisted_goals_for"],
        "total_twisted_goals_against": stats["total_twisted_goals_against"],
    }
