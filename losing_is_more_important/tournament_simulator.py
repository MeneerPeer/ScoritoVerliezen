"""Tournament simulation based on twisted predictions."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from losing_is_more_important.config import AppConfig, load_config
from losing_is_more_important.fifa_strength import compute_lambdas
from losing_is_more_important.losing_twist import apply_twist, twist_winner
from losing_is_more_important.poisson_model import predict_score
from losing_is_more_important.predictor import MatchPrediction


@dataclass
class TeamStanding:
    """Group stage standing for a team."""

    team: str
    group: str
    played: int = 0
    won: int = 0
    drawn: int = 0
    lost: int = 0
    goals_for: int = 0
    goals_against: int = 0
    points: int = 0

    @property
    def goal_difference(self) -> int:
        return self.goals_for - self.goals_against


@dataclass
class KnockoutMatch:
    """A knockout stage match."""

    stage: str
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    winner: str


@dataclass
class TournamentResult:
    """Full tournament simulation result."""

    group_standings: dict[str, list[TeamStanding]]
    knockout_matches: list[KnockoutMatch] = field(default_factory=list)
    champion: str = ""
    champion_path: list[str] = field(default_factory=list)


def _update_standing(
    standing: TeamStanding,
    goals_for: int,
    goals_against: int,
) -> None:
    """Update standing after a match."""
    standing.played += 1
    standing.goals_for += goals_for
    standing.goals_against += goals_against

    if goals_for > goals_against:
        standing.won += 1
        standing.points += 3
    elif goals_for < goals_against:
        standing.lost += 1
    else:
        standing.drawn += 1
        standing.points += 1


def _sort_standings(standings: list[TeamStanding]) -> list[TeamStanding]:
    """Sort standings by points, goal difference, goals for."""
    return sorted(
        standings,
        key=lambda s: (s.points, s.goal_difference, s.goals_for),
        reverse=True,
    )


def simulate_group_stage(
    predictions: list[MatchPrediction],
    config: AppConfig | None = None,
) -> dict[str, list[TeamStanding]]:
    """
    Simulate group stage using twisted predictions.

    Groups A-L based on prediction group field or inferred from match data.
    """
    cfg = config or load_config()
    groups: dict[str, dict[str, TeamStanding]] = {
        g: {} for g in cfg.tournament.groups
    }

    for pred in predictions:
        group_key = pred.group
        if not group_key:
            continue

        # Normalize group letter
        group_key = group_key.strip().upper()
        if group_key.startswith("GROUP "):
            group_key = group_key.replace("GROUP ", "")
        if group_key not in groups:
            groups[group_key] = {}

        group = groups[group_key]

        for team in (pred.home_team, pred.away_team):
            if team not in group:
                group[team] = TeamStanding(team=team, group=group_key)

        home_standing = group[pred.home_team]
        away_standing = group[pred.away_team]

        _update_standing(
            home_standing,
            pred.twisted_home_goals,
            pred.twisted_away_goals,
        )
        _update_standing(
            away_standing,
            pred.twisted_away_goals,
            pred.twisted_home_goals,
        )

    result: dict[str, list[TeamStanding]] = {}
    for group_key, teams in groups.items():
        if teams:
            result[group_key] = _sort_standings(list(teams.values()))

    return result


def _simulate_knockout_match(
    home_team: str,
    away_team: str,
    stage: str,
    rankings: pd.DataFrame,
    config: AppConfig,
) -> KnockoutMatch:
    """Simulate a single knockout match with Poisson + twist."""
    home_lambda, away_lambda = compute_lambdas(home_team, away_team, rankings, config)
    model = predict_score(home_lambda, away_lambda, config)
    twisted = apply_twist(model.home_goals, model.away_goals)

    winner = twist_winner(
        twisted.home_goals,
        twisted.away_goals,
        home_team,
        away_team,
    )

    return KnockoutMatch(
        stage=stage,
        home_team=home_team,
        away_team=away_team,
        home_goals=twisted.home_goals,
        away_goals=twisted.away_goals,
        winner=winner,
    )


def _advance_teams(group_standings: dict[str, list[TeamStanding]], config: AppConfig) -> list[str]:
    """Get teams advancing from group stage (top N per group)."""
    advance = config.tournament.advance_per_group
    teams: list[str] = []
    for group_key in sorted(group_standings.keys()):
        standings = group_standings[group_key]
        for standing in standings[:advance]:
            teams.append(standing.team)
    return teams


def simulate_knockout(
    advancing_teams: list[str],
    rankings: pd.DataFrame,
    config: AppConfig | None = None,
) -> tuple[list[KnockoutMatch], str, list[str]]:
    """
    Simulate knockout bracket from advancing teams.

    Uses standard bracket pairing: 1v2, 3v4, etc. per round.
    Returns knockout matches, champion, and champion's path.
    """
    cfg = config or load_config()
    stages = cfg.tournament.knockout_stages
    matches: list[KnockoutMatch] = []

    if len(advancing_teams) < 2:
        if advancing_teams:
            return matches, advancing_teams[0], [advancing_teams[0]]
        return matches, "", []

    current = list(advancing_teams)
    champion_path: list[str] = []

    for stage in stages:
        if len(current) <= 1:
            break

        next_round: list[str] = []
        for i in range(0, len(current) - 1, 2):
            home = current[i]
            away = current[i + 1]
            match = _simulate_knockout_match(home, away, stage, rankings, cfg)
            matches.append(match)
            next_round.append(match.winner)

        # Handle bye if odd number
        if len(current) % 2 == 1:
            next_round.append(current[-1])

        current = next_round

    champion = current[0] if current else ""

    # Reconstruct champion path
    if champion:
        champion_path = [champion]
        for match in matches:
            if match.winner == champion and match.home_team in champion_path:
                if match.away_team not in champion_path:
                    champion_path.insert(0, match.away_team)
            elif match.winner == champion and match.away_team in champion_path:
                if match.home_team not in champion_path:
                    champion_path.insert(0, match.home_team)

    return matches, champion, champion_path


def simulate_tournament(
    predictions: list[MatchPrediction],
    rankings: pd.DataFrame,
    config: AppConfig | None = None,
) -> TournamentResult:
    """
    Full tournament simulation: groups + knockout.

    Champion emerges from twisted scores only.
    """
    cfg = config or load_config()

    group_standings = simulate_group_stage(predictions, cfg)
    advancing = _advance_teams(group_standings, cfg)

    knockout_matches, champion, champion_path = simulate_knockout(
        advancing,
        rankings,
        cfg,
    )

    return TournamentResult(
        group_standings=group_standings,
        knockout_matches=knockout_matches,
        champion=champion,
        champion_path=champion_path,
    )


def compute_champion_stats(
    champion: str,
    predictions: list[MatchPrediction],
    knockout_matches: list[KnockoutMatch],
) -> dict[str, int | str]:
    """Compute champion statistics from twisted results."""
    wins = 0
    goals_for = 0
    goals_against = 0

    for pred in predictions:
        if pred.home_team == champion:
            goals_for += pred.twisted_home_goals
            goals_against += pred.twisted_away_goals
            if pred.twisted_winner == champion:
                wins += 1
        elif pred.away_team == champion:
            goals_for += pred.twisted_away_goals
            goals_against += pred.twisted_home_goals
            if pred.twisted_winner == champion:
                wins += 1

    for match in knockout_matches:
        if match.home_team == champion:
            goals_for += match.home_goals
            goals_against += match.away_goals
            if match.winner == champion:
                wins += 1
        elif match.away_team == champion:
            goals_for += match.away_goals
            goals_against += match.home_goals
            if match.winner == champion:
                wins += 1

    return {
        "total_twisted_wins": wins,
        "total_twisted_goals_for": goals_for,
        "total_twisted_goals_against": goals_against,
    }
