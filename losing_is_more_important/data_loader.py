"""Data loading and team name normalization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from losing_is_more_important.config import AppConfig, load_config
from losing_is_more_important.scorito_models import MatchRecord


class DataLoaderError(Exception):
    """Error loading input data."""


def normalize_team_name(name: str, config: AppConfig | None = None) -> str:
    """Normalize a team name to FIFA ranking convention."""
    cfg = config or load_config()
    stripped = name.strip()
    return cfg.team_normalization.aliases.get(stripped, stripped)


def load_matches_csv(path: Path) -> pd.DataFrame:
    """
    Load matches from CSV.

    Expected columns: match_id, home_team, away_team, group (optional), stage (optional)
    """
    if not path.exists():
        raise DataLoaderError(f"Wedstrijdbestand niet gevonden: {path}")

    df = pd.read_csv(path)
    required = {"home_team", "away_team"}
    missing = required - set(df.columns)
    if missing:
        raise DataLoaderError(f"Ontbrekende kolommen in {path}: {missing}")

    if "match_id" not in df.columns:
        df["match_id"] = df.apply(
            lambda r: f"{r['home_team']}-{r['away_team']}",
            axis=1,
        )

    # Check duplicates
    dupes = df[df.duplicated(subset=["match_id"], keep=False)]
    if not dupes.empty:
        raise DataLoaderError(
            f"Dubbele wedstrijden gevonden: {dupes['match_id'].tolist()}",
        )

    return df


def matches_from_scorito(records: list[MatchRecord], config: AppConfig | None = None) -> pd.DataFrame:
    """Convert Scorito MatchRecords to a DataFrame."""
    cfg = config or load_config()
    rows = []
    for record in records:
        rows.append(
            {
                "match_id": record.match_id,
                "home_team": normalize_team_name(record.home_team, cfg),
                "away_team": normalize_team_name(record.away_team, cfg),
                "group": record.group,
                "stage": record.stage,
                "match_date": record.match_date,
            },
        )

    if not rows:
        raise DataLoaderError("Geen wedstrijden om te verwerken.")

    df = pd.DataFrame(rows)
    dupes = df[df.duplicated(subset=["match_id"], keep=False)]
    if not dupes.empty:
        raise DataLoaderError(
            f"Dubbele wedstrijden in Scorito-data: {dupes['match_id'].tolist()}",
        )

    return df


def load_fifa_rankings(path: Path) -> pd.DataFrame:
    """
    Load FIFA rankings CSV.

    Expected columns: country, rank, points
    """
    if not path.exists():
        raise DataLoaderError(f"FIFA-rankingbestand niet gevonden: {path}")

    df = pd.read_csv(path)
    required = {"country", "points"}
    missing = required - set(df.columns)
    if missing:
        raise DataLoaderError(f"Ontbrekende kolommen in FIFA-ranking: {missing}")

    if "rank" not in df.columns:
        df["rank"] = df["points"].rank(ascending=False, method="min").astype(int)

    return df


def load_players_csv(path: Path) -> pd.DataFrame:
    """
    Load players CSV for topscorer selection.

    Expected columns: player, country, position, club, expected_minutes,
    expected_goals, is_penalty_taker
    """
    if not path.exists():
        raise DataLoaderError(f"Spelersbestand niet gevonden: {path}")

    df = pd.read_csv(path)
    required = {"player", "country", "expected_goals", "expected_minutes"}
    missing = required - set(df.columns)
    if missing:
        raise DataLoaderError(f"Ontbrekende kolommen in spelersbestand: {missing}")

    defaults = {
        "position": "MF",
        "club": "",
        "is_penalty_taker": False,
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default

    return df


def scorito_players_to_dataframe(players: list[dict]) -> pd.DataFrame:
    """Convert Scorito player JSON to DataFrame."""
    if not players:
        return pd.DataFrame()

    # Already normalized by ScoritoClient (football API)
    if "player" in players[0]:
        return pd.DataFrame(players)

    rows = []
    for p in players:
        rows.append(
            {
                "player": p.get("name") or p.get("player") or "",
                "country": p.get("country") or p.get("team") or "",
                "position": p.get("position") or "MF",
                "club": p.get("club") or "",
                "expected_minutes": float(p.get("expected_minutes", 0)),
                "expected_goals": float(p.get("expected_goals", 0)),
                "is_penalty_taker": bool(p.get("is_penalty_taker", False)),
            },
        )

    return pd.DataFrame(rows)
