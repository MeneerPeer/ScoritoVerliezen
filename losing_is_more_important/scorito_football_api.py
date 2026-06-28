"""Scorito footballGeneric API — teams, matches, players."""

from __future__ import annotations

from typing import Any

from losing_is_more_important.scorito_exceptions import ScoritoError
from losing_is_more_important.scorito_models import MatchRecord

# Scorito Position enum (bit flags)
POSITION_MAP: dict[int, str] = {
    1: "GK",
    2: "DF",
    4: "MF",
    8: "FW",
}


def parse_scorito_envelope(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse standard Scorito JSON envelope {ResultCode, Content}."""
    if data.get("ResultCode") != 0:
        message = data.get("ErrorMessage") or "Onbekende Scorito API-fout"
        raise ScoritoError(f"Scorito API: {message}")
    content = data.get("Content")
    if not isinstance(content, list):
        return []
    return [item for item in content if isinstance(item, dict)]


def build_team_lookup(teams: list[dict[str, Any]]) -> dict[int, str]:
    """Map Scorito team Id → Name."""
    lookup: dict[int, str] = {}
    for team in teams:
        team_id = team.get("Id")
        name = team.get("Name")
        if team_id and name and team.get("TeamType") == 1:
            lookup[int(team_id)] = str(name).strip()
    return lookup


def group_id_to_letter(group_id: int) -> str:
    """Map Scorito GroupId (1-based) to letter A, B, C, …"""
    index = int(group_id) - 1
    if index < 0 or index > 25:
        return str(group_id)
    return chr(ord("A") + index)


def parse_group_assignments_from_rankings(
    rankings: list[dict[str, Any]],
) -> dict[int, str]:
    """
    Build team → group letter mapping from eventrankings API.

    See: footballGeneric/v2.0/eventrankings/{event_id}
    GroupId 1 = A, 2 = B, … 12 = L.
    """
    assignment: dict[int, str] = {}
    for group in rankings:
        group_id = group.get("GroupId")
        if not group_id:
            continue
        letter = group_id_to_letter(int(group_id))
        for entry in group.get("RankEntries") or []:
            team_id = entry.get("TeamId")
            if team_id:
                assignment[int(team_id)] = letter
    return assignment


def infer_group_assignments(matches: list[dict[str, Any]]) -> dict[int, str]:
    """
    Infer group letters from match graph via union-find (fallback).

    Prefer parse_group_assignments_from_rankings when eventrankings available.
    """
    parent: dict[int, int] = {}

    def find(team_id: int) -> int:
        parent.setdefault(team_id, team_id)
        if parent[team_id] != team_id:
            parent[team_id] = find(parent[team_id])
        return parent[team_id]

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for match in matches:
        home_id = match.get("HomeTeamId")
        away_id = match.get("AwayTeamId")
        if home_id and away_id:
            union(int(home_id), int(away_id))

    components: dict[int, set[int]] = {}
    for match in matches:
        for team_id in (match.get("HomeTeamId"), match.get("AwayTeamId")):
            if team_id:
                root = find(int(team_id))
                components.setdefault(root, set()).add(int(team_id))

    # Deterministic group letters A, B, C, ...
    sorted_groups = sorted(components.values(), key=lambda g: min(g))
    group_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assignment: dict[int, str] = {}
    for idx, team_ids in enumerate(sorted_groups):
        letter = group_letters[idx] if idx < len(group_letters) else str(idx)
        for team_id in team_ids:
            assignment[team_id] = letter
    return assignment


def matches_to_records(
    matches: list[dict[str, Any]],
    team_lookup: dict[int, str],
    group_by_team: dict[int, str],
) -> list[MatchRecord]:
    """Convert footballGeneric match objects to MatchRecords."""
    records: list[MatchRecord] = []
    for item in matches:
        home_id = item.get("HomeTeamId")
        away_id = item.get("AwayTeamId")
        if not home_id or not away_id:
            continue

        home_name = team_lookup.get(int(home_id))
        away_name = team_lookup.get(int(away_id))
        if not home_name or not away_name:
            continue

        match_id = item.get("MatchId", f"{home_id}-{away_id}")
        group = group_by_team.get(int(home_id)) or group_by_team.get(int(away_id))
        event_round = item.get("EventRoundId")
        match_date = item.get("MatchDate")

        records.append(
            MatchRecord(
                match_id=str(match_id),
                home_team=home_name,
                away_team=away_name,
                group=group,
                stage=f"Round-{event_round}" if event_round else "Group",
                match_date=str(match_date) if match_date else None,
                raw=item,
            ),
        )
    return records


def map_position(position_code: int) -> str:
    """Map Scorito position code to label."""
    if position_code in POSITION_MAP:
        return POSITION_MAP[position_code]
    # Combined flags — pick highest attacking role present
    for code in (8, 4, 2, 1):
        if position_code & code:
            return POSITION_MAP[code]
    return "MF"


def player_display_name(player: dict[str, Any]) -> str:
    """Build display name from Scorito player object."""
    short = player.get("ShortName")
    if short:
        return str(short).strip()
    parts = [player.get("FirstName"), player.get("InfixLastName"), player.get("LastName")]
    return " ".join(str(p).strip() for p in parts if p)


def players_to_dataframe_rows(
    players: list[dict[str, Any]],
    team_lookup: dict[int, str],
) -> list[dict[str, Any]]:
    """Convert Scorito player API objects to internal player rows."""
    rows: list[dict[str, Any]] = []
    for player in players:
        if not player.get("IsActive", True):
            continue
        team_id = player.get("TeamId")
        country = team_lookup.get(int(team_id), "") if team_id else ""
        caps = max(int(player.get("CareerCaps") or 0), 1)
        goals = float(player.get("CareerGoals") or 0)
        # Rough proxy: career rate scaled to ~7 group-stage matches
        expected_goals = round((goals / caps) * 7, 3)
        expected_minutes = 630.0 if player.get("IsActive") else 0.0

        rows.append(
            {
                "player": player_display_name(player),
                "country": country,
                "position": map_position(int(player.get("Position") or 4)),
                "club": str(player.get("ClubName") or ""),
                "expected_minutes": expected_minutes,
                "expected_goals": expected_goals,
                "is_penalty_taker": False,
            },
        )
    return rows


def lineup_players_to_dataframe_rows(
    lineup: list[dict[str, Any]],
    players_by_id: dict[int, dict[str, Any]],
    team_lookup: dict[int, str],
    qualified_team_ids: set[int],
) -> list[dict[str, Any]]:
    """
    Build player rows from latestplayerlineup + player API.

    Only includes players from qualified teams with LineUpStatus >= 1.
    Deduplicates by PlayerId, keeping the most recent lineup entry.
    """
    latest_by_player: dict[int, dict[str, Any]] = {}
    for entry in lineup:
        team_id = entry.get("TeamId")
        player_id = entry.get("PlayerId")
        if not team_id or not player_id:
            continue
        if int(team_id) not in qualified_team_ids:
            continue
        if int(entry.get("LineUpStatus") or 0) < 1:
            continue

        player_id = int(player_id)
        existing = latest_by_player.get(player_id)
        if existing is None or str(entry.get("MatchDate") or "") >= str(
            existing.get("MatchDate") or "",
        ):
            latest_by_player[player_id] = entry

    players: list[dict[str, Any]] = []
    for player_id, entry in latest_by_player.items():
        player = players_by_id.get(player_id)
        if not player:
            continue
        if not player.get("IsActive", True):
            continue
        team_id = int(entry["TeamId"])
        country = team_lookup.get(team_id, "")
        if not country:
            continue
        lineup_status = int(entry.get("LineUpStatus") or 0)
        if lineup_status >= 2:
            expected_minutes = 630.0
        elif lineup_status == 1:
            expected_minutes = 360.0
        else:
            continue
        caps = max(int(player.get("CareerCaps") or 0), 1)
        goals = float(player.get("CareerGoals") or 0)
        expected_goals = round((goals / caps) * 7, 3)

        players.append(
            {
                "player": player_display_name(player),
                "country": country,
                "position": map_position(int(player.get("Position") or 4)),
                "club": str(player.get("ClubName") or ""),
                "expected_minutes": expected_minutes,
                "expected_goals": expected_goals,
                "is_penalty_taker": False,
            },
        )
    return players


def qualified_team_ids_from_matches(matches: list[dict[str, Any]]) -> set[int]:
    """Extract unique team IDs from footballGeneric match objects."""
    team_ids: set[int] = set()
    for match in matches:
        for key in ("HomeTeamId", "AwayTeamId"):
            team_id = match.get(key)
            if team_id:
                team_ids.add(int(team_id))
    return team_ids


def qualified_countries_from_team_ids(
    team_ids: set[int],
    team_lookup: dict[int, str],
) -> set[str]:
    """Map qualified team IDs to country names."""
    return {team_lookup[team_id] for team_id in team_ids if team_id in team_lookup}
