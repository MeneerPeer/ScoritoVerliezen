"""Tests for Scorito footballGeneric API parsing."""

from __future__ import annotations

from losing_is_more_important.scorito_football_api import (
    build_team_lookup,
    group_id_to_letter,
    infer_group_assignments,
    map_position,
    matches_to_records,
    parse_group_assignments_from_rankings,
    player_display_name,
    players_to_dataframe_rows,
)


RANKINGS_SAMPLE = [
    {
        "GroupId": 1,
        "RankEntries": [
            {"TeamId": 46, "TranslatedName": "Mexico"},
            {"TeamId": 315, "TranslatedName": "South Africa"},
        ],
    },
    {
        "GroupId": 6,
        "RankEntries": [
            {"TeamId": 42, "TranslatedName": "Netherlands"},
            {"TeamId": 48, "TranslatedName": "Japan"},
        ],
    },
]


TEAMS = [
    {"Id": 46, "Name": "Mexico", "TeamType": 1},
    {"Id": 315, "Name": "Zuid-Afrika", "TeamType": 1},
    {"Id": 42, "Name": "Nederland", "TeamType": 1},
    {"Id": 48, "Name": "Japan", "TeamType": 1},
]

MATCHES = [
    # Groep A: teams 1-4
    {"MatchId": 1, "HomeTeamId": 1, "AwayTeamId": 2, "EventRoundId": 5797},
    {"MatchId": 2, "HomeTeamId": 3, "AwayTeamId": 4, "EventRoundId": 5797},
    {"MatchId": 3, "HomeTeamId": 1, "AwayTeamId": 3, "EventRoundId": 5796},
    {"MatchId": 4, "HomeTeamId": 2, "AwayTeamId": 4, "EventRoundId": 5796},
    {"MatchId": 5, "HomeTeamId": 1, "AwayTeamId": 4, "EventRoundId": 5801},
    {"MatchId": 6, "HomeTeamId": 2, "AwayTeamId": 3, "EventRoundId": 5801},
    # Groep B: teams 5-8
    {"MatchId": 7, "HomeTeamId": 5, "AwayTeamId": 6, "EventRoundId": 5797},
    {"MatchId": 8, "HomeTeamId": 7, "AwayTeamId": 8, "EventRoundId": 5797},
    {"MatchId": 9, "HomeTeamId": 5, "AwayTeamId": 7, "EventRoundId": 5796},
    {"MatchId": 10, "HomeTeamId": 6, "AwayTeamId": 8, "EventRoundId": 5796},
    {"MatchId": 11, "HomeTeamId": 5, "AwayTeamId": 8, "EventRoundId": 5801},
    {"MatchId": 12, "HomeTeamId": 6, "AwayTeamId": 7, "EventRoundId": 5801},
]


class TestScoritoFootballApi:
    """footballGeneric response parsing."""

    def test_group_id_to_letter(self) -> None:
        assert group_id_to_letter(1) == "A"
        assert group_id_to_letter(12) == "L"

    def test_parse_group_assignments_from_rankings(self) -> None:
        groups = parse_group_assignments_from_rankings(RANKINGS_SAMPLE)
        assert groups[46] == "A"
        assert groups[315] == "A"
        assert groups[42] == "F"
        assert groups[48] == "F"

    def test_build_team_lookup(self) -> None:
        lookup = build_team_lookup(TEAMS)
        assert lookup[46] == "Mexico"
        assert lookup[42] == "Nederland"

    def test_infer_groups(self) -> None:
        groups = infer_group_assignments(MATCHES)
        assert groups[1] == groups[2] == groups[3] == groups[4]
        assert groups[5] == groups[6] == groups[7] == groups[8]
        assert groups[1] != groups[5]

    def test_matches_to_records(self) -> None:
        lookup = {46: "Mexico", 315: "Zuid-Afrika", 42: "Nederland", 48: "Japan"}
        subset = MATCHES[:2]
        groups = infer_group_assignments(subset)
        records = matches_to_records(
            [{"MatchId": 1, "HomeTeamId": 46, "AwayTeamId": 315, "EventRoundId": 5797}],
            lookup,
            {46: "A", 315: "A"},
        )
        assert len(records) == 1
        assert records[0].home_team == "Mexico"
        assert records[0].group == "A"

    def test_map_position(self) -> None:
        assert map_position(1) == "GK"
        assert map_position(8) == "FW"

    def test_player_display_name(self) -> None:
        name = player_display_name(
            {"ShortName": "K. Mbappé", "FirstName": "Kylian", "LastName": "Mbappé"},
        )
        assert name == "K. Mbappé"

    def test_players_to_rows(self) -> None:
        lookup = build_team_lookup(TEAMS)
        rows = players_to_dataframe_rows(
            [
                {
                    "ShortName": "Test Keeper",
                    "TeamId": 42,
                    "Position": 1,
                    "CareerGoals": 0,
                    "CareerCaps": 50,
                    "IsActive": True,
                    "ClubName": "Ajax",
                },
            ],
            lookup,
        )
        assert rows[0]["country"] == "Nederland"
        assert rows[0]["position"] == "GK"
        assert rows[0]["expected_goals"] == 0.0
