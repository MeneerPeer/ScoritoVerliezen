"""Tests for datetime formatting."""

from __future__ import annotations

from losing_is_more_important.datetime_utils import format_match_datetime_nl


def test_format_match_datetime_nl_utc_to_amsterdam_summer() -> None:
    """UTC summer time converts to CEST (UTC+2)."""
    datum, tijd = format_match_datetime_nl("2026-06-11T19:00:00", "UTC")
    assert datum == "11-06-2026"
    assert tijd == "21:00"


def test_format_match_datetime_nl_empty() -> None:
    datum, tijd = format_match_datetime_nl(None)
    assert datum == ""
    assert tijd == ""
