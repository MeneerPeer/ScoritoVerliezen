"""Datetime formatting helpers."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

NL_TZ = ZoneInfo("Europe/Amsterdam")


def parse_scorito_match_datetime(
    match_date: str | None,
    source_tz: str = "UTC",
) -> datetime | None:
    """
    Parse Scorito MatchDate to timezone-aware datetime.

    Scorito returns ISO strings without offset, e.g. 2026-06-11T19:00:00.
    """
    if not match_date or not str(match_date).strip():
        return None

    text = str(match_date).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(source_tz))
    return dt


def format_match_datetime_nl(
    match_date: str | None,
    source_tz: str = "UTC",
) -> tuple[str, str]:
    """
    Format match datetime for Excel/Scorito invoer.

    Returns (datum, tijd) as dd-mm-yyyy and HH:MM in Nederlandse tijd.
    """
    dt = parse_scorito_match_datetime(match_date, source_tz)
    if dt is None:
        return "", ""

    nl = dt.astimezone(NL_TZ)
    return nl.strftime("%d-%m-%Y"), nl.strftime("%H:%M")
