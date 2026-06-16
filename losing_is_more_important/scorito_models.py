"""Shared Scorito data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MatchRecord:
    """Normalized match from Scorito."""

    match_id: str
    home_team: str
    away_team: str
    group: str | None = None
    stage: str | None = None
    match_date: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
