"""Scorito HTTP client — GET-only with JSON/HTML parsing and caching."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from losing_is_more_important.config import AppConfig, EnvSettings, load_config, load_env_settings, resolve_path
from losing_is_more_important.scorito_api_config import (
    get_game_api_bases,
    load_scorito_api_config,
)
from losing_is_more_important.scorito_football_api import (
    build_team_lookup,
    infer_group_assignments,
    lineup_players_to_dataframe_rows,
    matches_to_records,
    parse_group_assignments_from_rankings,
    parse_scorito_envelope,
    players_to_dataframe_rows,
)


from losing_is_more_important.scorito_exceptions import (
    ScoritoAuthError,
    ScoritoEmptyResponseError,
    ScoritoError,
    ScoritoIncompleteDataError,
    ScoritoRateLimitError,
)
from losing_is_more_important.scorito_models import MatchRecord


@dataclass
class CacheEntry:
    """Cached Scorito response."""

    fetched_at: str
    competition_id: str
    source_url: str
    matches: list[dict[str, Any]]


class ScoritoClient:
    """Fetch competition data from Scorito via simple GET requests."""

    LOGIN_PATTERNS = re.compile(
        r"login|sign.?in|inloggen|auth",
        re.IGNORECASE,
    )

    def __init__(
        self,
        config: AppConfig | None = None,
        env: EnvSettings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config or load_config()
        self.env = env or load_env_settings()
        self._api_config: dict[str, Any] | None = None
        self._api_bases: dict[str, str] | None = None
        self._team_lookup: dict[int, str] | None = None
        self._owns_client = client is None
        self.client = client or httpx.Client(
            timeout=self.config.scorito.request_timeout_seconds,
            follow_redirects=True,
        )

    def close(self) -> None:
        """Close the underlying HTTP client if owned."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> ScoritoClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _build_headers(self) -> dict[str, str]:
        """Build request headers including session data from .env."""
        headers = {
            "User-Agent": self.env.scorito_user_agent,
            "Accept": "application/json, text/html, */*",
            "Referer": self.env.scorito_referer,
        }
        if self.env.scorito_cookie:
            headers["Cookie"] = self.env.scorito_cookie
        if self.env.scorito_session_header:
            # Format: "Header-Name: value" or just "value" for Authorization
            if ":" in self.env.scorito_session_header:
                name, value = self.env.scorito_session_header.split(":", 1)
                headers[name.strip()] = value.strip()
            else:
                headers["Authorization"] = self.env.scorito_session_header
        return headers

    def extract_competition_id(self, competition_url: str) -> str:
        """Extract competition ID from a Scorito URL."""
        parsed = urlparse(competition_url)
        path_parts = [p for p in parsed.path.split("/") if p]
        if not path_parts:
            raise ScoritoError(f"Kan competition ID niet bepalen uit URL: {competition_url}")
        # Prefer numeric ID segments
        for part in reversed(path_parts):
            if part.isdigit():
                return part
        # Fallback: last alphanumeric segment
        for part in reversed(path_parts):
            if re.match(r"^[a-zA-Z0-9_-]+$", part):
                return part
        return path_parts[-1]

    def _load_api_config(self) -> dict[str, Any]:
        """Load Scorito platform API config (cached)."""
        if self._api_config is None:
            config_path = resolve_path(self.config.scorito.config_file)
            self._api_config = load_scorito_api_config(config_path)
        return self._api_config

    def _load_api_bases(self) -> dict[str, str]:
        """Resolve API base URLs for configured game type."""
        if self._api_bases is None:
            self._api_bases = get_game_api_bases(
                self._load_api_config(),
                self.config.scorito.game_type,
            )
        return self._api_bases

    def _uses_football_api(self) -> bool:
        """Whether configured to use footballGeneric API."""
        sc = self.config.scorito
        return sc.football_event_id is not None and sc.football_market_phase_id is not None

    def _resolve_endpoint(self, template: str, competition_id: str) -> str:
        """Build full URL from template, API config, and competition ID."""
        api_config = self._load_api_config()
        api_bases = self._load_api_bases()
        sc = self.config.scorito
        placeholders: dict[str, Any] = {**api_config, **api_bases}
        placeholders["competition_id"] = competition_id
        placeholders["football_event_id"] = sc.football_event_id or competition_id
        placeholders["football_market_phase_id"] = sc.football_market_phase_id or competition_id
        placeholders["ftm_game_id"] = sc.ftm_game_id or competition_id
        url = template.format(**placeholders)
        if url.startswith("http"):
            return url
        base = api_bases.get("query_api", self.config.scorito.base_url)
        return f"{base.rstrip('/')}/{url.lstrip('/')}"

    def _match_endpoint_urls(self, competition_id: str) -> list[str]:
        """Collect match endpoint URLs to try, in order."""
        sc = self.config.scorito
        templates = [sc.matches_endpoint, *sc.endpoint_candidates]
        return [self._resolve_endpoint(t, competition_id) for t in templates if t]

    def _build_url(self, endpoint_template: str, competition_id: str) -> str:
        """Build full URL from template and competition ID."""
        if "{" in endpoint_template and "}" in endpoint_template:
            return self._resolve_endpoint(endpoint_template, competition_id)
        endpoint = endpoint_template.format(competition_id=competition_id)
        base = self.config.scorito.base_url.rstrip("/")
        if endpoint.startswith("http"):
            return endpoint
        return f"{base}{endpoint}"

    def _get_with_retries(self, url: str) -> httpx.Response:
        """Perform GET with retry logic and error handling."""
        headers = self._build_headers()
        last_error: Exception | None = None

        for attempt in range(self.config.scorito.max_retries):
            try:
                response = self.client.get(url, headers=headers)

                if response.status_code in (401, 403):
                    raise ScoritoAuthError(
                        f"Scorito weigert toegang ({response.status_code}). "
                        "Controleer SCORITO_COOKIE en SCORITO_SESSION_HEADER in .env."
                    )

                if response.status_code == 429:
                    wait = self.config.scorito.retry_backoff_seconds * (attempt + 1)
                    if attempt < self.config.scorito.max_retries - 1:
                        time.sleep(wait)
                        continue
                    raise ScoritoRateLimitError(
                        "Scorito rate limit bereikt. Probeer later opnieuw."
                    )

                if response.status_code >= 400:
                    raise ScoritoError(
                        f"Scorito request mislukt: HTTP {response.status_code} voor {url}"
                    )

                # Detect redirect to login page
                final_url = str(response.url)
                if self.LOGIN_PATTERNS.search(final_url):
                    raise ScoritoAuthError(
                        f"Redirect naar login gedetecteerd: {final_url}. "
                        "Stel sessie-cookies in via .env."
                    )

                if not response.content:
                    raise ScoritoEmptyResponseError(f"Lege response van {url}")

                return response

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
                if attempt < self.config.scorito.max_retries - 1:
                    time.sleep(self.config.scorito.retry_backoff_seconds * (attempt + 1))
                    continue
                raise ScoritoError(f"Netwerkfout bij {url}: {exc}") from exc

        raise ScoritoError(f"Request mislukt na retries: {last_error}")

    def _get_json(self, url: str) -> dict[str, Any]:
        """GET URL and parse JSON object."""
        response = self._get_with_retries(url)
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise ScoritoEmptyResponseError(f"Ongeldige JSON van {url}: {exc}") from exc
        if not isinstance(data, dict):
            raise ScoritoEmptyResponseError(f"Onverwacht JSON-formaat van {url}")
        return data

    def fetch_teams(self, competition_id: str | None = None) -> dict[int, str]:
        """Fetch Scorito teams for the configured event."""
        comp_id = competition_id or str(self.config.scorito.ftm_game_id or "")
        url = self._resolve_endpoint(self.config.scorito.teams_endpoint, comp_id)
        teams_raw = parse_scorito_envelope(self._get_json(url))
        self._team_lookup = build_team_lookup(teams_raw)
        return self._team_lookup

    def fetch_group_assignments(self, competition_id: str) -> dict[int, str]:
        """Fetch official group letters from eventrankings API."""
        url = self._resolve_endpoint(
            self.config.scorito.group_rankings_endpoint,
            competition_id,
        )
        rankings = parse_scorito_envelope(self._get_json(url))
        assignment = parse_group_assignments_from_rankings(rankings)
        if not assignment:
            raise ScoritoIncompleteDataError(
                f"Geen groepsindeling in eventrankings: {url}",
            )
        return assignment

    def _fetch_football_matches(self, competition_id: str) -> list[MatchRecord]:
        """Fetch matches via footballGeneric API with team name resolution."""
        team_lookup = self._team_lookup or self.fetch_teams(competition_id)
        try:
            group_by_team = self.fetch_group_assignments(competition_id)
        except ScoritoError:
            group_by_team = {}
        matches_url = self._resolve_endpoint(
            self.config.scorito.matches_endpoint,
            competition_id,
        )
        matches_raw = parse_scorito_envelope(self._get_json(matches_url))
        if not matches_raw:
            raise ScoritoIncompleteDataError(f"Geen wedstrijden in {matches_url}")

        if not group_by_team:
            group_by_team = infer_group_assignments(matches_raw)

        records = matches_to_records(matches_raw, team_lookup, group_by_team)
        if not records:
            raise ScoritoIncompleteDataError(
                "Wedstrijden gevonden maar teamnamen konden niet worden gekoppeld.",
            )
        return records

    def fetch_market_phase_matches(
        self,
        market_phase_id: int,
        competition_id: str | None = None,
        *,
        stage_label: str | None = None,
    ) -> list[MatchRecord]:
        """Fetch matches for a specific market phase (e.g. Round of 32)."""
        comp_id = competition_id or self._cache_key(str(self.config.scorito.ftm_game_id or ""))
        team_lookup = self._team_lookup or self.fetch_teams(comp_id)

        placeholders = {
            **self._load_api_config(),
            **self._load_api_bases(),
            "competition_id": comp_id,
            "football_event_id": self.config.scorito.football_event_id or comp_id,
            "football_market_phase_id": market_phase_id,
            "ftm_game_id": self.config.scorito.ftm_game_id or comp_id,
        }
        url = self.config.scorito.matches_endpoint.format(**placeholders)
        matches_raw = parse_scorito_envelope(self._get_json(url))
        if not matches_raw:
            raise ScoritoIncompleteDataError(f"Geen wedstrijden in {url}")

        label = stage_label or f"marketphase-{market_phase_id}"
        records = matches_to_records(matches_raw, team_lookup, {})
        for record in records:
            record.stage = label
            record.group = None
        return records

    def fetch_latest_player_lineup(self) -> list[dict[str, Any]]:
        """Fetch latest player lineup from footballGeneric API."""
        comp_id = str(self.config.scorito.ftm_game_id or "")
        url = self._resolve_endpoint(
            self.config.scorito.latest_player_lineup_endpoint,
            comp_id,
        )
        return parse_scorito_envelope(self._get_json(url))

    def fetch_raw_players(self, competition_url: str) -> list[dict[str, Any]]:
        """Fetch raw player objects from Scorito player API."""
        competition_id = self._cache_key(competition_url)
        url = self._resolve_endpoint(
            self.config.scorito.players_endpoint,
            competition_id,
        )
        try:
            data = self._get_json(url)
        except ScoritoError:
            return []
        return parse_scorito_envelope(data)

    def fetch_lineup_players(
        self,
        competition_url: str,
        qualified_team_ids: set[int],
    ) -> list[dict[str, Any]]:
        """Fetch players from latest lineup, filtered to qualified teams."""
        competition_id = self._cache_key(competition_url)
        team_lookup = self._team_lookup or self.fetch_teams(competition_id)
        lineup = self.fetch_latest_player_lineup()
        raw_players = self.fetch_raw_players(competition_url)
        players_by_id = {
            int(player["PlayerId"]): player
            for player in raw_players
            if player.get("PlayerId") is not None
        }
        return lineup_players_to_dataframe_rows(
            lineup,
            players_by_id,
            team_lookup,
            qualified_team_ids,
        )

    def fetch_all_event_matches(self, competition_url: str) -> list[MatchRecord]:
        """
        Fetch complete event schedule including knock-out (matches/event/{id}).

        Poule-voorspellingen gebruiken fetch_matches() → marketphase/458 (72 wedstrijden).
        """
        competition_id = self._cache_key(competition_url)
        team_lookup = self._team_lookup or self.fetch_teams(competition_id)
        try:
            group_by_team = self.fetch_group_assignments(competition_id)
        except ScoritoError:
            group_by_team = {}

        url = self._resolve_endpoint(
            self.config.scorito.all_matches_endpoint,
            competition_id,
        )
        matches_raw = parse_scorito_envelope(self._get_json(url))
        if not group_by_team:
            group_by_team = infer_group_assignments(matches_raw)
        return matches_to_records(matches_raw, team_lookup, group_by_team)

    def _cache_key(self, competition_url: str) -> str:
        """Cache key — prefer ftm_game_id for football API."""
        if self.config.scorito.ftm_game_id:
            return str(self.config.scorito.ftm_game_id)
        return self.extract_competition_id(competition_url)

    def _cache_path(self) -> Path:
        return resolve_path(self.config.scorito.cache_file)

    def _load_cache(self, competition_id: str) -> list[MatchRecord] | None:
        """Load cached matches if still valid."""
        cache_path = self._cache_path()
        if not cache_path.exists():
            return None

        try:
            with cache_path.open(encoding="utf-8") as handle:
                data = json.load(handle)
        except (json.JSONDecodeError, OSError):
            return None

        if data.get("competition_id") != competition_id:
            return None

        fetched_at = datetime.fromisoformat(data["fetched_at"])
        age_hours = (datetime.now(timezone.utc) - fetched_at).total_seconds() / 3600
        if age_hours > self.config.scorito.cache_ttl_hours:
            return None

        return [MatchRecord(**m) for m in data.get("matches", [])]

    def _save_cache(
        self,
        competition_id: str,
        source_url: str,
        matches: list[MatchRecord],
    ) -> None:
        """Persist matches to cache file."""
        cache_path = self._cache_path()
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        entry = {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "competition_id": competition_id,
            "source_url": source_url,
            "matches": [
                {
                    "match_id": m.match_id,
                    "home_team": m.home_team,
                    "away_team": m.away_team,
                    "group": m.group,
                    "stage": m.stage,
                    "match_date": m.match_date,
                    "raw": m.raw,
                }
                for m in matches
            ],
        }
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(entry, handle, indent=2, ensure_ascii=False)

    @staticmethod
    def _get_nested(data: dict[str, Any], path: str) -> Any:
        """Retrieve nested value using dot notation."""
        current: Any = data
        for key in path.split("."):
            if not isinstance(current, dict):
                return None
            current = current.get(key)
        return current

    def _extract_field(self, item: dict[str, Any], field_name: str) -> Any:
        """Extract a field using configured aliases."""
        mapping = self.config.scorito.json_field_mapping
        keys = mapping.get(field_name, [field_name])
        for key in keys:
            if key in item:
                value = item[key]
                return self._coerce_field_value(value)
            if "." in key:
                value = self._get_nested(item, key)
                if value is not None:
                    return self._coerce_field_value(value)
        return None

    @staticmethod
    def _coerce_field_value(value: Any) -> Any:
        """Coerce nested objects (e.g. team country) to display string."""
        if isinstance(value, dict):
            for nested_key in ("name", "displayName", "countryName", "label", "title"):
                if nested_key in value and value[nested_key]:
                    return value[nested_key]
        return value

    def _parse_json_matches(self, data: Any) -> list[dict[str, Any]]:
        """Extract match list from JSON response."""
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]

        if not isinstance(data, dict):
            return []

        for path in self.config.scorito.json_match_paths:
            candidate = self._get_nested(data, path) if "." in path else data.get(path)
            if isinstance(candidate, list) and candidate:
                return [item for item in candidate if isinstance(item, dict)]

        # Single match wrapped
        if self._extract_field(data, "home_team") and self._extract_field(data, "away_team"):
            return [data]

        return []

    def _normalize_json_match(self, item: dict[str, Any]) -> MatchRecord | None:
        """Convert a JSON match object to MatchRecord."""
        home = self._extract_field(item, "home_team")
        away = self._extract_field(item, "away_team")
        if not home or not away:
            return None

        match_id = self._extract_field(item, "match_id")
        if not match_id:
            match_id = f"{home}-{away}"

        group = self._extract_field(item, "group")
        stage = self._extract_field(item, "stage")

        return MatchRecord(
            match_id=str(match_id),
            home_team=str(home).strip(),
            away_team=str(away).strip(),
            group=str(group).strip() if group else None,
            stage=str(stage).strip() if stage else None,
            raw=item,
        )

    def _parse_html_matches(self, html: str) -> list[MatchRecord]:
        """Parse matches from HTML as fallback."""
        selectors = self.config.scorito.html_selectors
        soup = BeautifulSoup(html, "html.parser")
        containers = soup.select(selectors.get("match_container", "div.match"))

        matches: list[MatchRecord] = []
        for idx, container in enumerate(containers):
            home_el = container.select_one(selectors.get("home_team", ".home-team"))
            away_el = container.select_one(selectors.get("away_team", ".away-team"))
            if not home_el or not away_el:
                continue

            home = home_el.get_text(strip=True)
            away = away_el.get_text(strip=True)
            if not home or not away:
                continue

            match_id_el = container.select_one(selectors.get("match_id", "[data-match-id]"))
            match_id = (
                match_id_el.get("data-match-id", f"html-{idx}")
                if match_id_el
                else f"html-{idx}"
            )

            group_el = container.select_one(".group, [data-group]")
            group = group_el.get_text(strip=True) if group_el else None

            matches.append(
                MatchRecord(
                    match_id=str(match_id),
                    home_team=home,
                    away_team=away,
                    group=group,
                    stage=None,
                    raw={"source": "html"},
                ),
            )

        return matches

    def fetch_matches(
        self,
        competition_url: str,
        *,
        use_cache: bool = True,
        force_refresh: bool = False,
    ) -> list[MatchRecord]:
        """
        Fetch all matches for a Scorito competition.

        Tries JSON first, falls back to HTML parsing.
        """
        competition_id = self._cache_key(competition_url)

        if use_cache and not force_refresh:
            cached = self._load_cache(competition_id)
            if cached is not None:
                return cached

        if self._uses_football_api():
            matches = self._fetch_football_matches(competition_id)
            source = self._resolve_endpoint(
                self.config.scorito.matches_endpoint,
                competition_id,
            )
            self._save_cache(competition_id, source, matches)
            return matches

        urls = self._match_endpoint_urls(competition_id)
        if not urls:
            raise ScoritoError("Geen matches_endpoint geconfigureerd in config.yaml")

        last_error: Exception | None = None
        for url in urls:
            try:
                matches = self._fetch_matches_from_url(url)
                if matches:
                    self._save_cache(competition_id, url, matches)
                    return matches
            except (ScoritoAuthError, ScoritoRateLimitError):
                raise
            except ScoritoIncompleteDataError as exc:
                last_error = exc
                continue
            except ScoritoError as exc:
                last_error = exc
                continue

        raise ScoritoIncompleteDataError(
            "Geen wedstrijden gevonden via Scorito API. "
            f"Geprobeerde URLs: {urls}. "
            "Controleer matches_endpoint in config.yaml (DevTools → Network). "
            f"Laatste fout: {last_error}",
        )

    def _fetch_matches_from_url(self, url: str) -> list[MatchRecord]:
        """Fetch and parse matches from a single URL."""
        response = self._get_with_retries(url)

        matches: list[MatchRecord] = []
        content_type = response.headers.get("content-type", "")

        if "json" in content_type or response.text.strip().startswith(("{", "[")):
            try:
                data = response.json()
            except json.JSONDecodeError as exc:
                raise ScoritoEmptyResponseError(
                    f"Ongeldige JSON van Scorito: {exc}",
                ) from exc

            raw_matches = self._parse_json_matches(data)
            for item in raw_matches:
                record = self._normalize_json_match(item)
                if record:
                    matches.append(record)
        else:
            matches = self._parse_html_matches(response.text)

        if not matches:
            raise ScoritoIncompleteDataError(f"Geen wedstrijden in response van {url}")

        incomplete = [
            m.match_id
            for m in matches
            if not m.home_team or not m.away_team
        ]
        if incomplete:
            raise ScoritoIncompleteDataError(
                f"Incomplete wedstrijddata voor: {', '.join(incomplete)}",
            )

        return matches

    def fetch_players(self, competition_url: str) -> list[dict[str, Any]]:
        """Fetch player options from Scorito if available."""
        competition_id = self._cache_key(competition_url)
        url = self._resolve_endpoint(
            self.config.scorito.players_endpoint,
            competition_id,
        )

        try:
            data = self._get_json(url)
        except ScoritoError:
            return []

        if self._uses_football_api():
            team_lookup = self._team_lookup or self.fetch_teams(competition_id)
            players_raw = parse_scorito_envelope(data)
            return players_to_dataframe_rows(players_raw, team_lookup)

        if isinstance(data, list):
            return data
        for key in ("Content", "players", "topscorers", "data", "results", "items"):
            if key in data and isinstance(data[key], list):
                return data[key]
        return []

    def get_resolved_api_bases(self) -> dict[str, str]:
        """Return resolved API base URLs for the configured game type."""
        return dict(self._load_api_bases())
