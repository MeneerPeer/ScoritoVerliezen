"""CLI entry point for Verliezen is belangrijker dan winnen."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from losing_is_more_important.champion_selector import select_champion
from losing_is_more_important.config import PROJECT_ROOT, load_config
from losing_is_more_important.data_loader import (
    load_fifa_rankings,
    load_matches_csv,
    load_players_csv,
    matches_from_scorito,
    scorito_players_to_dataframe,
)
from losing_is_more_important.evaluator import evaluate_predictions, format_evaluation_report
from losing_is_more_important.exporter import (
    export_champion,
    export_predictions,
    export_round_of_32_predictions,
    export_round_of_32_top_scorers,
    export_top_scorers,
    read_excel_csv,
)
from losing_is_more_important.predictor import predict_all_matches
from losing_is_more_important.scorito_client import ScoritoClient
from losing_is_more_important.scorito_api_config import (
    GAME_TYPE_REGISTRY,
    fetch_scorito_api_config,
    get_game_api_bases,
    list_game_types,
    load_scorito_api_config,
    save_local_config,
)
from losing_is_more_important.top_scorer_selector import select_round_of_32_top_scorers, select_top_scorers

app = typer.Typer(
    name="losing-is-more-important",
    help="Verliezen is belangrijker dan winnen — WK-voorspellingen voor Scorito",
    no_args_is_help=True,
)


def _run_pipeline(
    matches: pd.DataFrame,
    rankings_path: Path,
    players_path: Path | None,
    output_dir: Path,
    scorito_players: list | None = None,
) -> None:
    """Execute full prediction pipeline."""
    rankings = load_fifa_rankings(rankings_path)
    predictions = predict_all_matches(matches, rankings)

    typer.echo(f"✓ {len(predictions)} wedstrijden voorspeld")

    paths = export_predictions(predictions, output_dir)
    typer.echo(f"✓ Voorspellingen: {paths['predictions']}")
    typer.echo(f"✓ Scorito-formaat: {paths['scorito']}")

    champion = select_champion(predictions, rankings)
    champ_path = export_champion(champion, output_dir)
    typer.echo(f"✓ Kampioen: {champion['champion']} → {champ_path}")

    players_df: pd.DataFrame | None = None
    if scorito_players:
        players_df = scorito_players_to_dataframe(scorito_players)
    elif players_path and players_path.exists():
        players_df = load_players_csv(players_path)

    if players_df is not None and not players_df.empty:
        scorers = select_top_scorers(players_df, predictions, rankings)
        ts_path = export_top_scorers(scorers, output_dir)
        typer.echo(f"✓ Topscorers: {ts_path}")
    else:
        typer.echo("⚠ Geen spelersdata — topscorers overgeslagen")


def _run_round_of_32_pipeline(
    rankings_path: Path,
    output_dir: Path,
    competition_url: str,
) -> None:
    """Execute Round of 32 prediction pipeline."""
    cfg = load_config()
    market_phase_id = cfg.scorito.football_round_of_32_market_phase_id
    if not market_phase_id:
        typer.echo("✗ football_round_of_32_market_phase_id niet geconfigureerd in config.yaml")
        raise typer.Exit(code=1)

    with ScoritoClient() as client:
        team_lookup = client.fetch_teams()
        records = client.fetch_market_phase_matches(
            market_phase_id,
            stage_label=cfg.round_of_32.stage_label,
        )
        qualified_ids = {
            int(record.raw["HomeTeamId"])
            for record in records
            if record.raw and record.raw.get("HomeTeamId")
        } | {
            int(record.raw["AwayTeamId"])
            for record in records
            if record.raw and record.raw.get("AwayTeamId")
        }
        qualified_countries = {
            team_lookup[team_id]
            for team_id in qualified_ids
            if team_id in team_lookup
        }
        lineup_players = client.fetch_lineup_players(competition_url, qualified_ids)

    matches = matches_from_scorito(records)
    rankings = load_fifa_rankings(rankings_path)
    predictions = predict_all_matches(matches, rankings)

    typer.echo(f"✓ {len(predictions)} achtste finales voorspeld")

    paths = export_round_of_32_predictions(predictions, output_dir)
    typer.echo(f"✓ Voorspellingen: {paths['predictions']}")
    typer.echo(f"✓ Scorito-formaat: {paths['scorito']}")

    if lineup_players:
        players_df = scorito_players_to_dataframe(lineup_players)
        scorers = select_round_of_32_top_scorers(
            players_df,
            predictions,
            rankings,
            qualified_countries,
        )
        ts_path = export_round_of_32_top_scorers(scorers, output_dir)
        typer.echo(f"✓ Topscorers ({cfg.round_of_32.top_scorers_count}): {ts_path}")
    else:
        typer.echo("⚠ Geen spelersdata uit latestplayerlineup — topscorers overgeslagen")


@app.command("show-scorito-config")
def show_scorito_config(
    game_type: str = typer.Option(
        "footballTournamentPrediction",
        help="Spelltype (bijv. footballTournamentPrediction voor WK-poule)",
    ),
) -> None:
    """Toon relevante API-bases uit scorito_Config.json."""
    api_config = load_scorito_api_config()
    meta = GAME_TYPE_REGISTRY.get(game_type)
    if not meta:
        typer.echo(f"Onbekend game_type. Kies uit: {', '.join(GAME_TYPE_REGISTRY)}")
        raise typer.Exit(code=1)

    typer.echo(f"Spelltype: {game_type}")
    typer.echo(f"  {meta['description']}")
    typer.echo("")
    for role, api_key in meta.items():
        if role == "description":
            continue
        base = api_config.get(api_key, "—")
        typer.echo(f"  {role:12} ({api_key})")
        typer.echo(f"    → {base}")


@app.command("refresh-scorito-config")
def refresh_scorito_config() -> None:
    """Haal actuele scorito_Config.json op van scorito.com."""
    api_config = fetch_scorito_api_config()
    path = save_local_config(api_config)
    typer.echo(f"✓ Config opgeslagen: {path}")
    typer.echo(f"  footballTournamentPredictionApiQuery → "
               f"{api_config.get('footballTournamentPredictionApiQuery')}")


@app.command("fetch-scorito")
def fetch_scorito(
    competition_url: str = typer.Option(
        "301",
        help="Scorito game ID of poule-URL (default: 301 = WK 2026)",
    ),
    force_refresh: bool = typer.Option(False, help="Cache negeren"),
) -> None:
    """Haal wedstrijden op uit Scorito en sla cache op."""
    with ScoritoClient() as client:
        matches = client.fetch_matches(
            competition_url,
            force_refresh=force_refresh,
        )
        bases = client.get_resolved_api_bases()
        typer.echo(f"✓ API query base: {bases.get('query_api', '—')}")

    typer.echo(f"✓ {len(matches)} wedstrijden opgehaald")
    config = load_config()
    cache = config.scorito.cache_file
    typer.echo(f"✓ Cache: {PROJECT_ROOT / cache}")

    for m in matches[:5]:
        group = f" (groep {m.group})" if m.group else ""
        typer.echo(f"  {m.home_team} - {m.away_team}{group}")
    if len(matches) > 5:
        typer.echo(f"  ... en {len(matches) - 5} meer")


@app.command("predict-from-scorito")
def predict_from_scorito(
    competition_url: str = typer.Option("301", help="Scorito game ID of poule-URL"),
    rankings: Path = typer.Option(..., help="FIFA rankings CSV"),
    players: Optional[Path] = typer.Option(None, help="Spelers CSV"),
    output: Path = typer.Option(Path("output"), help="Output directory"),
    force_refresh: bool = typer.Option(False, help="Cache negeren"),
) -> None:
    """Voorspel wedstrijden op basis van Scorito-data."""
    with ScoritoClient() as client:
        records = client.fetch_matches(competition_url, force_refresh=force_refresh)
        scorito_players = client.fetch_players(competition_url)

    matches = matches_from_scorito(records)
    _run_pipeline(matches, rankings, players, output, scorito_players)


@app.command("predict-round-of-32")
def predict_round_of_32(
    competition_url: str = typer.Option("301", help="Scorito game ID of poule-URL"),
    rankings: Path = typer.Option(..., help="FIFA rankings CSV"),
    output: Path = typer.Option(Path("output"), help="Output directory"),
) -> None:
    """Voorspel achtste finales en selecteer 4 topscorers uit gekwalificeerde landen."""
    _run_round_of_32_pipeline(rankings, output, competition_url)


@app.command("predict")
def predict(
    matches: Path = typer.Option(..., help="Wedstrijden CSV"),
    rankings: Path = typer.Option(..., help="FIFA rankings CSV"),
    players: Optional[Path] = typer.Option(None, help="Spelers CSV"),
    output: Path = typer.Option(Path("output"), help="Output directory"),
) -> None:
    """Voorspel wedstrijden op basis van lokale CSV."""
    df = load_matches_csv(matches)
    _run_pipeline(df, rankings, players, output)


@app.command("evaluate")
def evaluate(
    predictions: Path = typer.Option(
        Path("output/predictions.csv"),
        help="Voorspellingen CSV om te evalueren",
    ),
    competition_url: str = typer.Option(
        "301",
        help="Scorito game ID of poule-URL (default: 301 = WK 2026)",
    ),
    force_refresh: bool = typer.Option(
        False,
        help="Haal actuele uitslagen op (cache negeren)",
    ),
) -> None:
    """Vergelijk poule-voorspellingen met gespeelde Scorito-wedstrijden."""
    _run_evaluation(
        predictions,
        title="Evaluatie poulefase",
        fetch_records=lambda client: client.fetch_matches(
            competition_url,
            force_refresh=force_refresh,
        ),
    )


@app.command("evaluate-round-of-32")
def evaluate_round_of_32(
    predictions: Path = typer.Option(
        Path("output/round_of_32_predictions.csv"),
        help="Achtste finales voorspellingen CSV",
    ),
    force_refresh: bool = typer.Option(
        False,
        help="Haal actuele uitslagen op (cache negeren)",
    ),
) -> None:
    """Vergelijk achtste finales-voorspellingen met gespeelde Scorito-wedstrijden."""
    cfg = load_config()
    market_phase_id = cfg.scorito.football_round_of_32_market_phase_id
    if not market_phase_id:
        typer.echo("✗ football_round_of_32_market_phase_id niet geconfigureerd in config.yaml")
        raise typer.Exit(code=1)

    def fetch_r32(client: ScoritoClient) -> list:
        if force_refresh:
            client._team_lookup = None
        return client.fetch_market_phase_matches(
            market_phase_id,
            stage_label=cfg.round_of_32.stage_label,
        )

    _run_evaluation(
        predictions,
        title="Evaluatie achtste finales",
        fetch_records=fetch_r32,
    )


def _run_evaluation(
    predictions: Path,
    title: str,
    fetch_records,
) -> None:
    """Shared evaluation flow for poule and knock-out."""
    if not predictions.exists():
        typer.echo(f"✗ Bestand niet gevonden: {predictions}")
        raise typer.Exit(code=1)

    with ScoritoClient() as client:
        records = fetch_records(client)

    df = read_excel_csv(predictions)
    summary = evaluate_predictions(df, records)
    typer.echo(format_evaluation_report(summary, title=title))

    if summary.played == 0:
        typer.echo("")
        typer.echo("Tip: wedstrijden nog niet gespeeld, of cache verouderd.")
        raise typer.Exit(code=1)


@app.command("validate")
def validate(
    predictions: Path = typer.Option(..., help="Predictions CSV to validate"),
) -> None:
    """Valideer voorspellingen: geen gelijkspel, geen negatieve scores."""
    df = read_excel_csv(predictions)
    errors: list[str] = []

    for _, row in df.iterrows():
        h = int(row["twisted_home_goals"])
        a = int(row["twisted_away_goals"])
        if h == a:
            errors.append(f"Gelijkspel: {row['home_team']} - {row['away_team']}: {h}-{a}")
        if h < 0 or a < 0:
            errors.append(f"Negatieve score: {row['match_id']}")
        mh = int(row["model_home_goals"])
        ma = int(row["model_away_goals"])
        if mh == ma:
            errors.append(f"Model gelijkspel: {row['match_id']}")

    if errors:
        typer.echo("✗ Validatie mislukt:")
        for e in errors:
            typer.echo(f"  {e}")
        raise typer.Exit(code=1)

    typer.echo(f"✓ {len(df)} voorspellingen valide")


def main() -> None:
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
