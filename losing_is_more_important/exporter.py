"""Export predictions to CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from losing_is_more_important.config import AppConfig, OutputConfig, load_config
from losing_is_more_important.datetime_utils import format_match_datetime_nl, parse_scorito_match_datetime
from losing_is_more_important.predictor import MatchPrediction, predictions_to_dataframe


def read_excel_csv(path: Path, config: AppConfig | None = None) -> pd.DataFrame:
    """Read CSV exported for Excel (NL/EU locale)."""
    cfg = config or load_config()
    return pd.read_csv(
        path,
        sep=cfg.output.csv_separator,
        encoding=cfg.output.csv_encoding,
        decimal=cfg.output.csv_decimal,
    )


def write_excel_csv(df: pd.DataFrame, path: Path, output: OutputConfig) -> None:
    """Write CSV optimized for Excel (NL/EU locale)."""
    df.to_csv(
        path,
        index=False,
        sep=output.csv_separator,
        encoding=output.csv_encoding,
        decimal=output.csv_decimal,
    )


def build_scorito_predictions_df(
    predictions: list[MatchPrediction],
    config: AppConfig | None = None,
) -> pd.DataFrame:
    """Build Scorito-friendly predictions sorted by kickoff (NL time)."""
    cfg = config or load_config()
    source_tz = cfg.scorito.match_date_source_timezone
    rows: list[dict[str, str]] = []

    for pred in predictions:
        datum, tijd = format_match_datetime_nl(pred.match_date, source_tz)
        rows.append(
            {
                "groep": pred.group or pred.stage or "",
                "datum": datum,
                "tijd": tijd,
                "home_team": pred.home_team,
                "away_team": pred.away_team,
                "prediction": f"{pred.twisted_home_goals}-{pred.twisted_away_goals}",
                "_sort_dt": parse_scorito_match_datetime(pred.match_date, source_tz),
            },
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by="_sort_dt",
            na_position="last",
            kind="stable",
        ).drop(columns=["_sort_dt"])
    return df


def export_predictions(
    predictions: list[MatchPrediction],
    output_dir: Path,
    config: AppConfig | None = None,
) -> dict[str, Path]:
    """Export all prediction outputs to CSV."""
    cfg = config or load_config()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    df = predictions_to_dataframe(predictions)
    pred_path = output_dir / cfg.output.predictions_file
    write_excel_csv(df, pred_path, cfg.output)
    paths["predictions"] = pred_path

    scorito_df = build_scorito_predictions_df(predictions, cfg)
    scorito_path = output_dir / cfg.output.scorito_predictions_file
    write_excel_csv(scorito_df, scorito_path, cfg.output)
    paths["scorito"] = scorito_path

    return paths


def export_round_of_32_predictions(
    predictions: list[MatchPrediction],
    output_dir: Path,
    config: AppConfig | None = None,
) -> dict[str, Path]:
    """Export Round of 32 prediction outputs to separate CSV files."""
    cfg = config or load_config()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    df = predictions_to_dataframe(predictions)
    if "stage" not in df.columns:
        df["stage"] = [p.stage or "" for p in predictions]
    pred_path = output_dir / cfg.output.round_of_32_predictions_file
    write_excel_csv(df, pred_path, cfg.output)
    paths["predictions"] = pred_path

    scorito_df = build_scorito_predictions_df(predictions, cfg)
    scorito_path = output_dir / cfg.output.round_of_32_scorito_predictions_file
    write_excel_csv(scorito_df, scorito_path, cfg.output)
    paths["scorito"] = scorito_path

    return paths


def export_round_of_32_top_scorers(
    scorers: pd.DataFrame,
    output_dir: Path,
    config: AppConfig | None = None,
) -> Path:
    """Export Round of 32 top scorer predictions."""
    cfg = config or load_config()
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / cfg.output.round_of_32_top_scorers_file
    write_excel_csv(scorers, path, cfg.output)
    return path


def export_champion(
    champion_data: dict,
    output_dir: Path,
    config: AppConfig | None = None,
) -> Path:
    """Export champion prediction."""
    cfg = config or load_config()
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / cfg.output.champion_file
    write_excel_csv(pd.DataFrame([champion_data]), path, cfg.output)
    return path


def export_top_scorers(
    scorers: pd.DataFrame,
    output_dir: Path,
    config: AppConfig | None = None,
) -> Path:
    """Export top scorer predictions."""
    cfg = config or load_config()
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / cfg.output.top_scorers_file
    write_excel_csv(scorers, path, cfg.output)
    return path
