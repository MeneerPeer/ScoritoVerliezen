"""Compare model predictions against actual Scorito match results."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from losing_is_more_important.scorito_models import MatchRecord

# Scorito footballGeneric Match.Status: 2 = afgelopen (empirisch uit API).
SCORITO_MATCH_STATUS_FINISHED = 2


@dataclass(frozen=True)
class MatchEvaluation:
    """Evaluation of one played match."""

    match_id: str
    home_team: str
    away_team: str
    group: str | None
    stage: str | None
    model_home_goals: int
    model_away_goals: int
    twisted_home_goals: int
    twisted_away_goals: int
    actual_home_goals: int
    actual_away_goals: int
    actual_winner: str
    exact_model: bool
    exact_twisted: bool
    model_winner_correct: bool
    twisted_winner_correct: bool
    home_goal_error: float
    away_goal_error: float
    total_goal_error: float


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate evaluation metrics."""

    played: int
    exact_model: int
    exact_twisted: int
    model_winner_all: int
    model_winner_decided: int
    decided: int
    twisted_winner_all: int
    actual_draws: int
    mae_home: float
    mae_away: float
    mae_total: float
    predicted_model_goals: int
    predicted_twisted_goals: int
    actual_goals: int
    matches: list[MatchEvaluation]


def is_match_finished(raw: dict) -> bool:
    """Return True when Scorito marks a match as finished."""
    return raw.get("Status") == SCORITO_MATCH_STATUS_FINISHED


def match_winner(home_goals: int, away_goals: int, home_team: str, away_team: str) -> str:
    """Determine winner label; DRAW when scores are equal."""
    if home_goals > away_goals:
        return home_team
    if away_goals > home_goals:
        return away_team
    return "DRAW"


def played_matches_from_records(records: list[MatchRecord]) -> dict[str, tuple[int, int]]:
    """Map match_id → (home_score, away_score) for finished matches."""
    results: dict[str, tuple[int, int]] = {}
    for record in records:
        if not is_match_finished(record.raw):
            continue
        home_score = record.raw.get("HomeScore")
        away_score = record.raw.get("AwayScore")
        if home_score is None or away_score is None:
            continue
        results[record.match_id] = (int(home_score), int(away_score))
    return results


def evaluate_predictions(
    predictions: pd.DataFrame,
    records: list[MatchRecord],
) -> EvaluationSummary:
    """Join predictions with Scorito results and compute accuracy metrics."""
    actuals = played_matches_from_records(records)
    predictions = predictions.copy()
    predictions["match_id"] = predictions["match_id"].astype(str)
    pred_by_id = predictions.set_index("match_id", drop=False)

    evaluations: list[MatchEvaluation] = []
    for match_id, (actual_home, actual_away) in actuals.items():
        key = str(match_id)
        if key not in pred_by_id.index:
            continue

        row = pred_by_id.loc[key]
        model_home = int(row["model_home_goals"])
        model_away = int(row["model_away_goals"])
        twisted_home = int(row["twisted_home_goals"])
        twisted_away = int(row["twisted_away_goals"])
        home_team = str(row["home_team"])
        away_team = str(row["away_team"])
        group = str(row["group"]) if pd.notna(row.get("group")) and str(row["group"]).strip() else None
        stage = str(row["stage"]) if pd.notna(row.get("stage")) and str(row["stage"]).strip() else None
        actual_winner = match_winner(actual_home, actual_away, home_team, away_team)

        evaluations.append(
            MatchEvaluation(
                match_id=str(match_id),
                home_team=home_team,
                away_team=away_team,
                group=group,
                stage=stage,
                model_home_goals=model_home,
                model_away_goals=model_away,
                twisted_home_goals=twisted_home,
                twisted_away_goals=twisted_away,
                actual_home_goals=actual_home,
                actual_away_goals=actual_away,
                actual_winner=actual_winner,
                exact_model=model_home == actual_home and model_away == actual_away,
                exact_twisted=twisted_home == actual_home and twisted_away == actual_away,
                model_winner_correct=str(row["model_winner"]) == actual_winner,
                twisted_winner_correct=str(row["twisted_winner"]) == actual_winner,
                home_goal_error=abs(model_home - actual_home),
                away_goal_error=abs(model_away - actual_away),
                total_goal_error=abs((model_home + model_away) - (actual_home + actual_away)),
            ),
        )

    evaluations.sort(key=lambda item: item.match_id)
    return _summarize(evaluations)


def _summarize(matches: list[MatchEvaluation]) -> EvaluationSummary:
    """Build aggregate metrics from per-match evaluations."""
    played = len(matches)
    if played == 0:
        return EvaluationSummary(
            played=0,
            exact_model=0,
            exact_twisted=0,
            model_winner_all=0,
            model_winner_decided=0,
            decided=0,
            twisted_winner_all=0,
            actual_draws=0,
            mae_home=0.0,
            mae_away=0.0,
            mae_total=0.0,
            predicted_model_goals=0,
            predicted_twisted_goals=0,
            actual_goals=0,
            matches=[],
        )

    actual_draws = sum(1 for match in matches if match.actual_winner == "DRAW")
    decided = played - actual_draws
    model_winner_decided = sum(
        1 for match in matches if match.actual_winner != "DRAW" and match.model_winner_correct
    )
    predicted_model = sum(match.model_home_goals + match.model_away_goals for match in matches)
    predicted_twisted = sum(
        match.twisted_home_goals + match.twisted_away_goals for match in matches
    )
    actual_total = sum(match.actual_home_goals + match.actual_away_goals for match in matches)

    return EvaluationSummary(
        played=played,
        exact_model=sum(1 for match in matches if match.exact_model),
        exact_twisted=sum(1 for match in matches if match.exact_twisted),
        model_winner_all=sum(1 for match in matches if match.model_winner_correct),
        model_winner_decided=model_winner_decided,
        decided=decided,
        twisted_winner_all=sum(1 for match in matches if match.twisted_winner_correct),
        actual_draws=actual_draws,
        mae_home=round(sum(match.home_goal_error for match in matches) / played, 2),
        mae_away=round(sum(match.away_goal_error for match in matches) / played, 2),
        mae_total=round(sum(match.total_goal_error for match in matches) / played, 2),
        predicted_model_goals=predicted_model,
        predicted_twisted_goals=predicted_twisted,
        actual_goals=actual_total,
        matches=matches,
    )


def _pct(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "—"
    return f"{100 * numerator / denominator:.1f}%"


def format_evaluation_report(summary: EvaluationSummary, *, title: str | None = None) -> str:
    """Render human-readable evaluation output."""
    if summary.played == 0:
        return "Geen gespeelde wedstrijden gevonden om te evalueren."

    heading = title or "Evaluatie"
    model_diff = summary.predicted_model_goals - summary.actual_goals
    twisted_diff = summary.predicted_twisted_goals - summary.actual_goals

    lines = [
        heading,
        f"Gespeeld: {summary.played} wedstrijden",
        "",
        "Doelpunten totaal (gespeelde wedstrijden):",
        f"  Model voorspeld:     {summary.predicted_model_goals}",
        f"  Twisted voorspeld:   {summary.predicted_twisted_goals}",
        f"  Werkelijk gescoord:  {summary.actual_goals}",
        f"  Verschil model:      {model_diff:+d}",
        f"  Verschil twisted:    {twisted_diff:+d}",
        "",
        "Samenvatting (model / Poisson):",
        f"  Exacte uitslag:     {summary.exact_model}/{summary.played} ({_pct(summary.exact_model, summary.played)})",
        f"  Winnaar correct:    {summary.model_winner_all}/{summary.played} ({_pct(summary.model_winner_all, summary.played)})",
        (
            f"  Winnaar (≠ gelijk): {summary.model_winner_decided}/{summary.decided} "
            f"({_pct(summary.model_winner_decided, summary.decided)})"
        ),
        f"  Gelijkspelen:       {summary.actual_draws}/{summary.played} ({_pct(summary.actual_draws, summary.played)})",
        f"  MAE thuis / uit / totaal: {summary.mae_home} / {summary.mae_away} / {summary.mae_total}",
        "",
        "Samenvatting (twisted / Scorito-inzending):",
        f"  Exacte uitslag:     {summary.exact_twisted}/{summary.played} ({_pct(summary.exact_twisted, summary.played)})",
        f"  Winnaar correct:    {summary.twisted_winner_all}/{summary.played} ({_pct(summary.twisted_winner_all, summary.played)})",
        "",
        "Per wedstrijd:",
    ]

    for match in summary.matches:
        model_score = f"{match.model_home_goals}-{match.model_away_goals}"
        actual_score = f"{match.actual_home_goals}-{match.actual_away_goals}"
        winner_mark = "✓" if match.model_winner_correct else "✗"
        exact_mark = " exact" if match.exact_model else ""
        label = match.group or match.stage
        suffix = f" ({label})" if label else ""
        lines.append(
            f"  {match.home_team} - {match.away_team}{suffix}: "
            f"model {model_score} vs {actual_score} ({match.actual_winner}) "
            f"[{winner_mark}{exact_mark}]",
        )

    return "\n".join(lines)
