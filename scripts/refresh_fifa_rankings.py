"""Optional script to refresh FIFA rankings from CSV template."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    """
    Refresh FIFA rankings file.

    This script does NOT scrape FIFA at runtime (by design).
    Instead, paste updated rankings into the template or provide a CSV
    with columns: country, rank, points.

    Usage:
        python scripts/refresh_fifa_rankings.py --input new_rankings.csv --output data/fifa_rankings.csv
    """
    parser = argparse.ArgumentParser(description="Refresh FIFA rankings CSV")
    parser.add_argument("--input", required=True, help="Input CSV with country, rank, points")
    parser.add_argument(
        "--output",
        default="data/fifa_rankings.csv",
        help="Output path",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    df = pd.read_csv(input_path)
    required = {"country", "points"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Ontbrekende kolommen: {missing}")

    if "rank" not in df.columns:
        df["rank"] = df["points"].rank(ascending=False, method="min").astype(int)

    df = df.sort_values("rank").reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✓ {len(df)} teams geschreven naar {output_path}")


if __name__ == "__main__":
    main()
