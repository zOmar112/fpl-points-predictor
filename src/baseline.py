"""5-match rolling average baseline and walk-forward evaluation by season."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Allow running directly as `python src/baseline.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import FEATURE_COLUMNS, build_features
from src.load_history import load_history

BUCKET_ORDER = ["0", "1-2", "3-4", "5+"]
POSITION_ORDER = ["GK", "DEF", "MID", "FWD"]

# Baseline uses strictly whitelisted pre-deadline features from FEATURE_COLUMNS.
BASELINE_PRED_COL = "points_roll_5"
ACTIVE_MINUTES_COL = "minutes_roll_5"
assert BASELINE_PRED_COL in FEATURE_COLUMNS and ACTIVE_MINUTES_COL in FEATURE_COLUMNS


def assign_points_bucket(points: pd.Series) -> pd.Series:
    """Bucket actual FPL points into 0 (<=0), 1-2, 3-4, and 5+."""
    conditions = [
        points <= 0,
        (points >= 1) & (points <= 2),
        (points >= 3) & (points <= 4),
        points >= 5,
    ]
    return pd.Series(
        np.select(conditions, BUCKET_ORDER, default="other"),
        index=points.index,
    )


def compute_baseline_predictions(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Add `baseline_pred` = player's mean points over last 5 matches (shifted by 1).

    Uses the whitelisted FEATURE_COLUMNS (`points_roll_5`, `minutes_roll_5`) built
    by `src.features.build_features` sorted strictly by kickoff_time (`date`).
    """
    if window != 5:
        raise ValueError("Baseline uses the whitelisted 5-match rolling feature (window=5).")

    feat = build_features(df)
    feat["baseline_pred"] = feat[BASELINE_PRED_COL]
    return feat


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Return sample count, RMSE, and MAE for a slice of predictions."""
    return {
        "n": int(len(y_true)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def evaluate_slice(df: pd.DataFrame, sample: str, label: str) -> list[dict[str, object]]:
    """Compute overall, per-position, and per-bucket metrics for an evaluated DataFrame."""
    rows: list[dict[str, object]] = []

    overall = compute_metrics(df["total_points"], df["baseline_pred"])
    rows.append({"sample": sample, "split": label, "group_type": "overall", "group": "all", **overall})

    for pos in POSITION_ORDER:
        sub = df[df["position"] == pos]
        if not sub.empty:
            m = compute_metrics(sub["total_points"], sub["baseline_pred"])
            rows.append({"sample": sample, "split": label, "group_type": "position", "group": pos, **m})

    buckets = assign_points_bucket(df["total_points"])
    for bucket in BUCKET_ORDER:
        sub = df[buckets == bucket]
        if not sub.empty:
            m = compute_metrics(sub["total_points"], sub["baseline_pred"])
            rows.append({"sample": sample, "split": label, "group_type": "bucket", "group": bucket, **m})

    return rows


def walk_forward_evaluate(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the 5-match rolling baseline on all rows and active rows (past 5-match min > 0)."""
    scored = compute_baseline_predictions(df)
    valid = scored.dropna(subset=["baseline_pred"]).copy()

    seasons = sorted(valid["season"].unique())
    if not seasons:
        raise ValueError("No valid rows with prior match history to evaluate.")

    test_seasons = seasons[1:] if len(seasons) > 1 else seasons
    all_rows: list[dict[str, object]] = []

    samples = [
        ("all_rows", valid),
        ("active_rows", valid[valid[ACTIVE_MINUTES_COL] > 0]),
    ]

    for sample_name, sample_df in samples:
        for test_season in test_seasons:
            season_df = sample_df[sample_df["season"] == test_season]
            if not season_df.empty:
                all_rows.extend(evaluate_slice(season_df, sample=sample_name, label=test_season))

        if len(test_seasons) > 1:
            combined_test = sample_df[sample_df["season"].isin(test_seasons)]
            if not combined_test.empty:
                all_rows.extend(evaluate_slice(combined_test, sample=sample_name, label="ALL_TEST_SEASONS"))

    return pd.DataFrame(all_rows)


def main() -> int:
    try:
        history = load_history()
        results = walk_forward_evaluate(history)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\n5-Match Rolling Baseline (Walk-Forward by Season)")
    print(
        results.to_string(
            index=False,
            formatters={"rmse": "{:.4f}".format, "mae": "{:.4f}".format},
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
