"""Evaluate FullPipeline, NoMinutesModel, and Last5Baseline on identical held-out rows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Allow running directly as `python src/evaluate.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline import BUCKET_ORDER, POSITION_ORDER, assign_points_bucket

TEST_SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
MAX_EXPECTED_GAIN_WARN_FRAC = 0.08
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_SEED = 42

PREDICTOR_COLUMNS = {
    "Last5Baseline": "pred_baseline",
    "FullPipeline": "pred_full",
    "NoMinutesModel": "pred_no_minutes",
}


def load_evaluation_frame(
    expected_points_path: Path,
    features_path: Path,
) -> pd.DataFrame:
    """Load held-out expected points and align all three predictors on identical rows."""
    if not expected_points_path.is_file():
        raise FileNotFoundError(
            f"Expected points file not found: {expected_points_path}. "
            "Run Stage 4 (src/event_models.py) first."
        )
    if not features_path.is_file():
        raise FileNotFoundError(
            f"Features file not found: {features_path}. "
            "Run Stage 2 (src/features.py) first."
        )

    ep = pd.read_parquet(expected_points_path).copy()
    feat = pd.read_parquet(features_path).copy()

    key_col = "player_key" if "player_key" in ep.columns and "player_key" in feat.columns else "player_id"
    ep = ep[ep["season"].isin(TEST_SEASONS)].copy()

    full_col = "expected_points_total" if "expected_points_total" in ep.columns else "expected_points"
    required_ep = {"season", "gameweek", key_col, "position", "total_points", full_col, "expected_points_no_minutes"}
    missing_ep = sorted(required_ep - set(ep.columns))
    if missing_ep:
        raise ValueError(f"Missing required columns in {expected_points_path}: {missing_ep}")

    # Aggregate Stage 2 shifted features to (season, gameweek, key_col) for DGW alignment.
    feat_gw = (
        feat.groupby(["season", "gameweek", key_col], as_index=False)
        .agg(
            pred_baseline=("points_roll_5", "sum"),
            avg_past_minutes=("minutes_roll_5", "mean"),
        )
    )

    df = ep.merge(feat_gw, on=["season", "gameweek", key_col], how="inner")
    df["pred_full"] = df[full_col].astype(float)
    df["pred_no_minutes"] = df["expected_points_no_minutes"].astype(float)

    # Identical rows common to all three predictors.
    valid = df.dropna(
        subset=["total_points", "pred_baseline", "pred_full", "pred_no_minutes", "avg_past_minutes"]
    ).copy()
    if valid.empty:
        raise ValueError("No valid overlapping rows between expected_points.parquet and features.parquet.")
    return valid


def _compute_rmse_mae(y_true: pd.Series, y_pred: pd.Series) -> tuple[int, float, float]:
    return (
        int(len(y_true)),
        float(root_mean_squared_error(y_true, y_pred)),
        float(mean_absolute_error(y_true, y_pred)),
    )


def compute_error_tables(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute overall, per-season, per-position, and per-bucket RMSE & MAE."""
    overall_rows: list[dict[str, object]] = []
    season_rows: list[dict[str, object]] = []
    position_rows: list[dict[str, object]] = []
    bucket_rows: list[dict[str, object]] = []

    buckets = assign_points_bucket(df["total_points"])
    seasons = sorted(df["season"].unique())

    for name, col in PREDICTOR_COLUMNS.items():
        n, rmse, mae = _compute_rmse_mae(df["total_points"], df[col])
        overall_rows.append({"predictor": name, "n": n, "rmse": rmse, "mae": mae})

        for season in seasons:
            sub = df[df["season"] == season]
            if not sub.empty:
                sn, srmse, smae = _compute_rmse_mae(sub["total_points"], sub[col])
                season_rows.append(
                    {"predictor": name, "season": season, "n": sn, "rmse": srmse, "mae": smae}
                )

        for pos in POSITION_ORDER:
            sub = df[df["position"] == pos]
            if not sub.empty:
                pn, prmse, pmae = _compute_rmse_mae(sub["total_points"], sub[col])
                position_rows.append(
                    {"predictor": name, "position": pos, "n": pn, "rmse": prmse, "mae": pmae}
                )

        for bucket in BUCKET_ORDER:
            sub = df[buckets == bucket]
            if not sub.empty:
                bn, brmse, bmae = _compute_rmse_mae(sub["total_points"], sub[col])
                bucket_rows.append(
                    {"predictor": name, "bucket": bucket, "n": bn, "rmse": brmse, "mae": bmae}
                )

    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(season_rows),
        pd.DataFrame(position_rows),
        pd.DataFrame(bucket_rows),
    )


def compute_bias_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute mean predicted vs mean actual points (bias) per position and per season."""
    pos_rows: list[dict[str, object]] = []
    season_rows: list[dict[str, object]] = []

    for name, col in PREDICTOR_COLUMNS.items():
        for pos in POSITION_ORDER:
            sub = df[df["position"] == pos]
            if not sub.empty:
                mp = float(sub[col].mean())
                ma = float(sub["total_points"].mean())
                pos_rows.append(
                    {
                        "predictor": name,
                        "position": pos,
                        "n": int(len(sub)),
                        "mean_pred": mp,
                        "mean_actual": ma,
                        "bias": mp - ma,
                    }
                )

        for season in sorted(df["season"].unique()):
            sub = df[df["season"] == season]
            if not sub.empty:
                mp = float(sub[col].mean())
                ma = float(sub["total_points"].mean())
                season_rows.append(
                    {
                        "predictor": name,
                        "season": season,
                        "n": int(len(sub)),
                        "mean_pred": mp,
                        "mean_actual": ma,
                        "bias": mp - ma,
                    }
                )

    return pd.DataFrame(pos_rows), pd.DataFrame(season_rows)


def compute_ranking_metrics(df: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Compute per-GW Spearman (expected_minutes >= 60), Precision@10, and captain regret."""
    key_col = "player_key" if "player_key" in df.columns else "player_id"
    rows: list[dict[str, object]] = []

    for name, col in PREDICTOR_COLUMNS.items():
        spearman_gws: list[float] = []
        p_at_k_gws: list[float] = []
        regret_gws: list[float] = []

        for _, gw_df in df.groupby(["season", "gameweek"], sort=False):
            if gw_df.empty:
                continue

            # Per-GW Spearman among players with expected_minutes >= 60.
            sub60 = gw_df[gw_df["expected_minutes"] >= 60.0]
            if (
                len(sub60) >= 3
                and sub60[col].nunique() > 1
                and sub60["total_points"].nunique() > 1
            ):
                corr = float(sub60["total_points"].corr(sub60[col], method="spearman"))
                if not np.isnan(corr):
                    spearman_gws.append(corr)

            # Precision@10 against top 10 actual scorers in the gameweek.
            k = min(top_k, len(gw_df))
            pred_top = set(gw_df.nlargest(k, col)[key_col])
            actual_top = set(gw_df.nlargest(k, "total_points")[key_col])
            p_at_k_gws.append(len(pred_top & actual_top) / float(k))

            # Captain regret: best actual points in GW minus actual points of top expected player.
            best_actual = float(gw_df["total_points"].max())
            top_pred_idx = gw_df[col].idxmax()
            chosen_actual = float(gw_df.loc[top_pred_idx, "total_points"])
            regret_gws.append(best_actual - chosen_actual)

        rows.append(
            {
                "predictor": name,
                "gameweeks": int(len(p_at_k_gws)),
                "mean_gw_spearman_60plus": float(np.mean(spearman_gws)) if spearman_gws else float("nan"),
                "precision_at_10": float(np.mean(p_at_k_gws)) if p_at_k_gws else float("nan"),
                "captain_regret_per_gw": float(np.mean(regret_gws)) if regret_gws else float("nan"),
            }
        )

    return pd.DataFrame(rows)


def block_bootstrap_rmse_diff(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Block bootstrap over (season, gameweek) blocks for RMSE(col_a) - RMSE(col_b)."""
    blocks = []
    for _, gw_df in df.groupby(["season", "gameweek"], sort=False):
        y = gw_df["total_points"].to_numpy(dtype=float)
        se_a = float(np.sum((y - gw_df[col_a].to_numpy(dtype=float)) ** 2))
        se_b = float(np.sum((y - gw_df[col_b].to_numpy(dtype=float)) ** 2))
        blocks.append((len(y), se_a, se_b))

    block_arr = np.asarray(blocks, dtype=float)
    n_blocks = len(block_arr)
    if n_blocks == 0:
        raise ValueError("No gameweek blocks available for bootstrap.")

    point_rmse_a = float(np.sqrt(block_arr[:, 1].sum() / block_arr[:, 0].sum()))
    point_rmse_b = float(np.sqrt(block_arr[:, 2].sum() / block_arr[:, 0].sum()))
    point_diff = point_rmse_a - point_rmse_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample_idx = rng.integers(0, n_blocks, size=n_blocks)
        sampled = block_arr[sample_idx]
        total_n = sampled[:, 0].sum()
        diffs[i] = np.sqrt(sampled[:, 1].sum() / total_n) - np.sqrt(sampled[:, 2].sum() / total_n)

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return {
        "rmse_diff": point_diff,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "n_blocks": int(n_blocks),
        "n_bootstrap": int(n_bootstrap),
    }


def block_bootstrap_metric_diffs(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    top_k: int = 10,
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Block bootstrap over (season, gameweek) for FullPipeline - Last5Baseline metric diffs."""
    key_col = "player_key" if "player_key" in df.columns else "player_id"

    gw_spearman_diffs: list[float] = []
    gw_p10_diffs: list[float] = []
    gw_regret_diffs: list[float] = []
    gw_5plus_blocks: list[tuple[int, float, float]] = []

    for _, gw_df in df.groupby(["season", "gameweek"], sort=False):
        if gw_df.empty:
            continue

        # 1. Per-GW Spearman difference (expected_minutes >= 60).
        sub60 = gw_df[gw_df["expected_minutes"] >= 60.0]
        if (
            len(sub60) >= 3
            and sub60[col_a].nunique() > 1
            and sub60[col_b].nunique() > 1
            and sub60["total_points"].nunique() > 1
        ):
            ca = float(sub60["total_points"].corr(sub60[col_a], method="spearman"))
            cb = float(sub60["total_points"].corr(sub60[col_b], method="spearman"))
            if not (np.isnan(ca) or np.isnan(cb)):
                gw_spearman_diffs.append(ca - cb)

        # 2. Per-GW Precision@10 difference.
        k = min(top_k, len(gw_df))
        actual_top = set(gw_df.nlargest(k, "total_points")[key_col])
        p10_a = len(set(gw_df.nlargest(k, col_a)[key_col]) & actual_top) / float(k)
        p10_b = len(set(gw_df.nlargest(k, col_b)[key_col]) & actual_top) / float(k)
        gw_p10_diffs.append(p10_a - p10_b)

        # 3. Per-GW Captain regret difference.
        best_actual = float(gw_df["total_points"].max())
        reg_a = best_actual - float(gw_df.loc[gw_df[col_a].idxmax(), "total_points"])
        reg_b = best_actual - float(gw_df.loc[gw_df[col_b].idxmax(), "total_points"])
        gw_regret_diffs.append(reg_a - reg_b)

        # 4. 5+ actual points bucket squared errors per GW block.
        sub5 = gw_df[gw_df["total_points"] >= 5.0]
        if not sub5.empty:
            y5 = sub5["total_points"].to_numpy(dtype=float)
            se5_a = float(np.sum((y5 - sub5[col_a].to_numpy(dtype=float)) ** 2))
            se5_b = float(np.sum((y5 - sub5[col_b].to_numpy(dtype=float)) ** 2))
            gw_5plus_blocks.append((len(y5), se5_a, se5_b))

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    def _mean_diff_bootstrap(metric_name: str, vals: list[float]) -> None:
        arr = np.asarray(vals, dtype=float)
        n_b = len(arr)
        point = float(arr.mean()) if n_b > 0 else float("nan")
        if n_b == 0:
            ci_lo, ci_hi = float("nan"), float("nan")
        else:
            samples = np.empty(n_bootstrap, dtype=float)
            for i in range(n_bootstrap):
                idx = rng.integers(0, n_b, size=n_b)
                samples[i] = arr[idx].mean()
            ci_lo, ci_hi = [float(x) for x in np.percentile(samples, [2.5, 97.5])]
        rows.append(
            {
                "metric": metric_name,
                "diff_full_minus_baseline": point,
                "ci_95_low": ci_lo,
                "ci_95_high": ci_hi,
                "n_blocks": int(n_b),
                "n_bootstrap": int(n_bootstrap),
            }
        )

    _mean_diff_bootstrap("mean_gw_spearman_60plus", gw_spearman_diffs)
    _mean_diff_bootstrap("precision_at_10", gw_p10_diffs)
    _mean_diff_bootstrap("captain_regret_per_gw", gw_regret_diffs)

    # 5+ bucket RMSE difference block bootstrap.
    arr5 = np.asarray(gw_5plus_blocks, dtype=float)
    n5_blocks = len(arr5)
    if n5_blocks > 0:
        point_5 = float(
            np.sqrt(arr5[:, 1].sum() / arr5[:, 0].sum())
            - np.sqrt(arr5[:, 2].sum() / arr5[:, 0].sum())
        )
        samples5 = np.empty(n_bootstrap, dtype=float)
        for i in range(n_bootstrap):
            idx = rng.integers(0, n5_blocks, size=n5_blocks)
            s = arr5[idx]
            tot = s[:, 0].sum()
            samples5[i] = np.sqrt(s[:, 1].sum() / tot) - np.sqrt(s[:, 2].sum() / tot)
        ci5_lo, ci5_hi = [float(x) for x in np.percentile(samples5, [2.5, 97.5])]
    else:
        point_5, ci5_lo, ci5_hi = float("nan"), float("nan"), float("nan")

    rows.append(
        {
            "metric": "bucket_5plus_rmse",
            "diff_full_minus_baseline": point_5,
            "ci_95_low": ci5_lo,
            "ci_95_high": ci5_hi,
            "n_blocks": int(n5_blocks),
            "n_bootstrap": int(n_bootstrap),
        }
    )
    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table."""
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                cells.append("NaN" if pd.isna(val) else format(float(val), float_fmt))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _build_sample_sections(df: pd.DataFrame, title: str) -> tuple[list[str], pd.DataFrame]:
    """Build all Markdown tables for one evaluation sample (active_rows or all_rows)."""
    overall_df, season_df, pos_df, bucket_df = compute_error_tables(df)
    bias_pos_df, bias_season_df = compute_bias_tables(df)
    ranking_df = compute_ranking_metrics(df)

    boot_rows = []
    for label, col_a, col_b in [
        ("FullPipeline - Last5Baseline", "pred_full", "pred_baseline"),
        ("NoMinutesModel - Last5Baseline", "pred_no_minutes", "pred_baseline"),
        ("FullPipeline - NoMinutesModel", "pred_full", "pred_no_minutes"),
    ]:
        boot_rows.append({"comparison": label, **block_bootstrap_rmse_diff(df, col_a, col_b)})
    boot_df = pd.DataFrame(boot_rows)
    metric_boot_df = block_bootstrap_metric_diffs(df, "pred_full", "pred_baseline")

    sections = [
        f"## {title}",
        "",
        f"Rows evaluated (identical across all three predictors): **{len(df):,}**.",
        "",
        "### Overall RMSE and MAE",
        "",
        _df_to_markdown(overall_df),
        "",
        "### RMSE and MAE by Season",
        "",
        _df_to_markdown(season_df),
        "",
        "### RMSE and MAE by Position",
        "",
        _df_to_markdown(pos_df),
        "",
        "### RMSE and MAE by Actual Points Bucket",
        "",
        _df_to_markdown(bucket_df),
        "",
        "### Bias (Mean Predicted vs Mean Actual) by Position",
        "",
        _df_to_markdown(bias_pos_df),
        "",
        "### Bias (Mean Predicted vs Mean Actual) by Season",
        "",
        _df_to_markdown(bias_season_df),
        "",
        "### Ranking & Captaincy Metrics (Per Gameweek Averages)",
        "",
        _df_to_markdown(ranking_df),
        "",
        "### Block Bootstrap Over Gameweeks (RMSE Difference, 95% CI)",
        "",
        "Negative `rmse_diff` means the first predictor has lower (better) RMSE than the second.",
        "",
        _df_to_markdown(boot_df),
        "",
        "### Block Bootstrap Over Gameweeks: FullPipeline - Last5Baseline (Ranking, Captain Regret, 5+ Bucket RMSE, 95% CI)",
        "",
        _df_to_markdown(metric_boot_df),
        "",
    ]
    return sections, overall_df


def evaluate_all(df: pd.DataFrame, output_md_path: Path) -> str:
    """Run Stage 5 evaluation on active_rows (main) and all_rows (secondary), writing results.md."""
    active_df = df[df["avg_past_minutes"] > 0].copy()
    if active_df.empty:
        raise ValueError("No active rows (minutes_roll_5 > 0) available for evaluation.")

    active_sections, active_overall = _build_sample_sections(
        active_df, "Main Evaluation: Active Rows (Previous 5-Match Minutes > 0)"
    )
    all_sections, _ = _build_sample_sections(
        df, "Secondary Evaluation: All Rows"
    )

    # Sanity/leakage warning if FullPipeline RMSE on active rows is >8% lower than Last5Baseline.
    idx_overall = active_overall.set_index("predictor")
    base_rmse = float(idx_overall.loc["Last5Baseline", "rmse"])
    full_rmse = float(idx_overall.loc["FullPipeline", "rmse"])
    rel_gain = (base_rmse - full_rmse) / base_rmse if base_rmse > 0 else 0.0

    warnings_block: list[str] = []
    if rel_gain > MAX_EXPECTED_GAIN_WARN_FRAC:
        warn_msg = (
            f"WARNING: FullPipeline active-rows RMSE ({full_rmse:.4f}) is {rel_gain:.2%} lower "
            f"than Last5Baseline ({base_rmse:.4f}), exceeding the {MAX_EXPECTED_GAIN_WARN_FRAC:.0%} "
            "sanity threshold. Check for potential leakage."
        )
        print(warn_msg, file=sys.stderr)
        warnings_block = ["## Warnings", "", f"- **{warn_msg}**", ""]

    seasons = sorted(df["season"].unique())
    header = [
        "# Evaluation Results",
        "",
        f"Test seasons: `{', '.join(seasons)}`.",
        "Predictors compared on identical player-gameweek rows: `Last5Baseline`, `FullPipeline` (`expected_points_total`), and `NoMinutesModel` (`minutes_roll_5`).",
        "",
    ]

    markdown = "\n".join(header + warnings_block + active_sections + all_sections)
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text(markdown, encoding="utf-8")
    return markdown


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    expected_points_path = root / "data" / "expected_points.parquet"
    features_path = root / "data" / "features.parquet"
    output_md_path = root / "results" / "results.md"

    try:
        df = load_evaluation_frame(expected_points_path, features_path)
        evaluate_all(df, output_md_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote evaluation report to {output_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
