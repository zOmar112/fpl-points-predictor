"""Per-position event models (goals/90, assists/90, clean sheets, 2025-26 def contrib) and expected points."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss

# Allow running directly as `python src/event_models.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import scoring_rules as rules
from src.features import get_feature_columns
from src.load_history import (
    _disambiguate_same_season_collisions,
    _find_merged_gw_path,
    load_player_aliases,
    make_player_key,
)

POSITIONS = ("GK", "DEF", "MID", "FWD")
DEF_CONTRIB_SEASON = "2025-26"
DC_GROUPS = [
    ("DEF", ("DEF",), rules.DEFENSIVE_CONTRIBUTION_THRESHOLDS["DEF"]),
    ("MID+FWD", ("MID", "FWD"), rules.DEFENSIVE_CONTRIBUTION_THRESHOLDS["MID"]),
]


def poisson_tail_prob(lam: np.ndarray, threshold: int) -> np.ndarray:
    """Compute P(X >= threshold) for X ~ Poisson(lam) element-wise."""
    lam_safe = np.clip(np.asarray(lam, dtype=float), 0.0, None)
    cdf = np.zeros_like(lam_safe, dtype=float)
    exp_neg_lam = np.exp(-lam_safe)
    for k in range(threshold):
        cdf += exp_neg_lam * (lam_safe ** k) / math.factorial(k)
    return np.clip(1.0 - cdf, 0.0, 1.0)


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for col in cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                cells.append("NaN" if pd.isna(val) else format(float(val), float_fmt))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _load_event_targets(raw_dir: Path) -> pd.DataFrame:
    """Load raw event target columns (strictly targets, never features) from data/raw/."""
    aliases = load_player_aliases()
    season_dirs = sorted(
        d for d in raw_dir.iterdir()
        if d.is_dir() and _find_merged_gw_path(d) is not None
    )
    if not season_dirs:
        raise FileNotFoundError(f"No vaastav season folders found in {raw_dir}")

    frames = []
    for sdir in season_dirs:
        gw_path = _find_merged_gw_path(sdir)
        raw = pd.read_csv(gw_path, low_memory=False)
        gw_col = "GW" if "GW" in raw.columns else "round"

        required = ["name", "kickoff_time", "minutes", "goals_scored", "assists", "clean_sheets"]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            raise ValueError(f"Missing target columns {missing} in {gw_path}")

        part = pd.DataFrame(
            {
                "season": sdir.name,
                "gameweek": pd.to_numeric(raw[gw_col], errors="raise").astype(int),
                "date": pd.to_datetime(raw["kickoff_time"], utc=True, errors="raise"),
                "player_key": [make_player_key(n, aliases=aliases) for n in raw["name"]],
                "team": raw["team"].astype(str) if "team" in raw.columns else "UNKNOWN",
                "minutes": pd.to_numeric(raw["minutes"], errors="raise").astype(float),
                "goals_scored": pd.to_numeric(raw["goals_scored"], errors="raise").astype(float),
                "assists": pd.to_numeric(raw["assists"], errors="raise").astype(float),
                "clean_sheets": pd.to_numeric(raw["clean_sheets"], errors="raise").astype(float),
            }
        )
        if "element" in raw.columns:
            part["_element"] = raw["element"]
        if "defensive_contribution" in raw.columns:
            part["defensive_contribution"] = pd.to_numeric(
                raw["defensive_contribution"], errors="coerce"
            )
        else:
            part["defensive_contribution"] = np.nan

        frames.append(part)

    combined = pd.concat(frames, ignore_index=True)
    combined = _disambiguate_same_season_collisions(combined)
    keep_cols = [
        "season",
        "gameweek",
        "date",
        "player_key",
        "minutes",
        "goals_scored",
        "assists",
        "clean_sheets",
        "defensive_contribution",
    ]
    return combined[keep_cols].drop_duplicates(
        subset=["season", "gameweek", "date", "player_key"]
    )


def _compute_actual_core_and_other_points(df: pd.DataFrame) -> pd.DataFrame:
    """Compute implied core points (app + goals + assists + CS + 2025-26 DC) and other_points gap."""
    out = df.copy()
    mins = out["minutes"].to_numpy(dtype=float)
    pos = out["position"].to_numpy()

    app_pts = np.where(
        mins >= rules.APPEARANCE_THRESHOLD_MINUTES,
        rules.APPEARANCE_OVER_60_POINTS,
        np.where(mins > 0.0, rules.APPEARANCE_UP_TO_60_POINTS, 0.0),
    )
    goal_pts = out["goals_scored"].to_numpy(dtype=float) * np.array(
        [rules.GOAL_POINTS[p] for p in pos], dtype=float
    )
    assist_pts = out["assists"].to_numpy(dtype=float) * rules.ASSIST_POINTS
    cs_pts = out["clean_sheets"].to_numpy(dtype=float) * np.array(
        [rules.CLEAN_SHEET_POINTS[p] for p in pos], dtype=float
    )

    # Defensive contribution exists ONLY from season 2025-26 onward; GK excluded.
    dc_pts = np.zeros(len(out), dtype=float)
    dc_season_mask = (out["season"] >= rules.DEFENSIVE_CONTRIBUTION_START_SEASON).to_numpy()
    dc_vals = out["defensive_contribution"].to_numpy(dtype=float)
    for p, thr in rules.DEFENSIVE_CONTRIBUTION_THRESHOLDS.items():
        p_mask = dc_season_mask & (pos == p) & ~np.isnan(dc_vals) & (dc_vals >= thr)
        dc_pts[p_mask] = rules.DEFENSIVE_CONTRIBUTION_POINTS

    out["actual_core_points"] = app_pts + goal_pts + assist_pts + cs_pts + dc_pts
    out["other_points"] = out["total_points"].to_numpy(dtype=float) - out["actual_core_points"]
    return out


def _fit_rate_model(
    train_pos: pd.DataFrame,
    test_pos: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    clip_non_negative: bool = True,
) -> np.ndarray:
    """Fit a per-90 HistGradientBoostingRegressor weighted by minutes/90."""
    played = train_pos[train_pos["minutes"] > 0]
    if len(played) < 20 or (clip_non_negative and played[target_col].sum() == 0):
        mean_rate = (
            float(played[target_col].sum() / (played["minutes"].sum() / 90.0))
            if len(played) > 0 and played["minutes"].sum() > 0
            else 0.0
        )
        if clip_non_negative:
            mean_rate = max(0.0, mean_rate)
        return np.full(len(test_pos), mean_rate, dtype=float)

    fold_cols = [c for c in feature_cols if played[c].notna().any()]
    y_rate = (played[target_col] * 90.0 / played["minutes"]).to_numpy(dtype=float)
    weights = (played["minutes"] / 90.0).to_numpy(dtype=float)

    reg = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42,
    )
    reg.fit(played[fold_cols], y_rate, sample_weight=weights)
    preds = reg.predict(test_pos[fold_cols])
    return np.clip(preds, 0.0, None) if clip_non_negative else preds


def _fit_clean_sheet_model(
    train_pos: pd.DataFrame,
    test_pos: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    """Fit HistGradientBoostingClassifier for P(clean_sheet | minutes >= 60)."""
    played60 = train_pos[train_pos["minutes"] >= rules.APPEARANCE_THRESHOLD_MINUTES]
    y_cs = (played60["clean_sheets"] > 0).astype(int).to_numpy()
    if len(played60) < 20 or len(np.unique(y_cs)) < 2:
        base = float(y_cs.mean()) if len(y_cs) > 0 else 0.0
        return np.full(len(test_pos), base, dtype=float)

    fold_cols = [c for c in feature_cols if played60[c].notna().any()]
    clf = HistGradientBoostingClassifier(
        loss="log_loss",
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42,
    )
    clf.fit(played60[fold_cols], y_cs)
    proba = clf.predict_proba(test_pos[fold_cols])
    pos_idx = int(np.where(clf.classes_ == 1)[0][0])
    return np.clip(proba[:, pos_idx], 0.0, 1.0)


def _predict_defensive_contribution_2025_26(
    df_2025: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Expanding-window by GW on 2025-26 for PoissonTail, DirectClassifier, and BaseRateBaseline."""
    out = pd.DataFrame(
        {
            "prob_dc_poisson": np.nan,
            "prob_dc_clf": np.nan,
            "prob_dc_base": np.nan,
            "dc_hit": np.nan,
        },
        index=df_2025.index,
        dtype=float,
    )
    gws = sorted(df_2025["gameweek"].unique())

    for _, pos_tuple, threshold in DC_GROUPS:
        grp_df = df_2025[
            df_2025["position"].isin(pos_tuple) & df_2025["defensive_contribution"].notna()
        ].copy()
        if grp_df.empty:
            continue

        grp_df["_hit"] = (grp_df["defensive_contribution"] >= threshold).astype(int)
        out.loc[grp_df.index, "dc_hit"] = grp_df["_hit"].astype(float)

        for gw in gws:
            test_gw = grp_df[grp_df["gameweek"] == gw]
            train_all = grp_df[grp_df["gameweek"] < gw]
            train_played = train_all[train_all["minutes"] > 0]
            if test_gw.empty or len(train_played) < 30:
                continue

            # 1. Constant expanding base-rate baseline.
            base_rate = float(train_all["_hit"].mean())
            out.loc[test_gw.index, "prob_dc_base"] = base_rate

            # 2. Poisson regressor on action counts/90 -> Poisson tail P(count >= threshold).
            p_cols = [c for c in feature_cols if train_played[c].notna().any()]
            y_rate = (
                train_played["defensive_contribution"] * 90.0 / train_played["minutes"]
            ).clip(lower=0.0).to_numpy(dtype=float)
            weights = (train_played["minutes"] / 90.0).to_numpy(dtype=float)

            reg = HistGradientBoostingRegressor(
                loss="poisson",
                max_iter=80,
                learning_rate=0.05,
                max_leaf_nodes=15,
                random_state=42,
            )
            reg.fit(train_played[p_cols], y_rate, sample_weight=weights)
            pred_rate_p90 = np.clip(reg.predict(test_gw[p_cols]), 0.0, None)
            lam = pred_rate_p90 * (test_gw["expected_minutes"].to_numpy(dtype=float) / 90.0)
            out.loc[test_gw.index, "prob_dc_poisson"] = poisson_tail_prob(lam, threshold=threshold)

            # 3. Direct HistGradientBoostingClassifier on binary threshold hit.
            y_bin = train_all["_hit"].to_numpy()
            if len(np.unique(y_bin)) < 2:
                out.loc[test_gw.index, "prob_dc_clf"] = base_rate
            else:
                c_cols = [c for c in feature_cols if train_all[c].notna().any()]
                clf = HistGradientBoostingClassifier(
                    loss="log_loss",
                    max_iter=80,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    random_state=42,
                )
                clf.fit(train_all[c_cols], y_bin)
                proba = clf.predict_proba(test_gw[c_cols])
                pos_idx = int(np.where(clf.classes_ == 1)[0][0])
                out.loc[test_gw.index, "prob_dc_clf"] = np.clip(proba[:, pos_idx], 0.0, 1.0)

    return out


def _evaluate_dc_calibration(
    df_2025: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare PoissonTail, DirectClassifier, and BaseRateBaseline on identical 2025-26 rows."""
    models = [
        ("PoissonTail", "prob_dc_poisson"),
        ("DirectClassifier", "prob_dc_clf"),
        ("BaseRateBaseline", "prob_dc_base"),
    ]
    eval_df = df_2025.dropna(
        subset=["dc_hit", "prob_dc_poisson", "prob_dc_clf", "prob_dc_base"]
    ).copy()

    group_specs = [
        ("DEF", ("DEF",)),
        ("MID+FWD", ("MID", "FWD")),
        ("ALL_DC", ("DEF", "MID", "FWD")),
    ]

    summary_rows: list[dict[str, object]] = []
    bucket_rows: list[dict[str, object]] = []

    for group_name, pos_tuple in group_specs:
        sub = eval_df[eval_df["position"].isin(pos_tuple)].copy()
        if sub.empty:
            continue
        y_true = sub["dc_hit"].to_numpy(dtype=float)

        for model_name, col in models:
            p = np.clip(sub[col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
            ll = float(log_loss(y_true, p, labels=[0, 1]))
            brier = float(np.mean((sub[col].to_numpy(dtype=float) - y_true) ** 2))

            # 10-bucket rank deciles for ECE and calibration table.
            ranks = sub[col].rank(method="first")
            buckets = pd.qcut(ranks, q=10, labels=range(1, 11))
            ece = 0.0
            n_total = len(sub)
            for b in range(1, 11):
                b_mask = (buckets == b).to_numpy()
                n_b = int(b_mask.sum())
                mean_p = float(sub[col].to_numpy(dtype=float)[b_mask].mean())
                mean_y = float(y_true[b_mask].mean())
                ece += (n_b / n_total) * abs(mean_p - mean_y)

                if group_name in {"DEF", "MID+FWD"} and model_name in {"PoissonTail", "DirectClassifier"}:
                    bucket_rows.append(
                        {
                            "group": group_name,
                            "model": model_name,
                            "bucket": b,
                            "n": n_b,
                            "mean_pred_prob": mean_p,
                            "actual_freq": mean_y,
                            "abs_diff": abs(mean_p - mean_y),
                        }
                    )

            summary_rows.append(
                {
                    "group": group_name,
                    "model": model_name,
                    "n": n_total,
                    "log_loss": ll,
                    "brier_score": brier,
                    "ece_10_buckets": float(ece),
                    "mean_pred_prob": float(sub[col].mean()),
                    "actual_freq": float(y_true.mean()),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(bucket_rows)


def _summarize_events_by_sample(scored: pd.DataFrame) -> pd.DataFrame:
    """Compute mean predicted vs mean actual goals, assists, clean sheets for all and active rows."""
    rows: list[dict[str, object]] = []
    samples = [
        ("all_rows", scored),
        ("active_rows", scored[scored["minutes_roll_5"] > 0]),
    ]
    for sample_name, sdf in samples:
        for pos in POSITIONS:
            sub = sdf[sdf["position"] == pos]
            rows.append(
                {
                    "sample": sample_name,
                    "position": pos,
                    "n_fixtures": int(len(sub)),
                    "pred_goals": float(sub["exp_goals"].mean()),
                    "actual_goals": float(sub["goals_scored"].mean()),
                    "pred_assists": float(sub["exp_assists"].mean()),
                    "actual_assists": float(sub["assists"].mean()),
                    "pred_cs": float(sub["prob_clean_sheet"].mean()),
                    "actual_cs": float(sub["clean_sheets"].mean()),
                }
            )
    return pd.DataFrame(rows)


def _compute_no_minutes_model_ep(df: pd.DataFrame) -> np.ndarray:
    """Convert event predictions to expected points using past-5 average minutes instead of minutes model."""
    avg_min = df["minutes_roll_5"].fillna(0.0).clip(lower=0.0, upper=90.0).to_numpy(dtype=float)
    pos = df["position"].to_numpy()

    ep_app = np.where(
        avg_min > rules.APPEARANCE_THRESHOLD_MINUTES,
        rules.APPEARANCE_OVER_60_POINTS,
        np.where(avg_min > 0.0, rules.APPEARANCE_UP_TO_60_POINTS, 0.0),
    )

    goal_pts = np.array([rules.GOAL_POINTS.get(p, 0.0) for p in pos], dtype=float)
    cs_pts = np.array([rules.CLEAN_SHEET_POINTS.get(p, 0.0) for p in pos], dtype=float)

    ep_goals = df["pred_goals_p90"].to_numpy(dtype=float) * (avg_min / 90.0) * goal_pts
    ep_assists = df["pred_assists_p90"].to_numpy(dtype=float) * (avg_min / 90.0) * rules.ASSIST_POINTS
    ep_cs = (
        (avg_min >= rules.APPEARANCE_THRESHOLD_MINUTES).astype(float)
        * df["pred_cs_given_60"].to_numpy(dtype=float)
        * cs_pts
    )
    ep_def = df["ep_def_contrib"].to_numpy(dtype=float)
    ep_other = df["pred_other_p90"].to_numpy(dtype=float) * (avg_min / 90.0)

    return ep_app + ep_goals + ep_assists + ep_cs + ep_def + ep_other


def _summarize_coverage_and_other_points(
    full_df: pd.DataFrame,
    scored: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize actual core vs total points gap by season/position, and pred vs actual other_points."""
    cov_rows: list[dict[str, object]] = []
    for season in sorted(full_df["season"].unique()):
        for pos in POSITIONS:
            sub = full_df[(full_df["season"] == season) & (full_df["position"] == pos)]
            if sub.empty:
                continue
            cov_rows.append(
                {
                    "season": season,
                    "position": pos,
                    "n_fixtures": int(len(sub)),
                    "mean_core_pts": float(sub["actual_core_points"].mean()),
                    "mean_total_pts": float(sub["total_points"].mean()),
                    "mean_other_pts_gap": float(sub["other_points"].mean()),
                }
            )

    other_rows: list[dict[str, object]] = []
    for sample_name, sdf in [("all_rows", scored), ("active_rows", scored[scored["minutes_roll_5"] > 0])]:
        for pos in POSITIONS:
            sub = sdf[sdf["position"] == pos]
            other_rows.append(
                {
                    "sample": sample_name,
                    "position": pos,
                    "n_fixtures": int(len(sub)),
                    "mean_pred_other_pts": float(sub["ep_other_points"].mean()),
                    "mean_actual_other_pts": float(sub["other_points"].mean()),
                    "diff": float(sub["ep_other_points"].mean() - sub["other_points"].mean()),
                }
            )

    return pd.DataFrame(cov_rows), pd.DataFrame(other_rows)


def run_event_models(
    features_path: Path,
    minutes_preds_path: Path,
    raw_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Train per-position event + other_points models walk-forward, calibrate DC, and convert to expected points."""
    if not features_path.is_file():
        raise FileNotFoundError(f"Features file not found: {features_path}")
    if not minutes_preds_path.is_file():
        raise FileNotFoundError(f"Minutes predictions file not found: {minutes_preds_path}")

    feat_df = pd.read_parquet(features_path)
    min_df = pd.read_parquet(minutes_preds_path)
    targets_df = _load_event_targets(raw_dir)

    feature_cols = get_feature_columns(feat_df)

    full_df = feat_df.merge(
        targets_df,
        on=["season", "gameweek", "date", "player_key"],
        how="left",
        validate="many_to_one",
    )
    min_cols = ["season", "gameweek", "date", "player_key", "prob_0", "prob_1_59", "prob_60_plus", "expected_minutes"]
    full_df = full_df.merge(
        min_df[min_cols].drop_duplicates(subset=["season", "gameweek", "date", "player_key"]),
        on=["season", "gameweek", "date", "player_key"],
        how="left",
        validate="many_to_one",
    )
    full_df = _compute_actual_core_and_other_points(full_df)

    seasons = sorted(full_df["season"].unique())
    if len(seasons) < 2:
        raise ValueError(f"Need at least 2 seasons for expanding-window evaluation, found {seasons}")

    test_frames: list[pd.DataFrame] = []
    for idx in range(1, len(seasons)):
        train_seasons = seasons[:idx]
        test_season = seasons[idx]

        train_df = full_df[full_df["season"].isin(train_seasons)]
        test_df = full_df[full_df["season"] == test_season].copy()

        test_df["pred_goals_p90"] = 0.0
        test_df["pred_assists_p90"] = 0.0
        test_df["pred_cs_given_60"] = 0.0
        test_df["pred_other_p90"] = 0.0

        for pos in POSITIONS:
            tr_pos = train_df[train_df["position"] == pos]
            te_mask = test_df["position"] == pos
            te_pos = test_df.loc[te_mask]
            if te_pos.empty:
                continue

            test_df.loc[te_mask, "pred_goals_p90"] = _fit_rate_model(
                tr_pos, te_pos, feature_cols, "goals_scored", clip_non_negative=True
            )
            test_df.loc[te_mask, "pred_assists_p90"] = _fit_rate_model(
                tr_pos, te_pos, feature_cols, "assists", clip_non_negative=True
            )
            test_df.loc[te_mask, "pred_cs_given_60"] = _fit_clean_sheet_model(
                tr_pos, te_pos, feature_cols
            )
            test_df.loc[te_mask, "pred_other_p90"] = _fit_rate_model(
                tr_pos, te_pos, feature_cols, "other_points", clip_non_negative=False
            )

        test_frames.append(test_df)

    scored = pd.concat(test_frames, ignore_index=True)

    # Defensive contribution (2025-26 only): never added for earlier seasons; GK excluded.
    for col in ("prob_dc_poisson", "prob_dc_clf", "prob_dc_base", "dc_hit"):
        scored[col] = np.nan

    mask_2025 = scored["season"] >= rules.DEFENSIVE_CONTRIBUTION_START_SEASON
    if mask_2025.any():
        dc_preds = _predict_defensive_contribution_2025_26(scored.loc[mask_2025], feature_cols)
        for col in dc_preds.columns:
            scored.loc[mask_2025, col] = dc_preds[col]

    dc_summary_df, dc_buckets_df = _evaluate_dc_calibration(scored.loc[mask_2025])

    all_dc = dc_summary_df[dc_summary_df["group"] == "ALL_DC"].set_index("model")
    if (
        "DirectClassifier" in all_dc.index
        and "PoissonTail" in all_dc.index
        and float(all_dc.loc["DirectClassifier", "log_loss"])
        < float(all_dc.loc["PoissonTail", "log_loss"])
    ):
        selected_dc_model = "DirectClassifier"
        scored["prob_def_contrib"] = scored["prob_dc_clf"].fillna(0.0)
    else:
        selected_dc_model = "PoissonTail"
        scored["prob_def_contrib"] = scored["prob_dc_poisson"].fillna(0.0)

    # Strictly enforce 0 defensive contribution for seasons before 2025-26 and for GK.
    scored.loc[~mask_2025 | (scored["position"] == "GK"), "prob_def_contrib"] = 0.0

    # Convert fixture-level event predictions to expected points via src/scoring_rules.py.
    exp_min = scored["expected_minutes"].to_numpy(dtype=float)
    scored["exp_goals"] = scored["pred_goals_p90"].to_numpy(dtype=float) * (exp_min / 90.0)
    scored["exp_assists"] = scored["pred_assists_p90"].to_numpy(dtype=float) * (exp_min / 90.0)
    scored["prob_clean_sheet"] = (
        scored["prob_60_plus"].to_numpy(dtype=float) * scored["pred_cs_given_60"].to_numpy(dtype=float)
    )

    goal_pts = scored["position"].map(rules.GOAL_POINTS).to_numpy(dtype=float)
    cs_pts = scored["position"].map(rules.CLEAN_SHEET_POINTS).to_numpy(dtype=float)

    scored["ep_appearance"] = (
        scored["prob_1_59"].to_numpy(dtype=float) * rules.APPEARANCE_UP_TO_60_POINTS
        + scored["prob_60_plus"].to_numpy(dtype=float) * rules.APPEARANCE_OVER_60_POINTS
    )
    scored["ep_goals"] = scored["exp_goals"].to_numpy(dtype=float) * goal_pts
    scored["ep_assists"] = scored["exp_assists"].to_numpy(dtype=float) * rules.ASSIST_POINTS
    scored["ep_clean_sheet"] = scored["prob_clean_sheet"].to_numpy(dtype=float) * cs_pts
    scored["ep_def_contrib"] = np.minimum(
        scored["prob_def_contrib"].to_numpy(dtype=float) * rules.DEFENSIVE_CONTRIBUTION_POINTS,
        rules.DEFENSIVE_CONTRIBUTION_MAX_POINTS,
    )
    scored["ep_other_points"] = scored["pred_other_p90"].to_numpy(dtype=float) * (exp_min / 90.0)

    scored["expected_points_core"] = (
        scored["ep_appearance"]
        + scored["ep_goals"]
        + scored["ep_assists"]
        + scored["ep_clean_sheet"]
        + scored["ep_def_contrib"]
    )
    scored["expected_points_total"] = scored["expected_points_core"] + scored["ep_other_points"]
    scored["expected_points"] = scored["expected_points_total"]
    scored["expected_points_no_minutes"] = _compute_no_minutes_model_ep(scored)

    event_summary_df = _summarize_events_by_sample(scored)
    coverage_df, other_pts_summary_df = _summarize_coverage_and_other_points(full_df, scored)

    # Aggregate to one row per (season, gameweek, player_key):
    # Sum expected points & expected events for DGWs; NEVER sum probabilities.
    gw_df = (
        scored.groupby(
            ["season", "gameweek", "player_key", "player_id", "player_name", "position"],
            as_index=False,
        )
        .agg(
            n_fixtures=("expected_points_total", "count"),
            expected_minutes=("expected_minutes", "sum"),
            exp_goals=("exp_goals", "sum"),
            exp_assists=("exp_assists", "sum"),
            prob_clean_sheet=("prob_clean_sheet", "mean"),
            prob_def_contrib=("prob_def_contrib", "mean"),
            ep_appearance=("ep_appearance", "sum"),
            ep_goals=("ep_goals", "sum"),
            ep_assists=("ep_assists", "sum"),
            ep_clean_sheet=("ep_clean_sheet", "sum"),
            ep_def_contrib=("ep_def_contrib", "sum"),
            ep_other_points=("ep_other_points", "sum"),
            expected_points_core=("expected_points_core", "sum"),
            expected_points_total=("expected_points_total", "sum"),
            expected_points=("expected_points", "sum"),
            expected_points_no_minutes=("expected_points_no_minutes", "sum"),
            total_points=("total_points", "sum"),
        )
        .sort_values(["season", "gameweek", "expected_points_total"], ascending=[True, True, False])
        .reset_index(drop=True)
    )

    return (
        gw_df,
        event_summary_df,
        dc_summary_df,
        dc_buckets_df,
        coverage_df,
        other_pts_summary_df,
        selected_dc_model,
    )


def _write_dc_calibration_md(
    output_md: Path,
    event_summary_df: pd.DataFrame,
    dc_summary_df: pd.DataFrame,
    dc_buckets_df: pd.DataFrame,
    selected_dc_model: str,
) -> None:
    """Save the Stage 4b calibration comparison report to results/dc_calibration.md."""
    lines = [
        "# Defensive Contribution Calibration & Event Model Summary",
        "",
        f"Selected defensive contribution model for `data/expected_points.parquet` (lower overall log loss): **{selected_dc_model}**.",
        "",
        "## Event Predictions vs Actuals per Position (All Rows vs Active Rows)",
        "",
        _df_to_markdown(event_summary_df),
        "",
        "## 2025-26 Defensive Contribution Model Comparison (Identical Rows)",
        "",
        _df_to_markdown(dc_summary_df),
        "",
        "## 2025-26 Defensive Contribution 10-Bucket Calibration (DEF and MID+FWD)",
        "",
        _df_to_markdown(dc_buckets_df),
        "",
    ]
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def _write_other_points_md(
    output_md: Path,
    coverage_df: pd.DataFrame,
    other_pts_summary_df: pd.DataFrame,
) -> None:
    """Save the Stage 4c coverage and other-points model report to results/other_points.md."""
    lines = [
        "# Other Points Coverage & Model Results",
        "",
        "`other_points = total_points - (appearance + goals + assists + clean_sheets + 2025-26 defensive_contribution)`.",
        "This gap captures bonus, goals conceded, saves, cards, own goals, and penalties.",
        "",
        "## Coverage: Implied Core Points vs Total Points by Season and Position",
        "",
        _df_to_markdown(coverage_df),
        "",
        "## Other Points Model: Mean Predicted vs Mean Actual per Position (Test Seasons)",
        "",
        _df_to_markdown(other_pts_summary_df),
        "",
    ]
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    features_path = root / "data" / "features.parquet"
    minutes_preds_path = root / "data" / "minutes_predictions.parquet"
    raw_dir = root / "data" / "raw"
    output_path = root / "data" / "expected_points.parquet"
    calibration_md_path = root / "results" / "dc_calibration.md"
    other_pts_md_path = root / "results" / "other_points.md"

    try:
        (
            gw_df,
            event_summary_df,
            dc_summary_df,
            dc_buckets_df,
            coverage_df,
            other_pts_summary_df,
            selected_dc_model,
        ) = run_event_models(features_path, minutes_preds_path, raw_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    gw_df.to_parquet(output_path, index=False)
    _write_dc_calibration_md(
        calibration_md_path, event_summary_df, dc_summary_df, dc_buckets_df, selected_dc_model
    )
    _write_other_points_md(other_pts_md_path, coverage_df, other_pts_summary_df)

    print("\n=== Coverage: Mean Core Points vs Total Points Gap (other_points) ===")
    print(coverage_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Other Points Model: Mean Predicted vs Mean Actual per Position (Test Seasons) ===")
    print(other_pts_summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nSaved {len(gw_df):,} player-gameweek rows to {output_path}")
    print(f"Saved calibration comparison to {calibration_md_path}")
    print(f"Saved other points report to {other_pts_md_path}")

    print("\n=== Five Sample Rows (data/expected_points.parquet) ===")
    sample_cols = [
        "season",
        "gameweek",
        "player_name",
        "position",
        "n_fixtures",
        "expected_minutes",
        "expected_points_core",
        "ep_other_points",
        "expected_points_total",
        "total_points",
    ]
    print(gw_df[sample_cols].head(5).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
