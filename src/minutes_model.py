"""Walk-forward multiclass minutes classifier (0, 1-59, 60+ minutes)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    precision_recall_fscore_support,
    root_mean_squared_error,
)

# Allow running directly as `python src/minutes_model.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import FEATURE_COLUMNS, get_feature_columns
from src.load_history import load_history

CLASS_LABELS = {
    0: "0",
    1: "1-59",
    2: "60+",
}
CLASSES = [0, 1, 2]


def assign_minutes_class(minutes: pd.Series) -> pd.Series:
    """Map raw minutes played into 3 classes: 0 (0), 1 (1-59), 2 (60+)."""
    conditions = [
        minutes <= 0,
        (minutes >= 1) & (minutes <= 59),
        minutes >= 60,
    ]
    return pd.Series(np.select(conditions, CLASSES, default=0), index=minutes.index, dtype=int)


def load_features_with_minutes(
    features_path: Path,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Load data/features.parquet and attach ground-truth minutes strictly as target."""
    if not features_path.is_file():
        raise FileNotFoundError(
            f"Features file not found: {features_path}. Run `python src/features.py` first."
        )

    features_df = pd.read_parquet(features_path)
    key_col = "player_key" if "player_key" in features_df.columns else "player_id"

    if "minutes" not in features_df.columns:
        history = load_history(raw_dir=raw_dir)
        targets = history[["season", "gameweek", "date", key_col, "minutes"]].drop_duplicates(
            subset=["season", "gameweek", "date", key_col]
        )
        features_df = features_df.merge(
            targets,
            on=["season", "gameweek", "date", key_col],
            how="left",
            validate="many_to_one",
        )

    if features_df["minutes"].isna().any():
        raise ValueError("Some rows in features.parquet could not be matched to target minutes.")

    features_df = features_df.sort_values(
        [key_col, "date"], kind="mergesort"
    ).reset_index(drop=True)
    features_df["minutes_class"] = assign_minutes_class(features_df["minutes"])
    return features_df


def _build_classifier() -> HistGradientBoostingClassifier:
    """Build an sklearn HistGradientBoostingClassifier on whitelisted numeric features."""
    return HistGradientBoostingClassifier(
        loss="log_loss",
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42,
    )


def _prev_match_probabilities(prev_class: pd.Series, eps: float = 1e-3) -> np.ndarray:
    """Convert previous-match class into smoothed probability vectors for log loss."""
    n = len(prev_class)
    probs = np.full((n, len(CLASSES)), eps, dtype=float)
    valid_mask = prev_class.notna().to_numpy()
    valid_classes = prev_class[valid_mask].astype(int).to_numpy()
    probs[valid_mask, valid_classes] = 1.0 - eps * (len(CLASSES) - 1)
    probs[~valid_mask] = 1.0 / len(CLASSES)
    return probs


def _add_last5_class_share_probabilities(
    df: pd.DataFrame, key_col: str, window: int = 5, alpha: float = 1.0
) -> pd.DataFrame:
    """Compute Laplace-smoothed class shares over each player's last 5 past matches (shifted by 1)."""
    out = df.copy()
    groups = out.groupby(key_col, sort=False)

    count_cols = []
    for cls in CLASSES:
        ind_col = f"_is_cls_{cls}"
        cnt_col = f"_cnt_cls_{cls}"
        out[ind_col] = (out["minutes_class"] == cls).astype(float)
        shifted = out.groupby(key_col, sort=False)[ind_col].shift(1)
        out[cnt_col] = (
            shifted.groupby(out[key_col], sort=False)
            .rolling(window=window, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
        )
        count_cols.append(cnt_col)

    total_prev = out[count_cols].sum(axis=1, min_count=1)
    k = float(len(CLASSES))
    for cls, cnt_col in zip(CLASSES, count_cols):
        out[f"_last5_prob_{cls}"] = (out[cnt_col] + alpha) / (total_prev + alpha * k)

    drop_tmp = [f"_is_cls_{c}" for c in CLASSES] + count_cols
    return out.drop(columns=drop_tmp)


def _summarize_metrics(
    split_label: str,
    model_name: str,
    y_true: np.ndarray,
    y_minutes: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    exp_minutes: np.ndarray,
) -> dict[str, object]:
    """Compute log loss, expected-minutes MAE/RMSE, and per-class precision/recall."""
    ll = float(log_loss(y_true, y_prob, labels=CLASSES))
    mae_min = float(mean_absolute_error(y_minutes, exp_minutes))
    rmse_min = float(root_mean_squared_error(y_minutes, exp_minutes))
    prec, rec, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    row: dict[str, object] = {
        "split": split_label,
        "model": model_name,
        "n": int(len(y_true)),
        "log_loss": ll,
        "exp_min_mae": mae_min,
        "exp_min_rmse": rmse_min,
    }
    for idx, cls in enumerate(CLASSES):
        name = CLASS_LABELS[cls]
        row[f"prec_{name}"] = float(prec[idx])
        row[f"rec_{name}"] = float(rec[idx])
    return row


def walk_forward_minutes_model(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train and evaluate the minutes model and 3 baselines on identical walk-forward rows."""
    seasons = sorted(df["season"].unique())
    if len(seasons) < 2:
        raise ValueError(
            f"Walk-forward evaluation requires at least 2 seasons, found {len(seasons)}: {seasons}"
        )

    # Use strictly whitelisted numeric features from src.features.FEATURE_COLUMNS.
    feature_cols = get_feature_columns(df)
    if not feature_cols:
        raise ValueError(f"None of FEATURE_COLUMNS ({FEATURE_COLUMNS}) found in DataFrame.")

    key_col = "player_key" if "player_key" in df.columns else "player_id"

    df = df.sort_values([key_col, "date"], kind="mergesort").reset_index(drop=True)
    df["prev_minutes_class"] = df.groupby(key_col, sort=False)["minutes_class"].shift(1)
    df = _add_last5_class_share_probabilities(df, key_col=key_col, window=5, alpha=1.0)

    metric_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    # Collect aligned out-of-fold arrays on identical rows (where prev_minutes_class exists).
    eval_y_true: list[np.ndarray] = []
    eval_y_min: list[np.ndarray] = []
    eval_collectors: dict[str, dict[str, list[np.ndarray]]] = {
        name: {"prob": [], "pred": [], "exp_min": []}
        for name in ("HistGBM", "PrevMatchBaseline", "TrainFreqBaseline", "Last5ClassShare")
    }

    for idx in range(1, len(seasons)):
        train_seasons = seasons[:idx]
        test_season = seasons[idx]

        train_df = df[df["season"].isin(train_seasons)]
        test_df = df[df["season"] == test_season].copy()

        fold_features = [c for c in feature_cols if train_df[c].notna().any()]

        X_train = train_df[fold_features]
        y_train = train_df["minutes_class"].to_numpy()
        X_test = test_df[fold_features]
        y_test = test_df["minutes_class"].to_numpy()
        y_min_test = test_df["minutes"].to_numpy(dtype=float)

        model = _build_classifier()
        model.fit(X_train, y_train)

        raw_proba = model.predict_proba(X_test)
        proba = np.zeros((len(X_test), len(CLASSES)), dtype=float)
        for col_idx, cls in enumerate(model.classes_):
            proba[:, int(cls)] = raw_proba[:, col_idx]
        pred_class = np.argmax(proba, axis=1)

        # Training-fold empirical mean minutes per class for expected minutes.
        class_means = (
            train_df.groupby("minutes_class")["minutes"]
            .mean()
            .reindex(CLASSES)
            .fillna(pd.Series({0: 0.0, 1: 30.0, 2: 85.0}))
            .to_numpy()
        )
        expected_minutes = proba @ class_means

        test_df["prob_0"] = proba[:, 0]
        test_df["prob_1_59"] = proba[:, 1]
        test_df["prob_60_plus"] = proba[:, 2]
        test_df["pred_class"] = pred_class
        test_df["expected_minutes"] = expected_minutes
        prediction_frames.append(test_df)

        # Identical evaluation mask: drop rows where any baseline lacks a previous match.
        eval_mask = test_df["prev_minutes_class"].notna().to_numpy()
        y_e = y_test[eval_mask]
        min_e = y_min_test[eval_mask]

        # 1. HistGBM
        hist_p = proba[eval_mask]
        hist_c = pred_class[eval_mask]
        hist_m = expected_minutes[eval_mask]

        # 2. Previous-match class baseline
        prev_p = _prev_match_probabilities(test_df["prev_minutes_class"])[eval_mask]
        prev_c = test_df.loc[eval_mask, "prev_minutes_class"].astype(int).to_numpy()
        prev_m = prev_p @ class_means

        # 3. Training-seasons class frequency baseline
        train_freq = (
            train_df["minutes_class"]
            .value_counts(normalize=True)
            .reindex(CLASSES, fill_value=0.0)
            .to_numpy(dtype=float)
        )
        freq_p = np.tile(train_freq, (len(y_e), 1))
        freq_c = np.full(len(y_e), int(np.argmax(train_freq)), dtype=int)
        freq_m = freq_p @ class_means

        # 4. Player's last-5 matches class share baseline (Laplace-smoothed)
        last5_p = test_df.loc[
            eval_mask, ["_last5_prob_0", "_last5_prob_1", "_last5_prob_2"]
        ].to_numpy(dtype=float)
        last5_c = np.argmax(last5_p, axis=1)
        last5_m = last5_p @ class_means

        eval_y_true.append(y_e)
        eval_y_min.append(min_e)

        fold_models = [
            ("HistGBM", hist_p, hist_c, hist_m),
            ("PrevMatchBaseline", prev_p, prev_c, prev_m),
            ("TrainFreqBaseline", freq_p, freq_c, freq_m),
            ("Last5ClassShare", last5_p, last5_c, last5_m),
        ]
        for name, m_p, m_c, m_m in fold_models:
            metric_rows.append(_summarize_metrics(test_season, name, y_e, min_e, m_p, m_c, m_m))
            eval_collectors[name]["prob"].append(m_p)
            eval_collectors[name]["pred"].append(m_c)
            eval_collectors[name]["exp_min"].append(m_m)

    # Overall ALL_TEST summary on identical rows.
    y_all = np.concatenate(eval_y_true)
    min_all = np.concatenate(eval_y_min)
    for name in ("HistGBM", "PrevMatchBaseline", "TrainFreqBaseline", "Last5ClassShare"):
        p_all = np.vstack(eval_collectors[name]["prob"])
        c_all = np.concatenate(eval_collectors[name]["pred"])
        m_all = np.concatenate(eval_collectors[name]["exp_min"])
        metric_rows.append(_summarize_metrics("ALL_TEST", name, y_all, min_all, p_all, c_all, m_all))

    # HistGBM confusion matrix on ALL_TEST (rows = actual, cols = predicted).
    hist_pred_all = np.concatenate(eval_collectors["HistGBM"]["pred"])
    cm = confusion_matrix(y_all, hist_pred_all, labels=CLASSES)
    label_names = [CLASS_LABELS[c] for c in CLASSES]
    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{lbl}" for lbl in label_names],
        columns=[f"pred_{lbl}" for lbl in label_names],
    )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    output_cols = [
        "season",
        "gameweek",
        "date",
        key_col,
        "player_name",
        "position",
        "team",
        "opponent",
        "minutes",
        "minutes_class",
        "prob_0",
        "prob_1_59",
        "prob_60_plus",
        "pred_class",
        "expected_minutes",
    ]
    return pd.DataFrame(metric_rows), predictions[output_cols], cm_df


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".4f", include_index: bool = False) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table."""
    frame = df.reset_index() if include_index else df
    cols = list(frame.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in frame.iterrows():
        cells = []
        for col in cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                cells.append("NaN" if pd.isna(val) else format(float(val), float_fmt))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    features_path = root / "data" / "features.parquet"
    output_path = root / "data" / "minutes_predictions.parquet"
    results_md_path = root / "results" / "minutes_results.md"

    try:
        df = load_features_with_minutes(features_path)
        metrics_df, preds_df, cm_df = walk_forward_minutes_model(df)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_parquet(output_path, index=False)

    results_md_path.parent.mkdir(parents=True, exist_ok=True)
    md = "\n".join(
        [
            "# Minutes Model Results",
            "",
            "Walk-forward evaluation by season on identical rows (players with at least one prior match).",
            "",
            "## Model vs Baselines",
            "",
            _df_to_markdown(metrics_df),
            "",
            "## HistGBM Confusion Matrix (ALL_TEST)",
            "",
            _df_to_markdown(cm_df, include_index=True),
            "",
        ]
    )
    results_md_path.write_text(md, encoding="utf-8")

    print("\nMinutes Model vs Baselines (Walk-Forward by Season, Identical Rows)")
    float_cols = [c for c in metrics_df.columns if c not in {"split", "model", "n"}]
    print(
        metrics_df.to_string(
            index=False,
            formatters={c: "{:.4f}".format for c in float_cols},
        )
    )
    print("\nHistGBM Confusion Matrix (ALL_TEST):")
    print(cm_df.to_string())
    print(f"\nSaved {len(preds_df):,} predictions to {output_path}")
    print(f"Saved results table to {results_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
