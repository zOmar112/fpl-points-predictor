"""Live next-gameweek prediction using the trained ML pipeline and cached FPL API data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

# Allow running directly as `python src/predict.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import scoring_rules as rules
from src.event_models import (
    POSITIONS,
    _compute_actual_core_and_other_points,
    _load_event_targets,
)
from src.features import build_features, get_feature_columns
from src.load_history import (
    ELEMENT_TYPE_TO_POSITION,
    load_history,
    load_player_aliases,
    make_player_key,
)
from src.minutes_model import CLASSES, _build_classifier, assign_minutes_class

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
EVENT_LIVE_URL = "https://fantasy.premierleague.com/api/event/{gw}/live/"
USER_AGENT = "fpl-points-predictor/0.1 (time-aware-ml-research; polite-client)"
REQUEST_DELAY_SECONDS = 0.5
LIVE_SEASON = "2026-27"

MODEL_CACHE_REL_DIR = Path("models") / "live"
MODEL_META_FILENAME = "meta.json"
MODEL_ARTIFACT_FILENAMES = (
    "minutes_model.joblib",
    "event_models.joblib",
    "def_contrib_models.joblib",
)
DATA_HASH_TARGET_COLUMNS = (
    "minutes",
    "total_points",
    "goals_scored",
    "assists",
    "clean_sheets",
    "defensive_contribution",
)


def _fetch_cached_json(
    session: requests.Session,
    url: str,
    cache_path: Path,
    force: bool = False,
) -> Any:
    """Load JSON from local cache if present, otherwise fetch politely and cache it."""
    if not force and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    time.sleep(REQUEST_DELAY_SECONDS)
    resp = session.get(url, timeout=25)
    resp.raise_for_status()
    data = resp.json()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    return data


def find_latest_snapshot(snapshots_dir: Path) -> Path:
    """Return the most recent timestamped snapshot directory."""
    if not snapshots_dir.exists():
        raise FileNotFoundError(
            f"Snapshots directory not found: {snapshots_dir}. Run `python src/snapshot.py` first."
        )
    candidates = sorted(
        p for p in snapshots_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
        and (p / "players.json").is_file()
        and (p / "fixtures.json").is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"No valid snapshots found in {snapshots_dir}. Run `python src/snapshot.py` first."
        )
    return candidates[-1]


def find_next_gameweek(fixtures: list[dict[str, Any]]) -> int:
    """Determine the next unfinished gameweek number from fixtures.json."""
    unfinished_events = [
        int(f["event"])
        for f in fixtures
        if f.get("event") is not None and not f.get("finished", False)
    ]
    if not unfinished_events:
        raise ValueError("No unfinished fixtures found in fixtures.json.")
    return min(unfinished_events)


def _availability_factor(player: dict[str, Any]) -> float:
    """Compute pre-deadline availability probability in [0, 1] from snapshot fields."""
    chance = player.get("chance_of_playing_next_round")
    status = str(player.get("status", "a")).lower()
    if chance is not None:
        return max(0.0, min(1.0, float(chance) / 100.0))
    if status == "a":
        return 1.0
    if status in {"i", "s", "u", "n"}:
        return 0.0
    return 0.5


def _build_live_season_rows(
    bootstrap: dict[str, Any],
    fixtures: list[dict[str, Any]],
    next_gw: int,
    cache_dir: Path,
    session: requests.Session,
    aliases: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build completed 2026-27 fixture rows (< next_gw) and upcoming next_gw fixture rows."""
    team_id_to_name = {int(t["id"]): str(t["name"]) for t in bootstrap["teams"]}
    players_by_id = {int(p["id"]): p for p in bootstrap["elements"]}
    fixture_by_id = {int(f["id"]): f for f in fixtures if f.get("id") is not None}

    # Build completed fixture rows from cached /api/event/{gw}/live/ for GW 1..(next_gw - 1).
    hist_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []

    for gw in range(1, next_gw):
        live_data = _fetch_cached_json(
            session,
            EVENT_LIVE_URL.format(gw=gw),
            cache_dir / f"event_{gw}_live.json",
        )
        # Fallback fixture map by team for players who did not play (empty explain).
        gw_fixtures = [f for f in fixtures if f.get("event") == gw]
        team_gw_fix: dict[int, list[dict[str, Any]]] = {}
        for f in gw_fixtures:
            team_gw_fix.setdefault(int(f["team_h"]), []).append(f)
            team_gw_fix.setdefault(int(f["team_a"]), []).append(f)

        for elem in live_data.get("elements", []):
            pid = int(elem["id"])
            p_meta = players_by_id.get(pid)
            if p_meta is None:
                continue

            full_name = f"{p_meta.get('first_name', '')} {p_meta.get('second_name', '')}".strip()
            pos = ELEMENT_TYPE_TO_POSITION.get(int(p_meta["element_type"]))
            if pos is None:
                continue

            player_key = make_player_key(full_name, aliases=aliases)
            team_id = int(p_meta["team"])
            team_name = team_id_to_name.get(team_id, str(team_id))
            stats = elem.get("stats", {})

            explain = elem.get("explain", [])
            matched_fixtures = [
                fixture_by_id[int(ex["fixture"])]
                for ex in explain
                if int(ex["fixture"]) in fixture_by_id
            ]
            if not matched_fixtures:
                matched_fixtures = team_gw_fix.get(team_id, [])

            for fix in matched_fixtures:
                is_home = int(fix["team_h"]) == team_id
                opp_id = int(fix["team_a"]) if is_home else int(fix["team_h"])
                opp_name = team_id_to_name.get(opp_id, str(opp_id))
                kickoff = pd.to_datetime(fix["kickoff_time"], utc=True)

                # If DGW in a single GW, split/use stats per fixture cleanly.
                n_fix = max(1, len(matched_fixtures))
                row_base = {
                    "season": LIVE_SEASON,
                    "gameweek": gw,
                    "date": kickoff,
                    "player_key": player_key,
                    "player_id": player_key,
                    "player_name": full_name,
                    "position": pos,
                    "team": team_name,
                    "opponent": opp_name,
                    "was_home": is_home,
                    "minutes": int(round(float(stats.get("minutes", 0)) / n_fix)),
                    "total_points": float(stats.get("total_points", 0)) / n_fix,
                    "goals_scored": float(stats.get("goals_scored", 0)) / n_fix,
                    "assists": float(stats.get("assists", 0)) / n_fix,
                    "goals_conceded": float(stats.get("goals_conceded", 0)) / n_fix,
                    "starts": float(stats.get("starts", 0)) / n_fix,
                }
                hist_rows.append(row_base)
                target_rows.append(
                    {
                        "season": LIVE_SEASON,
                        "gameweek": gw,
                        "date": kickoff,
                        "player_key": player_key,
                        "minutes": float(row_base["minutes"]),
                        "goals_scored": float(row_base["goals_scored"]),
                        "assists": float(row_base["assists"]),
                        "clean_sheets": float(stats.get("clean_sheets", 0)) / n_fix,
                        "defensive_contribution": float(stats.get("defensive_contribution", 0)) / n_fix,
                    }
                )

    # Build upcoming next_gw fixture rows (target columns set to 0, never used by shift(1)).
    next_gw_fixtures = [
        f for f in fixtures
        if f.get("event") == next_gw and not f.get("finished", False)
    ]
    team_next_fix: dict[int, list[dict[str, Any]]] = {}
    for fix in next_gw_fixtures:
        team_next_fix.setdefault(int(fix["team_h"]), []).append(fix)
        team_next_fix.setdefault(int(fix["team_a"]), []).append(fix)

    upcoming_rows: list[dict[str, Any]] = []
    for p_meta in bootstrap["elements"]:
        team_id = int(p_meta["team"])
        matches = team_next_fix.get(team_id, [])
        if not matches:
            continue

        full_name = f"{p_meta.get('first_name', '')} {p_meta.get('second_name', '')}".strip()
        pos = ELEMENT_TYPE_TO_POSITION.get(int(p_meta["element_type"]))
        if pos is None:
            continue

        player_key = make_player_key(full_name, aliases=aliases)
        team_name = team_id_to_name.get(team_id, str(team_id))
        avail = _availability_factor(p_meta)

        for fix in matches:
            is_home = int(fix["team_h"]) == team_id
            opp_id = int(fix["team_a"]) if is_home else int(fix["team_h"])
            opp_name = team_id_to_name.get(opp_id, str(opp_id))
            kickoff = pd.to_datetime(fix["kickoff_time"], utc=True)

            upcoming_rows.append(
                {
                    "season": LIVE_SEASON,
                    "gameweek": next_gw,
                    "date": kickoff,
                    "player_key": player_key,
                    "player_id": player_key,
                    "player_name": full_name,
                    "web_name": str(p_meta["web_name"]),
                    "position": pos,
                    "team": team_name,
                    "opponent": opp_name,
                    "was_home": is_home,
                    "minutes": 0,
                    "total_points": 0.0,
                    "goals_scored": 0.0,
                    "assists": 0.0,
                    "goals_conceded": 0.0,
                    "starts": 0.0,
                    "now_cost_m": float(p_meta.get("now_cost") or 0.0) / 10.0,
                    "status": str(p_meta.get("status", "a")),
                    "chance_next": p_meta.get("chance_of_playing_next_round"),
                    "availability": avail,
                }
            )

    return pd.DataFrame(hist_rows), pd.DataFrame(target_rows), pd.DataFrame(upcoming_rows)


def _get_git_commit_short(root: Path) -> str:
    """Return short git commit hash if available, else empty string."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:  # noqa: BLE001
        return ""


def get_model_cache_dir(root: Path) -> Path:
    """Return the local project directory used for persisted live models."""
    return (root / MODEL_CACHE_REL_DIR).resolve()


def _safe_cache_path(cache_dir: Path, filename: str) -> Path:
    """Resolve `filename` strictly inside local `models/live/`; never allow URLs or traversal."""
    if not filename or "://" in filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError(f"Unsafe model cache filename rejected: {filename!r}")
    base = cache_dir.resolve()
    candidate = (base / filename).resolve()
    if candidate.parent != base:
        raise ValueError(f"Model cache path escapes {base}: {candidate}")
    return candidate


def compute_feature_hash(feature_cols: Sequence[str]) -> str:
    """Compute a deterministic SHA-256 hash of the ordered feature column list."""
    payload = json.dumps([str(c) for c in feature_cols], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_training_data_hash(train_feat: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint of the training dataset."""
    row_count = int(len(train_feat))
    max_kickoff = ""
    if "date" in train_feat.columns and row_count > 0:
        dt_series = pd.to_datetime(train_feat["date"], utc=True, errors="coerce").dropna()
        if not dt_series.empty:
            max_kickoff = dt_series.max().isoformat()

    target_sums: dict[str, str] = {}
    for col in DATA_HASH_TARGET_COLUMNS:
        if col in train_feat.columns:
            val = float(pd.to_numeric(train_feat[col], errors="coerce").fillna(0.0).sum())
            target_sums[col] = f"{val:.6f}"
        else:
            target_sums[col] = "missing"

    payload = json.dumps(
        {
            "rows": row_count,
            "max_kickoff": max_kickoff,
            "target_sums": target_sums,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _fit_rate_artifact(
    train_pos: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    clip_non_negative: bool,
) -> dict[str, Any]:
    """Fit a per-90 rate model (exact mirror of src/event_models.py::_fit_rate_model)."""
    played = train_pos[train_pos["minutes"] > 0]
    if len(played) < 20 or (clip_non_negative and played[target_col].sum() == 0):
        mean_rate = (
            float(played[target_col].sum() / (played["minutes"].sum() / 90.0))
            if len(played) > 0 and played["minutes"].sum() > 0
            else 0.0
        )
        if clip_non_negative:
            mean_rate = max(0.0, mean_rate)
        return {"kind": "constant", "value": float(mean_rate), "clip_non_negative": clip_non_negative}

    fold_cols = [c for c in feature_cols if played[c].notna().any()]
    y_rate = played[target_col] * 90.0 / played["minutes"]
    weights = played["minutes"] / 90.0

    reg = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42,
    )
    reg.fit(played[fold_cols], y_rate.to_numpy(), sample_weight=weights.to_numpy())
    return {
        "kind": "model",
        "model": reg,
        "cols": fold_cols,
        "clip_non_negative": clip_non_negative,
    }


def _predict_rate_artifact(artifact: dict[str, Any], test_pos: pd.DataFrame) -> np.ndarray:
    """Score a fitted per-90 rate artifact on `test_pos`."""
    if artifact["kind"] == "constant":
        return np.full(len(test_pos), float(artifact["value"]), dtype=float)
    preds = artifact["model"].predict(test_pos[artifact["cols"]])
    if artifact.get("clip_non_negative", False):
        return np.clip(preds, 0.0, None)
    return np.asarray(preds, dtype=float)


def _fit_clean_sheet_artifact(
    train_pos: pd.DataFrame,
    feature_cols: Sequence[str],
) -> dict[str, Any]:
    """Fit a clean-sheet classifier (exact mirror of src/event_models.py::_fit_clean_sheet_model)."""
    played60 = train_pos[train_pos["minutes"] >= rules.APPEARANCE_THRESHOLD_MINUTES]
    y_cs = (played60["clean_sheets"] > 0).astype(int)
    if len(played60) < 20 or len(np.unique(y_cs)) < 2:
        base = float(y_cs.mean()) if len(y_cs) > 0 else 0.0
        return {"kind": "constant", "value": base}

    fold_cols = [c for c in feature_cols if played60[c].notna().any()]
    clf = HistGradientBoostingClassifier(
        loss="log_loss",
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42,
    )
    clf.fit(played60[fold_cols], y_cs.to_numpy())
    pos_idx = int(np.where(clf.classes_ == 1)[0][0])
    return {"kind": "model", "model": clf, "cols": fold_cols, "pos_idx": pos_idx}


def _predict_clean_sheet_artifact(artifact: dict[str, Any], test_pos: pd.DataFrame) -> np.ndarray:
    """Score a fitted clean-sheet artifact on `test_pos`."""
    if artifact["kind"] == "constant":
        return np.full(len(test_pos), float(artifact["value"]), dtype=float)
    proba = artifact["model"].predict_proba(test_pos[artifact["cols"]])
    return np.clip(proba[:, int(artifact["pos_idx"])], 0.0, 1.0)


def fit_live_models(
    train_feat: pd.DataFrame,
    feature_cols: Sequence[str],
) -> dict[str, Any]:
    """Fit all live models (minutes, per-position events, other points, defensive contribution)."""
    # 1. Minutes classifier
    min_cols = [c for c in feature_cols if train_feat[c].notna().any()]
    min_clf = _build_classifier()
    min_clf.fit(train_feat[min_cols], train_feat["minutes_class"].to_numpy())
    class_means = (
        train_feat.groupby("minutes_class")["minutes"]
        .mean()
        .reindex(CLASSES)
        .fillna(pd.Series({0: 0.0, 1: 30.0, 2: 85.0}))
        .to_numpy(dtype=float)
    )
    minutes_bundle = {
        "clf": min_clf,
        "cols": min_cols,
        "class_means": class_means,
    }

    # 2. Per-position event & other-points models
    event_bundle: dict[str, dict[str, Any]] = {}
    for pos in POSITIONS:
        tr_pos = train_feat[train_feat["position"] == pos]
        event_bundle[pos] = {
            "goals_p90": _fit_rate_artifact(tr_pos, feature_cols, "goals_scored", clip_non_negative=True),
            "assists_p90": _fit_rate_artifact(tr_pos, feature_cols, "assists", clip_non_negative=True),
            "cs_given_60": _fit_clean_sheet_artifact(tr_pos, feature_cols),
            "other_p90": _fit_rate_artifact(tr_pos, feature_cols, "other_points", clip_non_negative=False),
        }

    # 3. Defensive contribution DirectClassifier (2025-26+ completed GWs)
    dc_bundle: dict[str, dict[str, Any]] = {}
    dc_train = train_feat[
        (train_feat["season"] >= rules.DEFENSIVE_CONTRIBUTION_START_SEASON)
        & train_feat["defensive_contribution"].notna()
    ]
    for key, pos_tuple, thr in [("DEF", ("DEF",), 10), ("MID_FWD", ("MID", "FWD"), 12)]:
        tr_dc = dc_train[dc_train["position"].isin(pos_tuple)]
        if tr_dc.empty:
            dc_bundle[key] = {"kind": "constant", "value": 0.0, "positions": pos_tuple}
            continue
        y_hit = (tr_dc["defensive_contribution"] >= thr).astype(int).to_numpy()
        if len(np.unique(y_hit)) < 2:
            dc_bundle[key] = {"kind": "constant", "value": float(y_hit.mean()), "positions": pos_tuple}
            continue
        dc_cols = [c for c in feature_cols if tr_dc[c].notna().any()]
        dc_clf = HistGradientBoostingClassifier(
            loss="log_loss",
            max_iter=80,
            learning_rate=0.05,
            max_leaf_nodes=15,
            random_state=42,
        )
        dc_clf.fit(tr_dc[dc_cols], y_hit)
        pos_idx = int(np.where(dc_clf.classes_ == 1)[0][0])
        dc_bundle[key] = {
            "kind": "model",
            "model": dc_clf,
            "cols": dc_cols,
            "pos_idx": pos_idx,
            "positions": pos_tuple,
        }

    return {
        "minutes": minutes_bundle,
        "events": event_bundle,
        "def_contrib": dc_bundle,
    }


def score_with_live_models(
    pred_feat: pd.DataFrame,
    models_bundle: dict[str, Any],
) -> pd.DataFrame:
    """Score upcoming fixture rows with fitted/loaded live models (returns copy with xPts columns)."""
    df = pred_feat.copy()
    if df.empty:
        for col in (
            "expected_minutes",
            "ep_appearance",
            "ep_goals",
            "ep_assists",
            "ep_clean_sheet",
            "ep_def_contrib",
            "ep_other_points",
            "expected_points_core",
            "expected_points_total",
        ):
            df[col] = pd.Series(dtype=float)
        return df

    # 1. Minutes model
    min_bundle = models_bundle["minutes"]
    min_clf = min_bundle["clf"]
    min_cols = min_bundle["cols"]
    class_means = np.asarray(min_bundle["class_means"], dtype=float)

    raw_proba = min_clf.predict_proba(df[min_cols])
    proba = np.zeros((len(df), len(CLASSES)), dtype=float)
    for col_idx, cls in enumerate(min_clf.classes_):
        proba[:, int(cls)] = raw_proba[:, col_idx]

    avail = df["availability"].fillna(1.0).to_numpy(dtype=float)
    adj_p1 = proba[:, 1] * avail
    adj_p2 = proba[:, 2] * avail
    adj_p0 = 1.0 - adj_p1 - adj_p2
    adj_proba = np.column_stack([adj_p0, adj_p1, adj_p2])
    exp_min = adj_proba @ class_means

    # 2. Per-position event & other-points models
    df["pred_goals_p90"] = 0.0
    df["pred_assists_p90"] = 0.0
    df["pred_cs_given_60"] = 0.0
    df["pred_other_p90"] = 0.0

    event_bundle = models_bundle["events"]
    for pos in POSITIONS:
        te_mask = df["position"] == pos
        te_pos = df.loc[te_mask]
        if te_pos.empty or pos not in event_bundle:
            continue
        pos_models = event_bundle[pos]
        df.loc[te_mask, "pred_goals_p90"] = _predict_rate_artifact(pos_models["goals_p90"], te_pos)
        df.loc[te_mask, "pred_assists_p90"] = _predict_rate_artifact(pos_models["assists_p90"], te_pos)
        df.loc[te_mask, "pred_cs_given_60"] = _predict_clean_sheet_artifact(pos_models["cs_given_60"], te_pos)
        df.loc[te_mask, "pred_other_p90"] = _predict_rate_artifact(pos_models["other_p90"], te_pos)

    # 3. Defensive contribution DirectClassifier
    df["prob_def_contrib"] = 0.0
    dc_bundle = models_bundle["def_contrib"]
    for key in ("DEF", "MID_FWD"):
        if key not in dc_bundle:
            continue
        art = dc_bundle[key]
        te_mask = df["position"].isin(art["positions"])
        te_dc = df.loc[te_mask]
        if te_dc.empty:
            continue
        if art["kind"] == "constant":
            base_prob = np.full(len(te_dc), float(art["value"]), dtype=float)
        else:
            dc_p = art["model"].predict_proba(te_dc[art["cols"]])
            base_prob = np.clip(dc_p[:, int(art["pos_idx"])], 0.0, 1.0)
        df.loc[te_mask, "prob_def_contrib"] = base_prob * avail[te_mask]

    # 4. Convert to expected points via src/scoring_rules.py
    goal_pts = df["position"].map(rules.GOAL_POINTS).to_numpy(dtype=float)
    cs_pts = df["position"].map(rules.CLEAN_SHEET_POINTS).to_numpy(dtype=float)

    df["expected_minutes"] = exp_min
    df["ep_appearance"] = (
        adj_p1 * rules.APPEARANCE_UP_TO_60_POINTS + adj_p2 * rules.APPEARANCE_OVER_60_POINTS
    )
    df["ep_goals"] = df["pred_goals_p90"].to_numpy(dtype=float) * (exp_min / 90.0) * goal_pts
    df["ep_assists"] = df["pred_assists_p90"].to_numpy(dtype=float) * (exp_min / 90.0) * rules.ASSIST_POINTS
    df["ep_clean_sheet"] = adj_p2 * df["pred_cs_given_60"].to_numpy(dtype=float) * cs_pts
    df["ep_def_contrib"] = np.minimum(
        df["prob_def_contrib"].to_numpy(dtype=float) * rules.DEFENSIVE_CONTRIBUTION_POINTS,
        rules.DEFENSIVE_CONTRIBUTION_MAX_POINTS,
    )
    df["ep_other_points"] = df["pred_other_p90"].to_numpy(dtype=float) * (exp_min / 90.0)
    df["expected_points_core"] = (
        df["ep_appearance"]
        + df["ep_goals"]
        + df["ep_assists"]
        + df["ep_clean_sheet"]
        + df["ep_def_contrib"]
    )
    df["expected_points_total"] = df["expected_points_core"] + df["ep_other_points"]
    return df


def _save_live_models(
    cache_dir: Path,
    models_bundle: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    """Persist fitted live models and metadata into local `models/live/`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "minutes_model.joblib": models_bundle["minutes"],
        "event_models.joblib": models_bundle["events"],
        "def_contrib_models.joblib": models_bundle["def_contrib"],
    }
    for fname, obj in mapping.items():
        path = _safe_cache_path(cache_dir, fname)
        joblib.dump(obj, path)

    meta_path = _safe_cache_path(cache_dir, MODEL_META_FILENAME)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def _try_load_cached_models(
    cache_dir: Path,
    *,
    cutoff_gw: int,
    feature_hash: str,
    data_hash: str,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Load persisted models strictly from local `models/live/` if all cache keys match."""
    try:
        meta_path = _safe_cache_path(cache_dir, MODEL_META_FILENAME)
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return None

        if int(meta.get("training_cutoff_gw", -1)) != int(cutoff_gw):
            return None
        if str(meta.get("feature_columns_hash", "")) != feature_hash:
            return None
        if str(meta.get("sklearn_version", "")) != sklearn.__version__:
            return None
        if str(meta.get("training_data_hash", "")) != data_hash:
            return None

        paths = {
            fname: _safe_cache_path(cache_dir, fname)
            for fname in MODEL_ARTIFACT_FILENAMES
        }
        if not all(p.is_file() for p in paths.values()):
            return None

        models_bundle = {
            "minutes": joblib.load(paths["minutes_model.joblib"]),
            "events": joblib.load(paths["event_models.joblib"]),
            "def_contrib": joblib.load(paths["def_contrib_models.joblib"]),
        }
        # Basic structural sanity check so corrupted payloads trigger clean retrain.
        if not isinstance(models_bundle["minutes"], dict) or "clf" not in models_bundle["minutes"]:
            return None
        if not isinstance(models_bundle["events"], dict) or not isinstance(models_bundle["def_contrib"], dict):
            return None
        return models_bundle, meta
    except Exception:  # noqa: BLE001
        return None


def fit_or_load_live_models(
    root: Path,
    train_feat: pd.DataFrame,
    feature_cols: Sequence[str],
    cutoff_gw: int,
    *,
    retrain: bool = False,
    use_cache: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load cached live models if valid, otherwise fit from scratch and optionally persist."""
    t0 = time.perf_counter()
    cache_dir = get_model_cache_dir(root)
    feature_hash = compute_feature_hash(feature_cols)
    data_hash = compute_training_data_hash(train_feat)

    if use_cache and not retrain:
        loaded = _try_load_cached_models(
            cache_dir,
            cutoff_gw=int(cutoff_gw),
            feature_hash=feature_hash,
            data_hash=data_hash,
        )
        if loaded is not None:
            models_bundle, meta = loaded
            elapsed = time.perf_counter() - t0
            print(f"loaded cached models (cutoff GW {int(cutoff_gw)}) in {elapsed:.2f}s")
            return models_bundle, meta

    models_bundle = fit_live_models(train_feat, feature_cols)
    meta: dict[str, Any] = {
        "training_cutoff_gw": int(cutoff_gw),
        "season": LIVE_SEASON,
        "training_rows": int(len(train_feat)),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit_short(root),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "feature_columns_hash": feature_hash,
        "training_data_hash": data_hash,
        "model_files": list(MODEL_ARTIFACT_FILENAMES),
    }

    if use_cache:
        _save_live_models(cache_dir, models_bundle, meta)

    elapsed = time.perf_counter() - t0
    print(f"retrained models (cutoff GW {int(cutoff_gw)}) in {elapsed:.2f}s")
    return models_bundle, meta


def predict_next_gameweek_ml_with_meta(
    root: Path,
    top_n: int = 20,
    force_refresh: bool = False,
    *,
    retrain: bool = False,
    use_cache: bool = True,
) -> tuple[int, pd.DataFrame, dict[str, Any]]:
    """Train/load the live ML pipeline on all past matches and predict the next gameweek."""
    raw_dir = root / "data" / "raw"
    cache_dir = root / "data" / "live_cache" / LIVE_SEASON
    aliases = load_player_aliases()

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # Use cached bootstrap/fixtures if available for today, or fetch politely.
    bootstrap = _fetch_cached_json(
        session, BOOTSTRAP_URL, cache_dir / "bootstrap_static.json", force=force_refresh
    )
    fixtures = _fetch_cached_json(
        session, FIXTURES_URL, cache_dir / "fixtures.json", force=force_refresh
    )
    next_gw = find_next_gameweek(fixtures)

    finished_gws = [
        int(ev["id"])
        for ev in bootstrap.get("events", [])
        if ev.get("finished", False) and int(ev["id"]) < next_gw
    ]
    cutoff_gw = max(finished_gws) if finished_gws else max(0, next_gw - 1)

    live_hist, live_targets, upcoming_df = _build_live_season_rows(
        bootstrap, fixtures, next_gw, cache_dir, session, aliases
    )

    # Combine 2021-22..2025-26 history + 2026-27 completed GWs + upcoming next_gw rows.
    base_hist = load_history(raw_dir=raw_dir)
    base_targets = _load_event_targets(raw_dir=raw_dir)

    upcoming_meta = upcoming_df[
        ["season", "gameweek", "date", "player_key", "web_name", "now_cost_m", "status", "chance_next", "availability"]
    ].drop_duplicates(subset=["season", "gameweek", "date", "player_key"])

    common_cols = [
        "season", "gameweek", "date", "player_key", "player_id", "player_name",
        "position", "team", "opponent", "was_home", "minutes", "total_points",
        "goals_scored", "assists", "goals_conceded", "starts",
    ]
    combined_hist = pd.concat(
        [base_hist[common_cols], live_hist[common_cols], upcoming_df[common_cols]],
        ignore_index=True,
    )

    # Build strictly causal shift(1) features sorted by kickoff_time (always rebuilt fresh).
    feat_all = build_features(combined_hist)
    feature_cols = get_feature_columns(feat_all)

    all_targets = pd.concat([base_targets, live_targets], ignore_index=True).drop_duplicates(
        subset=["season", "gameweek", "date", "player_key"]
    )

    is_upcoming = (feat_all["season"] == LIVE_SEASON) & (feat_all["gameweek"] == next_gw)
    train_feat = feat_all[~is_upcoming].merge(
        all_targets,
        on=["season", "gameweek", "date", "player_key"],
        how="inner",
    )
    train_feat = _compute_actual_core_and_other_points(train_feat)
    train_feat["minutes_class"] = assign_minutes_class(train_feat["minutes"])

    pred_feat = feat_all[is_upcoming].copy().reset_index(drop=True)
    pred_feat = pred_feat.merge(
        upcoming_meta,
        on=["season", "gameweek", "date", "player_key"],
        how="left",
    )

    models_bundle, model_meta = fit_or_load_live_models(
        root=root,
        train_feat=train_feat,
        feature_cols=feature_cols,
        cutoff_gw=cutoff_gw,
        retrain=retrain,
        use_cache=use_cache,
    )
    pred_feat = score_with_live_models(pred_feat, models_bundle)

    pred_feat["fixture_label"] = np.where(
        pred_feat["was_home"].astype(bool),
        "H vs " + pred_feat["opponent"].astype(str),
        "A vs " + pred_feat["opponent"].astype(str),
    )

    # Sum expected points across fixtures if a player has a DGW.
    out = (
        pred_feat.groupby(
            ["player_key", "web_name", "position", "team", "now_cost_m", "status", "chance_next"],
            as_index=False,
            dropna=False,
        )
        .agg(
            fixtures=("fixture_label", lambda s: ", ".join(s)),
            expected_minutes=("expected_minutes", "sum"),
            expected_points_core=("expected_points_core", "sum"),
            ep_other_points=("ep_other_points", "sum"),
            expected_points=("expected_points_total", "sum"),
        )
        .sort_values(["expected_points", "expected_minutes", "web_name"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    return next_gw, (out.head(top_n) if top_n > 0 else out), model_meta


def predict_next_gameweek_ml(
    root: Path,
    top_n: int = 20,
    force_refresh: bool = False,
    *,
    retrain: bool = False,
    use_cache: bool = True,
) -> tuple[int, pd.DataFrame]:
    """Train/load the full ML pipeline on all past matches and predict the next gameweek."""
    next_gw, df, _ = predict_next_gameweek_ml_with_meta(
        root=root,
        top_n=top_n,
        force_refresh=force_refresh,
        retrain=retrain,
        use_cache=use_cache,
    )
    return next_gw, df


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Predict next gameweek expected points using the trained ML pipeline."
    )
    parser.add_argument("--top", type=int, default=20, help="Number of top players to print.")
    parser.add_argument(
        "--squad",
        action="store_true",
        help="Also print top 5 DEF, top 5 MID, top 5 FWD, and top 15 overall.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-fetch bootstrap-static and fixtures from the FPL API.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining live models and overwrite models/live/ cache.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Skip loading from and saving to models/live/ cache.",
    )
    args = parser.parse_args()

    try:
        top_req = 0 if args.squad else args.top
        next_gw, df = predict_next_gameweek_ml(
            root,
            top_n=top_req,
            force_refresh=args.refresh,
            retrain=args.retrain,
            use_cache=not args.no_cache,
        )
    except (FileNotFoundError, ValueError, KeyError, requests.RequestException) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    cols = [
        "web_name",
        "position",
        "team",
        "fixtures",
        "now_cost_m",
        "status",
        "expected_minutes",
        "expected_points_core",
        "ep_other_points",
        "expected_points",
    ]
    fmt = {
        "now_cost_m": "{:.1f}".format,
        "expected_minutes": "{:.1f}".format,
        "expected_points_core": "{:.2f}".format,
        "ep_other_points": "{:.2f}".format,
        "expected_points": "{:.2f}".format,
    }

    if args.squad:
        print(f"\n=== Trained ML Pipeline Predictions: {LIVE_SEASON} GW {next_gw} ===")
        for pos in ("DEF", "MID", "FWD"):
            print(f"\nTop 5 {pos}:")
            print(df[df["position"] == pos].head(5)[cols].to_string(index=False, formatters=fmt))
        print("\nTop 15 Overall:")
        print(df.head(15)[cols].to_string(index=False, formatters=fmt))
    else:
        print(f"\nNext Gameweek: {LIVE_SEASON} GW {next_gw} (top {len(df)} by trained ML expected_points)\n")
        print(df.head(args.top)[cols].to_string(index=False, formatters=fmt))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
