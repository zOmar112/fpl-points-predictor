"""Stage 9A: Immutable pre-deadline prediction ledger, post-GW scoring, and forward accuracy summary."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Allow running directly as `python src/ledger.py ...` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.event_models import (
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
from src.minutes_model import assign_minutes_class
from src.play_live import (
    _build_upcoming_rows_for_gw,
    _load_api_bootstrap_and_fixtures,
    get_event_by_gw,
    parse_utc_timestamp,
    resolve_target_gameweek,
)
from src.predict import (
    BOOTSTRAP_URL,
    EVENT_LIVE_URL,
    LIVE_SEASON,
    USER_AGENT,
    _build_live_season_rows,
    _fetch_cached_json,
    find_next_gameweek,
    fit_or_load_live_models,
    predict_next_gameweek_ml_with_meta,
    score_with_live_models,
)

BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_SEED = 42
MIN_GWS_FOR_CI = 8
PRECISION_POINTS_THRESHOLD = 5.0


def ledger_csv_path(root: Path, gw: int) -> Path:
    return root / "results" / "live_log" / f"ledger_gw{int(gw)}.csv"


def ledger_scored_csv_path(root: Path, gw: int) -> Path:
    return root / "results" / "live_log" / f"ledger_scored_gw{int(gw)}.csv"


def ledger_summary_json_path(root: Path) -> Path:
    return root / "results" / "live_log" / "ledger_summary.json"


def get_git_commit_short(root: Path) -> str:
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


def _predict_live_full_for_gw(
    root: Path,
    bootstrap: Mapping[str, Any],
    fixtures: Sequence[Mapping[str, Any]],
    target_gw: int,
    session: requests.Session,
    refresh: bool,
    aliases: dict[str, str],
    *,
    retrain: bool = False,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict[str, float], int, dict[str, Any]]:
    """Return `(model_df, last5_map, training_cutoff_gw, model_meta)`."""
    raw_dir = root / "data" / "raw"
    cache_dir = root / "data" / "live_cache" / LIVE_SEASON

    finished_gws = sorted(
        int(ev["id"])
        for ev in bootstrap.get("events", [])
        if ev.get("finished", False) and int(ev["id"]) < int(target_gw)
    )
    training_cutoff_gw = max(finished_gws) if finished_gws else 0

    fixtures_next_gw = find_next_gameweek(list(fixtures))
    if int(target_gw) == fixtures_next_gw and training_cutoff_gw == int(target_gw) - 1:
        _, model_df, model_meta = predict_next_gameweek_ml_with_meta(
            root,
            top_n=0,
            force_refresh=refresh,
            retrain=retrain,
            use_cache=use_cache,
        )
    else:
        model_df, model_meta = _predict_mid_gw_with_minutes(
            root=root,
            bootstrap=bootstrap,
            fixtures=fixtures,
            target_gw=int(target_gw),
            last_finished_gw=training_cutoff_gw,
            session=session,
            aliases=aliases,
            retrain=retrain,
            use_cache=use_cache,
        )

    # Causal Last-5-GW average baseline (points_roll_5 summed over target_gw fixtures).
    live_hist, _, _ = _build_live_season_rows(
        dict(bootstrap), list(fixtures), training_cutoff_gw + 1, cache_dir, session, aliases
    )
    upcoming_df = _build_upcoming_rows_for_gw(bootstrap, fixtures, int(target_gw), aliases)
    base_hist = load_history(raw_dir=raw_dir)
    common_cols = [
        "season", "gameweek", "date", "player_key", "player_id", "player_name",
        "position", "team", "opponent", "was_home", "minutes", "total_points",
        "goals_scored", "assists", "goals_conceded", "starts",
    ]
    parts = [base_hist[common_cols]]
    if not live_hist.empty:
        parts.append(live_hist[common_cols])
    if not upcoming_df.empty:
        parts.append(upcoming_df[common_cols])
    combined = pd.concat(parts, ignore_index=True)
    feat_all = build_features(combined)
    is_target = (feat_all["season"] == LIVE_SEASON) & (feat_all["gameweek"] == int(target_gw))
    l5_series = feat_all[is_target].groupby("player_key")["points_roll_5"].sum()
    last5_map = {str(k): float(v) for k, v in l5_series.items()}
    return model_df, last5_map, training_cutoff_gw, model_meta


def _predict_mid_gw_with_minutes(
    root: Path,
    bootstrap: Mapping[str, Any],
    fixtures: Sequence[Mapping[str, Any]],
    target_gw: int,
    last_finished_gw: int,
    session: requests.Session,
    aliases: dict[str, str],
    *,
    retrain: bool = False,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train/load exact predict.py ML pipeline on finished GWs (<= last_finished_gw) returning xPts + xMin."""
    raw_dir = root / "data" / "raw"
    cache_dir = root / "data" / "live_cache" / LIVE_SEASON

    live_hist, live_targets, _ = _build_live_season_rows(
        dict(bootstrap), list(fixtures), last_finished_gw + 1, cache_dir, session, aliases
    )
    upcoming_df = _build_upcoming_rows_for_gw(bootstrap, fixtures, target_gw, aliases)
    if upcoming_df.empty:
        return pd.DataFrame(columns=["player_key", "expected_points", "expected_minutes", "fixtures"]), {}

    base_hist = load_history(raw_dir=raw_dir)
    base_targets = _load_event_targets(raw_dir=raw_dir)
    upcoming_meta = upcoming_df[
        ["season", "gameweek", "date", "player_key", "availability"]
    ].drop_duplicates(subset=["season", "gameweek", "date", "player_key"])

    common_cols = [
        "season", "gameweek", "date", "player_key", "player_id", "player_name",
        "position", "team", "opponent", "was_home", "minutes", "total_points",
        "goals_scored", "assists", "goals_conceded", "starts",
    ]
    parts = [base_hist[common_cols]]
    if not live_hist.empty:
        parts.append(live_hist[common_cols])
    parts.append(upcoming_df[common_cols])
    combined_hist = pd.concat(parts, ignore_index=True)

    feat_all = build_features(combined_hist)
    feature_cols = get_feature_columns(feat_all)
    all_targets = pd.concat([base_targets, live_targets], ignore_index=True).drop_duplicates(
        subset=["season", "gameweek", "date", "player_key"]
    )

    is_upcoming = (feat_all["season"] == LIVE_SEASON) & (feat_all["gameweek"] == target_gw)
    train_feat = feat_all[~is_upcoming].merge(
        all_targets, on=["season", "gameweek", "date", "player_key"], how="inner"
    )
    train_feat = _compute_actual_core_and_other_points(train_feat)
    train_feat["minutes_class"] = assign_minutes_class(train_feat["minutes"])

    pred_feat = feat_all[is_upcoming].copy().reset_index(drop=True).merge(
        upcoming_meta, on=["season", "gameweek", "date", "player_key"], how="left"
    )

    models_bundle, model_meta = fit_or_load_live_models(
        root=root,
        train_feat=train_feat,
        feature_cols=feature_cols,
        cutoff_gw=last_finished_gw,
        retrain=retrain,
        use_cache=use_cache,
    )
    pred_feat = score_with_live_models(pred_feat, models_bundle)
    pred_feat["fixture_label"] = np.where(
        pred_feat["was_home"].astype(bool),
        "H vs " + pred_feat["opponent"].astype(str),
        "A vs " + pred_feat["opponent"].astype(str),
    )
    out = (
        pred_feat.groupby("player_key", as_index=False)
        .agg(
            fixtures=("fixture_label", lambda s: ", ".join(s)),
            expected_minutes=("expected_minutes", "sum"),
            expected_points=("expected_points_total", "sum"),
        )
    )
    return out, model_meta


# ---------------------------------------------------------------------------
# Command 1: record
# ---------------------------------------------------------------------------


def cmd_record(
    root: Path,
    gw: int | None = None,
    refresh: bool = False,
    output_path: Path | None = None,
    dry_run: bool = False,
    *,
    bootstrap: Mapping[str, Any] | None = None,
    fixtures: Sequence[Mapping[str, Any]] | None = None,
    precomputed_df: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
    training_cutoff_gw: int | None = None,
    model_meta: Mapping[str, Any] | None = None,
    retrain: bool = False,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Record an immutable pre-deadline prediction ledger for target GW `gw`."""
    session = None
    if bootstrap is None or fixtures is None:
        bootstrap, fixtures, session = _load_api_bootstrap_and_fixtures(root, refresh=refresh)

    now = now_utc or datetime.now(timezone.utc)
    target_gw = resolve_target_gameweek(bootstrap, now_utc=now, explicit_gw=gw)
    ev = get_event_by_gw(bootstrap, target_gw)
    deadline_str = str(ev["deadline_time"])
    deadline_dt = parse_utc_timestamp(deadline_str)

    if now >= deadline_dt:
        raise RuntimeError(
            f"Refusing to record ledger for GW {target_gw}: deadline ({deadline_str}) has passed "
            f"(now UTC: {now.isoformat()})."
        )

    dest = output_path if output_path is not None else ledger_csv_path(root, target_gw)
    if not dry_run and dest.is_file():
        raise FileExistsError(
            f"Ledger file for GW {target_gw} already exists and is immutable: {dest}"
        )

    aliases = load_player_aliases(root / "data" / "player_aliases.csv")
    team_by_id = {int(t["id"]): str(t["name"]) for t in bootstrap["teams"]}

    # Count target GW fixtures and build readable fixture labels per team
    team_fix_labels: dict[int, list[str]] = {}
    for f in fixtures:
        if f.get("event") == target_gw:
            th, ta = int(f["team_h"]), int(f["team_a"])
            team_fix_labels.setdefault(th, []).append(f"H vs {team_by_id.get(ta, str(ta))}")
            team_fix_labels.setdefault(ta, []).append(f"A vs {team_by_id.get(th, str(th))}")

    resolved_model_meta: dict[str, Any] = dict(model_meta) if model_meta is not None else {}
    if precomputed_df is not None:
        preds_lookup = precomputed_df.set_index("player_key").to_dict(orient="index")
        cutoff_gw = (
            int(training_cutoff_gw)
            if training_cutoff_gw is not None
            else max(
                (int(e["id"]) for e in bootstrap.get("events", []) if e.get("finished") and int(e["id"]) < target_gw),
                default=0,
            )
        )
    else:
        own_sess = session is None
        sess = session or requests.Session()
        sess.headers.setdefault("User-Agent", USER_AGENT)
        try:
            model_df, last5_map, cutoff_gw, live_model_meta = _predict_live_full_for_gw(
                root=root,
                bootstrap=bootstrap,
                fixtures=fixtures,
                target_gw=target_gw,
                session=sess,
                refresh=refresh,
                aliases=aliases,
                retrain=retrain,
                use_cache=use_cache,
            )
            resolved_model_meta = dict(live_model_meta)
        finally:
            if own_sess:
                sess.close()
        preds_lookup = {}
        for r in model_df.to_dict("records"):
            pk = str(r["player_key"])
            preds_lookup[pk] = {
                "expected_points_total": float(r["expected_points"]),
                "expected_minutes": float(r["expected_minutes"]),
                "last5_baseline": float(last5_map.get(pk, 0.0)),
            }
        for pk, l5v in last5_map.items():
            if pk not in preds_lookup:
                preds_lookup[pk] = {
                    "expected_points_total": 0.0,
                    "expected_minutes": 0.0,
                    "last5_baseline": float(l5v),
                }

    git_hash = get_git_commit_short(root)
    rows: list[dict[str, Any]] = []
    for el in bootstrap["elements"]:
        pos = ELEMENT_TYPE_TO_POSITION.get(int(el["element_type"]))
        if pos is None:
            continue
        full_name = f"{el.get('first_name', '')} {el.get('second_name', '')}".strip()
        pk = make_player_key(full_name, aliases=aliases)
        team_id = int(el["team"])
        team_name = team_by_id.get(team_id, str(team_id))
        fix_list = team_fix_labels.get(team_id, [])
        n_fix = len(fix_list)

        p_info = preds_lookup.get(pk, {})
        ep_total = float(p_info.get("expected_points_total", p_info.get("expected_points", 0.0))) if n_fix > 0 else 0.0
        exp_min = float(p_info.get("expected_minutes", 0.0)) if n_fix > 0 else 0.0
        l5_val = float(p_info.get("last5_baseline", p_info.get("last5_pred", 0.0))) if n_fix > 0 else 0.0

        chance = el.get("chance_of_playing_next_round")
        rows.append(
            {
                "element_id": int(el["id"]),
                "player_key": pk,
                "player": str(el.get("web_name", full_name)),
                "player_name": full_name,
                "team": team_name,
                "position": pos,
                "price": round(float(el.get("now_cost") or 0) / 10.0, 1),
                "n_fixtures": int(n_fix),
                "fixtures": ", ".join(fix_list) if fix_list else "BGW",
                "expected_points_total": round(ep_total, 4),
                "expected_minutes": round(exp_min, 2),
                "last5_baseline": round(l5_val, 4),
                "status": str(el.get("status", "a")),
                "chance_of_playing": np.nan if chance is None else float(chance),
                "news": str(el.get("news") or ""),
                "gameweek": int(target_gw),
                "season": LIVE_SEASON,
                "deadline_time_utc": deadline_str,
                "timestamp_utc": now.isoformat(),
                "training_cutoff_gw": int(cutoff_gw),
                "git_commit": git_hash,
                "model_cutoff_gw": int(resolved_model_meta.get("training_cutoff_gw", cutoff_gw)),
                "model_trained_at": str(resolved_model_meta.get("trained_at", "")),
                "model_data_hash": str(resolved_model_meta.get("training_data_hash", "")),
                "model_feature_hash": str(resolved_model_meta.get("feature_columns_hash", "")),
            }
        )

    ledger_df = (
        pd.DataFrame(rows)
        .sort_values(["expected_points_total", "expected_minutes", "element_id"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    if not dry_run:
        dest.parent.mkdir(parents=True, exist_ok=True)
        ledger_df.to_csv(dest, index=False)
        print(f"Recorded GW {target_gw} ledger ({len(ledger_df)} players) -> {dest}")
    else:
        print(f"[DRY RUN] Built GW {target_gw} ledger ({len(ledger_df)} players; not saved to results/live_log/)")

    return ledger_df


# ---------------------------------------------------------------------------
# Command 2: score
# ---------------------------------------------------------------------------


def cmd_score(
    root: Path,
    gw: int,
    refresh: bool = True,
    *,
    bootstrap: Mapping[str, Any] | None = None,
    live_event_data: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Score a finished GW ledger by joining actual points & minutes on element_id."""
    src_path = ledger_csv_path(root, gw)
    if not src_path.is_file():
        raise FileNotFoundError(f"Ledger file not found for GW {gw}: {src_path}")

    cache_dir = root / "data" / "live_cache" / LIVE_SEASON
    session = None
    if bootstrap is None or live_event_data is None:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
    if bootstrap is None:
        assert session is not None
        bootstrap = _fetch_cached_json(
            session, BOOTSTRAP_URL, cache_dir / "bootstrap_static.json", force=refresh
        )

    ev = get_event_by_gw(bootstrap, gw)
    if not bool(ev.get("finished", False)):
        raise RuntimeError(f"Refusing to score GW {gw}: events[{gw}].finished is False.")

    if live_event_data is None:
        assert session is not None
        live_event_data = _fetch_cached_json(
            session,
            EVENT_LIVE_URL.format(gw=gw),
            cache_dir / f"event_{gw}_live.json",
            force=refresh,
        )

    ledger_df = pd.read_csv(src_path)
    # Exclude players with no fixture in this gameweek!
    if "n_fixtures" in ledger_df.columns:
        ledger_df = ledger_df[ledger_df["n_fixtures"].astype(int) > 0].copy()

    # Sum actual points & minutes per element_id (handles multi-row DGW payloads cleanly)
    pts_by_el: dict[int, float] = {}
    mins_by_el: dict[int, int] = {}
    for elem in live_event_data.get("elements", []):
        eid = int(elem["id"])
        st = elem.get("stats", {})
        pts_by_el[eid] = pts_by_el.get(eid, 0.0) + float(st.get("total_points", 0.0))
        mins_by_el[eid] = mins_by_el.get(eid, 0) + int(st.get("minutes", 0))

    actual_df = pd.DataFrame(
        [
            {"element_id": eid, "actual_points": pts_by_el[eid], "actual_minutes": mins_by_el[eid]}
            for eid in pts_by_el
        ]
    )
    scored = ledger_df.merge(actual_df, on="element_id", how="left")
    scored["actual_points"] = scored["actual_points"].fillna(0.0).astype(float)
    scored["actual_minutes"] = scored["actual_minutes"].fillna(0).astype(int)
    now = now_utc or datetime.now(timezone.utc)
    scored["scored_at_utc"] = now.isoformat()

    dest = ledger_scored_csv_path(root, gw)
    dest.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(dest, index=False)
    print(f"Scored GW {gw} ({len(scored)} players with fixtures) -> {dest}")
    return scored


# ---------------------------------------------------------------------------
# Command 3: summary
# ---------------------------------------------------------------------------


def _block_bootstrap_rmse_diff(
    blocks: Sequence[tuple[int, float, float]],
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Gameweek block bootstrap for RMSE(model) - RMSE(baseline)."""
    arr = np.asarray(blocks, dtype=float)
    n_blocks = len(arr)
    point = float(np.sqrt(arr[:, 1].sum() / arr[:, 0].sum()) - np.sqrt(arr[:, 2].sum() / arr[:, 0].sum()))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        s = arr[idx]
        tot = s[:, 0].sum()
        diffs[i] = np.sqrt(s[:, 1].sum() / tot) - np.sqrt(s[:, 2].sum() / tot)
    lo, hi = [float(x) for x in np.percentile(diffs, [2.5, 97.5])]
    return {
        "rmse_diff_model_minus_baseline": point,
        "ci_95_low": lo,
        "ci_95_high": hi,
        "n_gws": int(n_blocks),
        "n_bootstrap": int(n_bootstrap),
    }


def compute_ledger_summary(
    scored_frames: Mapping[int, pd.DataFrame],
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute forward-test accuracy summary across scored GWs on active rows (actual_minutes > 0)."""
    gws = sorted(int(g) for g in scored_frames.keys())
    if not gws:
        return {
            "has_data": False,
            "n_gws": 0,
            "n_active_rows": 0,
            "per_gw": [],
            "cumulative": None,
            "bootstrap_ci": None,
            "status_message": "not enough gameweeks yet",
        }

    per_gw_rows: list[dict[str, Any]] = []
    all_active_parts: list[pd.DataFrame] = []
    rmse_blocks: list[tuple[int, float, float]] = []

    m_spears: list[float] = []
    b_spears: list[float] = []
    m_p10s: list[float] = []
    b_p10s: list[float] = []
    m_t15s: list[float] = []
    b_t15s: list[float] = []

    for gw in gws:
        df = scored_frames[gw].copy()
        active = df[df["actual_minutes"].astype(int) > 0].copy()
        if active.empty:
            continue
        all_active_parts.append(active)

        y = active["actual_points"].to_numpy(dtype=float)
        pm = active["expected_points_total"].to_numpy(dtype=float)
        pb = active["last5_baseline"].to_numpy(dtype=float)

        m_rmse = float(root_mean_squared_error(y, pm))
        b_rmse = float(root_mean_squared_error(y, pb))
        m_mae = float(mean_absolute_error(y, pm))
        b_mae = float(mean_absolute_error(y, pb))
        rmse_blocks.append((len(y), float(np.sum((y - pm) ** 2)), float(np.sum((y - pb) ** 2))))

        def _spearman(s_pred: pd.Series, s_true: pd.Series) -> float | None:
            if len(s_true) < 3 or s_pred.nunique() <= 1 or s_true.nunique() <= 1:
                return None
            val = float(s_true.corr(s_pred, method="spearman"))
            return None if np.isnan(val) else val

        ms = _spearman(active["expected_points_total"], active["actual_points"])
        bs = _spearman(active["last5_baseline"], active["actual_points"])
        if ms is not None:
            m_spears.append(ms)
        if bs is not None:
            b_spears.append(bs)

        k10 = min(10, len(active))
        m_top10 = active.sort_values(["expected_points_total", "element_id"], ascending=[False, True]).head(k10)
        b_top10 = active.sort_values(["last5_baseline", "element_id"], ascending=[False, True]).head(k10)
        m_p10 = float((m_top10["actual_points"] >= PRECISION_POINTS_THRESHOLD).mean())
        b_p10 = float((b_top10["actual_points"] >= PRECISION_POINTS_THRESHOLD).mean())
        m_p10s.append(m_p10)
        b_p10s.append(b_p10)

        k15 = min(15, len(active))
        m_top15 = active.sort_values(["expected_points_total", "element_id"], ascending=[False, True]).head(k15)
        b_top15 = active.sort_values(["last5_baseline", "element_id"], ascending=[False, True]).head(k15)
        m_t15 = float(m_top15["actual_points"].mean())
        b_t15 = float(b_top15["actual_points"].mean())
        m_t15s.append(m_t15)
        b_t15s.append(b_t15)

        per_gw_rows.append(
            {
                "gw": int(gw),
                "n_active": int(len(active)),
                "model_rmse": round(m_rmse, 4),
                "baseline_rmse": round(b_rmse, 4),
                "model_mae": round(m_mae, 4),
                "baseline_mae": round(b_mae, 4),
                "model_spearman": round(ms, 4) if ms is not None else None,
                "baseline_spearman": round(bs, 4) if bs is not None else None,
                "model_precision_at_10": round(m_p10, 4),
                "baseline_precision_at_10": round(b_p10, 4),
                "model_top15_mean_actual": round(m_t15, 4),
                "baseline_top15_mean_actual": round(b_t15, 4),
            }
        )

    if not all_active_parts:
        return {
            "has_data": False,
            "n_gws": 0,
            "n_active_rows": 0,
            "per_gw": [],
            "cumulative": None,
            "bootstrap_ci": None,
            "status_message": "not enough gameweeks yet",
        }

    pooled = pd.concat(all_active_parts, ignore_index=True)
    y_all = pooled["actual_points"].to_numpy(dtype=float)
    pm_all = pooled["expected_points_total"].to_numpy(dtype=float)
    pb_all = pooled["last5_baseline"].to_numpy(dtype=float)

    n_scored_gws = len(per_gw_rows)
    cumulative = {
        "n_gws": n_scored_gws,
        "n_active_rows": int(len(pooled)),
        "model_rmse": round(float(root_mean_squared_error(y_all, pm_all)), 4),
        "baseline_rmse": round(float(root_mean_squared_error(y_all, pb_all)), 4),
        "model_mae": round(float(mean_absolute_error(y_all, pm_all)), 4),
        "baseline_mae": round(float(mean_absolute_error(y_all, pb_all)), 4),
        "model_mean_gw_spearman": round(float(np.mean(m_spears)), 4) if m_spears else None,
        "baseline_mean_gw_spearman": round(float(np.mean(b_spears)), 4) if b_spears else None,
        "model_precision_at_10": round(float(np.mean(m_p10s)), 4),
        "baseline_precision_at_10": round(float(np.mean(b_p10s)), 4),
        "model_top15_mean_actual": round(float(np.mean(m_t15s)), 4),
        "baseline_top15_mean_actual": round(float(np.mean(b_t15s)), 4),
    }

    bootstrap_ci = None
    status_message = "not enough gameweeks yet"
    if n_scored_gws >= MIN_GWS_FOR_CI:
        bootstrap_ci = _block_bootstrap_rmse_diff(
            rmse_blocks, n_bootstrap=n_bootstrap, seed=seed
        )
        status_message = (
            f"RMSE diff (model - baseline): {bootstrap_ci['rmse_diff_model_minus_baseline']:+.4f} "
            f"(95% CI [{bootstrap_ci['ci_95_low']:+.4f}, {bootstrap_ci['ci_95_high']:+.4f}], n={n_scored_gws} GWs)"
        )

    return {
        "has_data": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_gws": n_scored_gws,
        "n_active_rows": int(len(pooled)),
        "per_gw": per_gw_rows,
        "cumulative": cumulative,
        "bootstrap_ci": bootstrap_ci,
        "status_message": status_message,
    }


def cmd_summary(root: Path) -> dict[str, Any]:
    """Scan all scored ledger CSVs, write results/live_log/ledger_summary.json, and print summary."""
    log_dir = root / "results" / "live_log"
    scored_frames: dict[int, pd.DataFrame] = {}
    if log_dir.is_dir():
        for p in sorted(log_dir.glob("ledger_scored_gw*.csv")):
            m = re.match(r"^ledger_scored_gw(\d+)\.csv$", p.name)
            if m:
                scored_frames[int(m.group(1))] = pd.read_csv(p)

    summary = compute_ledger_summary(scored_frames)
    out_path = ledger_summary_json_path(root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if not summary["has_data"]:
        print("No scored ledger gameweeks yet.")
        print("not enough gameweeks yet")
    else:
        c = summary["cumulative"]
        print(
            f"Ledger summary ({c['n_gws']} GWs, {c['n_active_rows']} active rows): "
            f"Model RMSE={c['model_rmse']:.4f} vs Last5 RMSE={c['baseline_rmse']:.4f} | "
            f"Model MAE={c['model_mae']:.4f} vs Last5 MAE={c['baseline_mae']:.4f} | "
            f"P@10(5+): {c['model_precision_at_10']:.1%} vs {c['baseline_precision_at_10']:.1%} | "
            f"Top15 mean: {c['model_top15_mean_actual']:.2f} vs {c['baseline_top15_mean_actual']:.2f}"
        )
        print(summary["status_message"])
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Forward-test prediction ledger (record / score / summary).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("record", help="Record immutable pre-deadline predictions for a GW.")
    p_rec.add_argument("--gw", type=int, default=None, help="Target gameweek (default: next upcoming).")
    p_rec.add_argument("--refresh", action="store_true", help="Refresh live API cache before predicting.")
    p_rec.add_argument("--retrain", action="store_true", help="Force retraining live models and overwrite cache.")
    p_rec.add_argument("--no-cache", action="store_true", help="Skip loading from and saving to models/live/.")
    p_rec.add_argument("--dry-run", action="store_true", help="Compute without writing to results/live_log/.")

    p_sc = sub.add_parser("score", help="Score a finished gameweek ledger against API live results.")
    p_sc.add_argument("--gw", type=int, required=True, help="Finished gameweek to score.")
    p_sc.add_argument("--no-refresh", action="store_true", help="Use cached live event JSON.")

    sub.add_parser("summary", help="Compute forward accuracy summary across all scored GWs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        if args.command == "record":
            cmd_record(
                root,
                gw=args.gw,
                refresh=args.refresh,
                dry_run=args.dry_run,
                retrain=args.retrain,
                use_cache=not args.no_cache,
            )
        elif args.command == "score":
            cmd_score(root, gw=args.gw, refresh=not args.no_refresh)
        elif args.command == "summary":
            cmd_summary(root)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError, requests.RequestException) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
