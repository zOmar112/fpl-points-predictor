"""Stage 7c: Live paper-trading ('play along') forward-test agent for FPL 2026-27.

Reuses src/fpl_rules.py, src/simulate.py MILP/transfer solvers, and src/predict.py
without modifying their behavior. Decisions are logged strictly BEFORE the GW deadline
and settled strictly AFTER the GW is marked finished in the FPL API.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier

# Allow running directly as `python src/play_live.py ...` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import fpl_rules as rules
from src import scoring_rules
from src.event_models import (
    POSITIONS,
    _compute_actual_core_and_other_points,
    _fit_clean_sheet_model,
    _fit_rate_model,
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
from src.predict import (
    BOOTSTRAP_URL,
    EVENT_LIVE_URL,
    FIXTURES_URL,
    LIVE_SEASON,
    USER_AGENT,
    _availability_factor,
    _build_live_season_rows,
    _fetch_cached_json,
    find_next_gameweek,
    fit_or_load_live_models,
    predict_next_gameweek_ml,
    score_with_live_models,
)
from src.simulate import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    DECISION_COLUMNS,
    TransferPlan,
    paired_bootstrap_gw_diff,
    select_starting_xi,
    solve_initial_squad_milp,
    solve_transfer_plan_milp,
)

AGENT_CHOICES: tuple[str, ...] = ("model", "last5", "notransfers")
UNAVAILABLE_STATUSES: frozenset[str] = frozenset({"i", "s", "u"})
MIN_GWS_FOR_CI: int = 8
ENTRY_HISTORY_URL = "https://fantasy.premierleague.com/api/entry/{entry_id}/history/"
ENTRY_PICKS_URL = "https://fantasy.premierleague.com/api/entry/{entry_id}/event/{gw}/picks/"
NOISE_WARNING = "Few gameweeks = mostly noise"


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def state_path_for_agent(root: Path, agent: str) -> Path:
    """Return git-tracked JSON state file path for `agent`."""
    if agent == "model":
        return root / "live_state" / "state.json"
    if agent == "last5":
        return root / "live_state" / "shadow_last5.json"
    if agent == "notransfers":
        return root / "live_state" / "shadow_notransfers.json"
    raise ValueError(f"Unknown agent '{agent}'; expected one of {AGENT_CHOICES}")


def decision_log_path(root: Path, gw: int, agent: str = "model") -> Path:
    """Return append-only decision log path for `agent` and GW `gw`."""
    if agent == "model":
        return root / "results" / "live_log" / f"decision_gw{int(gw)}.json"
    if agent in ("last5", "notransfers"):
        return root / "results" / "live_log" / f"decision_{agent}_gw{int(gw)}.json"
    raise ValueError(f"Unknown agent '{agent}'; expected one of {AGENT_CHOICES}")


def settle_log_path(root: Path, gw: int, agent: str = "model") -> Path:
    """Return settlement log path for `agent` and GW `gw`."""
    if agent == "model":
        return root / "results" / "live_log" / f"settle_gw{int(gw)}.json"
    if agent in ("last5", "notransfers"):
        return root / "results" / "live_log" / f"settle_{agent}_gw{int(gw)}.json"
    raise ValueError(f"Unknown agent '{agent}'; expected one of {AGENT_CHOICES}")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# API / event / availability helpers
# ---------------------------------------------------------------------------


def parse_utc_timestamp(ts: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string (including trailing 'Z')."""
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc)


def get_event_by_gw(bootstrap: Mapping[str, Any], gw: int) -> dict[str, Any]:
    """Return the bootstrap events[] record for gameweek `gw`."""
    for ev in bootstrap.get("events", []):
        if int(ev["id"]) == int(gw):
            return dict(ev)
    raise ValueError(f"Gameweek {gw} not found in bootstrap events.")


def resolve_target_gameweek(
    bootstrap: Mapping[str, Any],
    now_utc: datetime | None = None,
    explicit_gw: int | None = None,
) -> int:
    """Determine the next upcoming gameweek from bootstrap events[]."""
    if explicit_gw is not None:
        return int(explicit_gw)
    events = bootstrap.get("events", [])
    for ev in events:
        if ev.get("is_next"):
            return int(ev["id"])
    now = now_utc or datetime.now(timezone.utc)
    upcoming = [
        int(ev["id"])
        for ev in events
        if ev.get("deadline_time") and parse_utc_timestamp(ev["deadline_time"]) > now
    ]
    if upcoming:
        return min(upcoming)
    unfinished = [int(ev["id"]) for ev in events if not ev.get("finished", False)]
    if unfinished:
        return min(unfinished)
    raise ValueError("Could not determine target gameweek from bootstrap events.")


def is_player_available(status: str | None, chance_of_playing: Any) -> bool:
    """Return False if player is flagged unavailable (status i/s/u or chance_of_playing == 0)."""
    st = str(status or "a").strip().lower()
    if st in UNAVAILABLE_STATUSES:
        return False
    if chance_of_playing is not None and not pd.isna(chance_of_playing):
        try:
            if float(chance_of_playing) <= 0.0:
                return False
        except (TypeError, ValueError):
            pass
    return True


def _load_api_bootstrap_and_fixtures(
    root: Path,
    refresh: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], requests.Session]:
    """Fetch or read cached 2026-27 bootstrap_static.json and fixtures.json."""
    cache_dir = root / "data" / "live_cache" / LIVE_SEASON
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    bootstrap = _fetch_cached_json(
        session, BOOTSTRAP_URL, cache_dir / "bootstrap_static.json", force=refresh
    )
    fixtures = _fetch_cached_json(
        session, FIXTURES_URL, cache_dir / "fixtures.json", force=refresh
    )
    return bootstrap, fixtures, session


def build_live_candidate_table(
    root: Path,
    bootstrap: Mapping[str, Any],
    fixtures: Sequence[Mapping[str, Any]],
    target_gw: int,
    session: requests.Session | None = None,
    refresh: bool = False,
    precomputed_preds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build full candidate table for `target_gw` with both model xPts and Last5 avg.

    - Reuses `predict.py` directly when `target_gw == find_next_gameweek(fixtures)` and no
      override is supplied.
    - When a prior GW is currently mid-match (`find_next_gameweek(fixtures) < target_gw`),
      uses strictly finished GWs (`events[g].finished == True`) so no partial GW data leaks.
    - Every player in `bootstrap["elements"]` is included so owned blank-GW or unavailable
      players always have accurate current prices (`value`), `playable`, and `available` flags.
    """
    aliases = load_player_aliases(root / "data" / "player_aliases.csv")
    team_id_to_name = {int(t["id"]): str(t["name"]) for t in bootstrap["teams"]}

    # Count target_gw fixtures per team (DGW / SGW / BGW)
    gw_fixtures = [f for f in fixtures if f.get("event") == target_gw]
    team_gw_fixture_count: dict[int, int] = {}
    for f in gw_fixtures:
        th, ta = int(f["team_h"]), int(f["team_a"])
        team_gw_fixture_count[th] = team_gw_fixture_count.get(th, 0) + 1
        team_gw_fixture_count[ta] = team_gw_fixture_count.get(ta, 0) + 1

    # Build base roster from bootstrap elements
    base_rows: list[dict[str, Any]] = []
    seen_keys: dict[str, int] = {}
    for el in bootstrap["elements"]:
        pos = ELEMENT_TYPE_TO_POSITION.get(int(el["element_type"]))
        if pos is None:
            continue
        full_name = f"{el.get('first_name', '')} {el.get('second_name', '')}".strip()
        pk = make_player_key(full_name, aliases=aliases)
        seen_keys[pk] = seen_keys.get(pk, 0) + 1

    for el in bootstrap["elements"]:
        pos = ELEMENT_TYPE_TO_POSITION.get(int(el["element_type"]))
        if pos is None:
            continue
        full_name = f"{el.get('first_name', '')} {el.get('second_name', '')}".strip()
        team_id = int(el["team"])
        team_name = team_id_to_name.get(team_id, str(team_id))
        pk = make_player_key(full_name, aliases=aliases)
        if seen_keys.get(pk, 0) > 1:
            pk = f"{pk}|{team_name.strip().lower()}"
        n_fix = int(team_gw_fixture_count.get(team_id, 0))
        status = str(el.get("status", "a"))
        chance = el.get("chance_of_playing_next_round")
        avail = is_player_available(status, chance)
        base_rows.append(
            {
                "gameweek": int(target_gw),
                "player_key": pk,
                "element_id": int(el["id"]),
                "web_name": str(el.get("web_name", full_name)),
                "player_name": full_name,
                "position": pos,
                "team": team_name,
                "value": int(el.get("now_cost") or 0),
                "status": status,
                "chance_of_playing_next_round": chance,
                "available": bool(avail),
                "n_fixtures": n_fix,
                "playable": bool(n_fix > 0 and avail),
            }
        )
    roster_df = pd.DataFrame(base_rows)

    if precomputed_preds_df is not None:
        # Offline testing hook: merge precomputed model_xpts and last5_pred directly.
        cols_keep = ["player_key"]
        if "expected_points" in precomputed_preds_df.columns:
            cols_keep.append("expected_points")
        if "last5_pred" in precomputed_preds_df.columns:
            cols_keep.append("last5_pred")
        merged = roster_df.merge(precomputed_preds_df[cols_keep], on="player_key", how="left")
        merged["expected_points"] = merged.get("expected_points", pd.Series(0.0, index=merged.index)).fillna(0.0).astype(float)
        merged["last5_pred"] = merged.get("last5_pred", pd.Series(0.0, index=merged.index)).fillna(0.0).astype(float)
    else:
        own_sess = session is None
        sess = session or requests.Session()
        sess.headers.setdefault("User-Agent", USER_AGENT)
        try:
            model_preds, last5_map = _compute_live_model_and_last5(
                root=root,
                bootstrap=bootstrap,
                fixtures=fixtures,
                target_gw=target_gw,
                session=sess,
                refresh=refresh,
                aliases=aliases,
            )
        finally:
            if own_sess:
                sess.close()

        merged = roster_df.merge(
            model_preds[["player_key", "expected_points"]],
            on="player_key",
            how="left",
        )
        merged["expected_points"] = merged["expected_points"].fillna(0.0).astype(float)
        merged["last5_pred"] = merged["player_key"].map(last5_map).fillna(0.0).astype(float)

    # Zero out scores for unplayable (blank GW or unavailable) players so MILP never promotes them.
    merged.loc[~merged["playable"], "expected_points"] = 0.0
    merged.loc[~merged["playable"], "last5_pred"] = 0.0
    return merged.sort_values("player_key", kind="mergesort").reset_index(drop=True)


def _compute_live_model_and_last5(
    root: Path,
    bootstrap: Mapping[str, Any],
    fixtures: Sequence[Mapping[str, Any]],
    target_gw: int,
    session: requests.Session,
    refresh: bool,
    aliases: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute both trained ML expected_points and causal last-5 average for `target_gw`."""
    raw_dir = root / "data" / "raw"
    cache_dir = root / "data" / "live_cache" / LIVE_SEASON

    # Determine completed GWs strictly finished before target_gw.
    finished_gws = sorted(
        int(ev["id"])
        for ev in bootstrap.get("events", [])
        if ev.get("finished", False) and int(ev["id"]) < target_gw
    )
    last_finished_gw = max(finished_gws) if finished_gws else 0

    # 1. Model predictions: call src.predict.predict_next_gameweek_ml directly when aligned.
    fixtures_next_gw = find_next_gameweek(list(fixtures))
    if target_gw == fixtures_next_gw and last_finished_gw == target_gw - 1:
        _, model_df = predict_next_gameweek_ml(root, top_n=0, force_refresh=refresh)
    else:
        # Mid-GW window (e.g. GW N-1 still in progress while predicting GW N):
        # Train strictly on completed GWs (<= last_finished_gw) and score target_gw fixtures.
        model_df = _predict_specific_gw_ml(
            root=root,
            bootstrap=bootstrap,
            fixtures=fixtures,
            target_gw=target_gw,
            last_finished_gw=last_finished_gw,
            session=session,
            aliases=aliases,
        )

    # 2. Causal Last5 average (points_roll_5 summed over target_gw fixtures, same as backtest).
    live_hist, _, _ = _build_live_season_rows(
        dict(bootstrap), list(fixtures), last_finished_gw + 1, cache_dir, session, aliases
    )
    upcoming_for_target = _build_upcoming_rows_for_gw(bootstrap, fixtures, target_gw, aliases)
    base_hist = load_history(raw_dir=raw_dir)
    common_cols = [
        "season", "gameweek", "date", "player_key", "player_id", "player_name",
        "position", "team", "opponent", "was_home", "minutes", "total_points",
        "goals_scored", "assists", "goals_conceded", "starts",
    ]
    parts = [base_hist[common_cols]]
    if not live_hist.empty:
        parts.append(live_hist[common_cols])
    if not upcoming_for_target.empty:
        parts.append(upcoming_for_target[common_cols])
    combined = pd.concat(parts, ignore_index=True)
    feat_all = build_features(combined)
    is_target = (feat_all["season"] == LIVE_SEASON) & (feat_all["gameweek"] == target_gw)
    target_feat = feat_all[is_target]
    l5_series = target_feat.groupby("player_key")["points_roll_5"].sum()
    last5_map = {str(k): float(v) for k, v in l5_series.items()}
    return model_df, last5_map


def _build_upcoming_rows_for_gw(
    bootstrap: Mapping[str, Any],
    fixtures: Sequence[Mapping[str, Any]],
    target_gw: int,
    aliases: dict[str, str],
) -> pd.DataFrame:
    """Build upcoming fixture rows for `target_gw` (exact schema of predict.py)."""
    team_id_to_name = {int(t["id"]): str(t["name"]) for t in bootstrap["teams"]}
    gw_fixtures = [f for f in fixtures if f.get("event") == target_gw]
    team_fix: dict[int, list[Mapping[str, Any]]] = {}
    for fix in gw_fixtures:
        team_fix.setdefault(int(fix["team_h"]), []).append(fix)
        team_fix.setdefault(int(fix["team_a"]), []).append(fix)

    rows: list[dict[str, Any]] = []
    for p_meta in bootstrap["elements"]:
        team_id = int(p_meta["team"])
        matches = team_fix.get(team_id, [])
        if not matches:
            continue
        pos = ELEMENT_TYPE_TO_POSITION.get(int(p_meta["element_type"]))
        if pos is None:
            continue
        full_name = f"{p_meta.get('first_name', '')} {p_meta.get('second_name', '')}".strip()
        pk = make_player_key(full_name, aliases=aliases)
        team_name = team_id_to_name.get(team_id, str(team_id))
        avail = _availability_factor(dict(p_meta))
        for fix in matches:
            is_home = int(fix["team_h"]) == team_id
            opp_id = int(fix["team_a"]) if is_home else int(fix["team_h"])
            opp_name = team_id_to_name.get(opp_id, str(opp_id))
            kickoff = pd.to_datetime(fix["kickoff_time"], utc=True)
            rows.append(
                {
                    "season": LIVE_SEASON,
                    "gameweek": int(target_gw),
                    "date": kickoff,
                    "player_key": pk,
                    "player_id": pk,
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
    return pd.DataFrame(rows)


def _predict_specific_gw_ml(
    root: Path,
    bootstrap: Mapping[str, Any],
    fixtures: Sequence[Mapping[str, Any]],
    target_gw: int,
    last_finished_gw: int,
    session: requests.Session,
    aliases: dict[str, str],
) -> pd.DataFrame:
    """Train exact predict.py ML pipeline on finished GWs (<= last_finished_gw) and score target_gw."""
    raw_dir = root / "data" / "raw"
    cache_dir = root / "data" / "live_cache" / LIVE_SEASON

    live_hist, live_targets, _ = _build_live_season_rows(
        dict(bootstrap), list(fixtures), last_finished_gw + 1, cache_dir, session, aliases
    )
    upcoming_df = _build_upcoming_rows_for_gw(bootstrap, fixtures, target_gw, aliases)
    if upcoming_df.empty:
        return pd.DataFrame(columns=["player_key", "expected_points"])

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

    models_bundle, _ = fit_or_load_live_models(
        root=root,
        train_feat=train_feat,
        feature_cols=feature_cols,
        cutoff_gw=last_finished_gw,
    )
    pred_feat = score_with_live_models(pred_feat, models_bundle)
    return (
        pred_feat.groupby("player_key", as_index=False)
        .agg(expected_points=("expected_points_total", "sum"))
    )


def _to_decision_df(cand_df: pd.DataFrame, agent: str) -> pd.DataFrame:
    """Map candidate table into exact simulate.py DECISION_COLUMNS format for `agent`."""
    df = cand_df.copy()
    score_col = "last5_pred" if agent == "last5" else "expected_points"
    df["score"] = df[score_col].astype(float)
    return df[list(DECISION_COLUMNS)].copy().sort_values("player_key", kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sub-command 1: init
# ---------------------------------------------------------------------------


def cmd_init(
    root: Path,
    agent: str = "model",
    force: bool = False,
    refresh: bool = False,
    explicit_gw: int | None = None,
    dry_run: bool = False,
    *,
    bootstrap: Mapping[str, Any] | None = None,
    fixtures: Sequence[Mapping[str, Any]] | None = None,
    precomputed_preds_df: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Initialize a 15-player starting squad for the next GW using simulate.py's GW1 MILP."""
    s_path = state_path_for_agent(root, agent)
    if not dry_run and not force and s_path.is_file():
        raise FileExistsError(
            f"State file already exists at {s_path}. Use --force to overwrite."
        )

    session = None
    if bootstrap is None or fixtures is None:
        bootstrap, fixtures, session = _load_api_bootstrap_and_fixtures(root, refresh=refresh)

    now = now_utc or datetime.now(timezone.utc)
    target_gw = resolve_target_gameweek(bootstrap, now_utc=now, explicit_gw=explicit_gw)
    cand_df = build_live_candidate_table(
        root=root,
        bootstrap=bootstrap,
        fixtures=fixtures,
        target_gw=target_gw,
        session=session,
        refresh=refresh,
        precomputed_preds_df=precomputed_preds_df,
    )
    decision_df = _to_decision_df(cand_df, agent=agent)

    # Solve exact same GW1 MILP as the backtest (budget 100.0, 2/5/5/3, max 3/club, valid XI)
    squad_ids, xi_ids, bench_gk, bench_out, cap_id, vc_id, exp_xi, bank_tenths = solve_initial_squad_milp(
        decision_df, budget_tenths=rules.INITIAL_BUDGET_TENTHS
    )

    # Validate squad & lineup strictly with src/fpl_rules.py
    cand_by_key = cand_df.set_index("player_key").to_dict(orient="index")
    pos_map = {p: str(cand_by_key[p]["position"]) for p in squad_ids}
    team_map = {p: str(cand_by_key[p]["team"]) for p in squad_ids}
    purchase_map = {p: int(cand_by_key[p]["value"]) for p in squad_ids}
    rules.validate_squad(
        squad_ids=squad_ids,
        positions_by_id=pos_map,
        teams_by_id=team_map,
        bank_tenths=bank_tenths,
        purchase_prices_tenths=purchase_map,
        check_club_limit=True,
        max_initial_budget_tenths=rules.INITIAL_BUDGET_TENTHS,
    )
    rules.validate_lineup(
        squad_ids=squad_ids,
        xi_ids=xi_ids,
        bench_gk_id=bench_gk,
        bench_outfield_ids=bench_out,
        captain_id=cap_id,
        vice_captain_id=vc_id,
        positions_by_id=pos_map,
    )

    squad_records = [
        {
            "player_key": p,
            "element_id": int(cand_by_key[p]["element_id"]),
            "web_name": str(cand_by_key[p]["web_name"]),
            "player_name": str(cand_by_key[p]["player_name"]),
            "position": str(cand_by_key[p]["position"]),
            "team": str(cand_by_key[p]["team"]),
            "purchase_price_tenths": int(cand_by_key[p]["value"]),
            "current_price_tenths": int(cand_by_key[p]["value"]),
        }
        for p in sorted(
            squad_ids,
            key=lambda k: (rules.POSITION_ORDER.index(str(cand_by_key[k]["position"])), -int(cand_by_key[k]["value"]), k),
        )
    ]

    state: dict[str, Any] = {
        "agent": agent,
        "season": LIVE_SEASON,
        "start_gw": int(target_gw),
        "created_at_utc": now.isoformat(),
        "squad": squad_records,
        "bank_tenths": int(bank_tenths),
        "free_transfers": 0,  # Start GW is free; transitions to 1 FT upon settling start_gw
        "total_points": 0.0,
        "total_hits_count": 0,
        "total_hits_points": 0,
        "history": [],
    }

    if not dry_run:
        _write_json(s_path, state)

    _print_init_summary(state, cand_by_key, xi_ids, bench_gk, bench_out, cap_id, vc_id, exp_xi, dry_run=dry_run)
    return state


def _print_init_summary(
    state: Mapping[str, Any],
    cand_by_key: Mapping[str, Mapping[str, Any]],
    xi_ids: Sequence[str],
    bench_gk: str,
    bench_out: Sequence[str],
    cap_id: str,
    vc_id: str,
    exp_xi: float,
    dry_run: bool = False,
) -> None:
    tag = " [DRY RUN - NOT SAVED]" if dry_run else ""
    cost_m = (rules.INITIAL_BUDGET_TENTHS - int(state["bank_tenths"])) / 10.0
    score_key = "last5_pred" if state["agent"] == "last5" else "expected_points"
    print(
        f"\n=== INIT ({state['agent'].upper()}) — {state['season']} Start GW {state['start_gw']}{tag} ==="
    )
    print(
        f"Paper team (NOT linked to any real FPL account) | "
        f"Squad cost: £{cost_m:.1f}m | Bank: £{state['bank_tenths']/10.0:.1f}m | "
        f"Projected XI + (C): {exp_xi:.2f} xPts"
    )
    xi_set = set(xi_ids)
    print("\nStarting XI:")
    for pos in rules.POSITION_ORDER:
        for rec in state["squad"]:
            pk = rec["player_key"]
            if pk in xi_set and rec["position"] == pos:
                mark = " (C)" if pk == cap_id else (" (V)" if pk == vc_id else "")
                sc = float(cand_by_key[pk][score_key])
                print(
                    f"  {pos:3s} | {rec['web_name']:<16s} | {rec['team']:<14s} | "
                    f"£{rec['purchase_price_tenths']/10.0:4.1f}m | {sc:5.2f} xPts{mark}"
                )
    print("Bench:")
    for idx, pk in enumerate([bench_gk, *bench_out]):
        rec = next(r for r in state["squad"] if r["player_key"] == pk)
        lbl = "GKP" if idx == 0 else f"B{idx} "
        sc = float(cand_by_key[pk][score_key])
        print(
            f"  {lbl} | {rec['web_name']:<16s} | {rec['team']:<14s} | "
            f"£{rec['purchase_price_tenths']/10.0:4.1f}m | {sc:5.2f} xPts"
        )


# ---------------------------------------------------------------------------
# Sub-command 2: decide
# ---------------------------------------------------------------------------


def cmd_decide(
    root: Path,
    agent: str = "model",
    refresh: bool = False,
    explicit_gw: int | None = None,
    dry_run: bool = False,
    *,
    bootstrap: Mapping[str, Any] | None = None,
    fixtures: Sequence[Mapping[str, Any]] | None = None,
    precomputed_preds_df: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
    state_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Make and log an immutable pre-deadline GW decision without modifying state.json."""
    if state_override is not None:
        state = dict(state_override)
    else:
        s_path = state_path_for_agent(root, agent)
        if not s_path.is_file():
            raise FileNotFoundError(
                f"State file not found at {s_path}. Run `python src/play_live.py init --agent {agent}` first."
            )
        state = _read_json(s_path)

    session = None
    if bootstrap is None or fixtures is None:
        bootstrap, fixtures, session = _load_api_bootstrap_and_fixtures(root, refresh=refresh)

    now = now_utc or datetime.now(timezone.utc)
    target_gw = resolve_target_gameweek(bootstrap, now_utc=now, explicit_gw=explicit_gw)
    ev = get_event_by_gw(bootstrap, target_gw)
    deadline_str = str(ev["deadline_time"])
    deadline_dt = parse_utc_timestamp(deadline_str)

    # Strict deadline enforcement: refuse if deadline has passed!
    if now >= deadline_dt:
        raise RuntimeError(
            f"Refusing to decide for GW {target_gw}: deadline ({deadline_str}) has already passed "
            f"(current UTC: {now.isoformat()})."
        )

    # Decisions are immutable: refuse if decision file already exists!
    d_path = decision_log_path(root, target_gw, agent=agent)
    if not dry_run and d_path.is_file():
        raise FileExistsError(
            f"Decision file already exists and is immutable: {d_path}"
        )

    settled_gws = {int(h["gameweek"]) for h in state.get("history", [])}
    if target_gw in settled_gws:
        raise RuntimeError(f"GW {target_gw} is already settled in state.")
    start_gw = int(state["start_gw"])
    if target_gw < start_gw:
        raise ValueError(f"Target GW {target_gw} is earlier than start_gw {start_gw}.")

    cand_df = build_live_candidate_table(
        root=root,
        bootstrap=bootstrap,
        fixtures=fixtures,
        target_gw=target_gw,
        session=session,
        refresh=refresh,
        precomputed_preds_df=precomputed_preds_df,
    )
    decision_df = _to_decision_df(cand_df, agent=agent)

    # Ensure every owned player is present in cand_df / decision_df (carry forward if removed from API)
    cand_by_key = cand_df.set_index("player_key").to_dict(orient="index")
    missing_rows = []
    for rec in state["squad"]:
        pk = rec["player_key"]
        if pk not in cand_by_key:
            row = {
                "gameweek": int(target_gw),
                "player_key": pk,
                "element_id": int(rec["element_id"]),
                "web_name": rec["web_name"],
                "player_name": rec["player_name"],
                "position": rec["position"],
                "team": rec["team"],
                "value": int(rec["current_price_tenths"]),
                "status": "u",
                "chance_of_playing_next_round": 0,
                "available": False,
                "n_fixtures": 0,
                "playable": False,
                "expected_points": 0.0,
                "last5_pred": 0.0,
            }
            missing_rows.append(row)
            cand_by_key[pk] = row
    if missing_rows:
        cand_df = pd.concat([cand_df, pd.DataFrame(missing_rows)], ignore_index=True)
        decision_df = _to_decision_df(cand_df, agent=agent)

    owned_ids = tuple(rec["player_key"] for rec in state["squad"])
    purchase_prices = {rec["player_key"]: int(rec["purchase_price_tenths"]) for rec in state["squad"]}
    bank_before = int(state["bank_tenths"])
    ft_before = int(state["free_transfers"])

    is_initial_gw = (target_gw == start_gw) and (len(settled_gws) == 0)

    # Evaluate 0-transfer baseline (exact XI/bench/captain/vice R0 via simulate.py)
    plan_0 = solve_transfer_plan_milp(
        decision_df=decision_df,
        current_squad_ids=owned_ids,
        purchase_prices=purchase_prices,
        bank_tenths=bank_before,
        free_transfers=ft_before,
        n_transfers=0,
    )
    assert plan_0 is not None

    chosen: TransferPlan = plan_0
    reason: str
    expected_gain = 0.0
    threshold_used = 0.0

    if is_initial_gw:
        ft_after = rules.GW2_INITIAL_FREE_TRANSFERS
        reason = f"Initial start GW {target_gw} lineup from init squad (0 transfers; 1 FT next GW)"
    elif agent == "notransfers":
        ft_after = rules.next_free_transfers(ft_before, 0)
        reason = "NoTransfers shadow agent (0 transfers by rule)"
    else:
        # Apply exact same 1-GW transfer rules & thresholds as src/simulate.py
        team_map = dict(zip(decision_df["player_key"], decision_df["team"]))
        club_counts_0 = Counter(team_map[p] for p in owned_ids)
        club_violation_0 = any(cnt > rules.MAX_PER_CLUB for cnt in club_counts_0.values())

        candidates: list[TransferPlan] = []
        for k in range(1, rules.MAX_TRANSFERS_PER_GW + 1):
            pk_plan = solve_transfer_plan_milp(
                decision_df=decision_df,
                current_squad_ids=owned_ids,
                purchase_prices=purchase_prices,
                bank_tenths=bank_before,
                free_transfers=ft_before,
                n_transfers=k,
            )
            if pk_plan is not None:
                candidates.append(pk_plan)

        if club_violation_0 and candidates:
            chosen = max(candidates, key=lambda p: (p.net_value, -p.n_transfers))
            expected_gain = chosen.expected_xi_points - plan_0.expected_xi_points
            threshold_used = 0.0
            reason = (
                f"Mandatory club-limit fix ({chosen.n_transfers} transfer(s), hit -{chosen.hit_points}): "
                f"expected gain {expected_gain:+.2f} xPts"
            )
        else:
            eligible: list[tuple[TransferPlan, float, float]] = [(plan_0, 0.0, 0.0)]
            best_rejected: tuple[TransferPlan, float, float] | None = None
            for pk_plan in candidates:
                raw_gain = pk_plan.expected_xi_points - plan_0.expected_xi_points
                req_gain = rules.required_transfer_gain(pk_plan.n_transfers, ft_before)
                if raw_gain > req_gain:
                    eligible.append((pk_plan, raw_gain, req_gain))
                else:
                    if best_rejected is None or (raw_gain - req_gain) > (best_rejected[1] - best_rejected[2]):
                        best_rejected = (pk_plan, raw_gain, req_gain)

            chosen, expected_gain, threshold_used = max(
                eligible, key=lambda item: (item[0].net_value, -item[0].n_transfers)
            )
            if chosen.n_transfers == 0:
                if best_rejected is not None:
                    br_plan, br_gain, br_req = best_rejected
                    reason = (
                        f"Hold (0 transfers): best candidate ({br_plan.n_transfers} transfer(s)) "
                        f"gain {br_gain:+.2f} xPts <= threshold {br_req:.2f} xPts"
                    )
                else:
                    reason = "Hold (0 transfers): no improving transfer plan found"
            else:
                n_paid = max(0, chosen.n_transfers - ft_before)
                reason = (
                    f"{chosen.n_transfers} transfer(s) ({min(chosen.n_transfers, ft_before)} free, "
                    f"{n_paid} paid / -{chosen.hit_points} hit): expected gain {expected_gain:+.2f} xPts "
                    f"> threshold {threshold_used:.2f} xPts (net {chosen.net_value - plan_0.net_value:+.2f})"
                )

        ft_after = rules.next_free_transfers(ft_before, chosen.n_transfers)

    # Validate post-decision squad & lineup strictly with src/fpl_rules.py
    pos_map = {p: str(cand_by_key[p]["position"]) for p in chosen.squad_ids}
    team_map_squad = {p: str(cand_by_key[p]["team"]) for p in chosen.squad_ids}
    rules.validate_squad(
        squad_ids=chosen.squad_ids,
        positions_by_id=pos_map,
        teams_by_id=team_map_squad,
        bank_tenths=chosen.bank_tenths_after,
        check_club_limit=(agent != "notransfers"),
    )
    rules.validate_lineup(
        squad_ids=chosen.squad_ids,
        xi_ids=chosen.xi_ids,
        bench_gk_id=chosen.bench_gk_id,
        bench_outfield_ids=chosen.bench_outfield_ids,
        captain_id=chosen.captain_id,
        vice_captain_id=chosen.vice_captain_id,
        positions_by_id=pos_map,
    )

    score_col = "last5_pred" if agent == "last5" else "expected_points"

    transfers_out_log = []
    for p in chosen.transfers_out:
        cur_val = int(cand_by_key[p]["value"])
        pur_val = int(purchase_prices[p])
        sell_val = rules.selling_price_tenths(pur_val, cur_val)
        transfers_out_log.append(
            {
                "player_key": p,
                "element_id": int(cand_by_key[p]["element_id"]),
                "web_name": str(cand_by_key[p]["web_name"]),
                "position": str(cand_by_key[p]["position"]),
                "team": str(cand_by_key[p]["team"]),
                "purchase_price_tenths": pur_val,
                "current_price_tenths": cur_val,
                "selling_price_tenths": sell_val,
                "expected_points": round(float(cand_by_key[p][score_col]), 4),
            }
        )

    transfers_in_log = []
    for p in chosen.transfers_in:
        buy_val = int(cand_by_key[p]["value"])
        transfers_in_log.append(
            {
                "player_key": p,
                "element_id": int(cand_by_key[p]["element_id"]),
                "web_name": str(cand_by_key[p]["web_name"]),
                "position": str(cand_by_key[p]["position"]),
                "team": str(cand_by_key[p]["team"]),
                "buying_price_tenths": buy_val,
                "expected_points": round(float(cand_by_key[p][score_col]), 4),
            }
        )

    # Post-transfer squad snapshot (for exact settlement replay)
    new_purchase_map = {
        p: purchase_prices[p] for p in chosen.squad_ids if p in purchase_prices
    }
    for p in chosen.transfers_in:
        new_purchase_map[p] = int(cand_by_key[p]["value"])

    squad_snapshot = [
        {
            "player_key": p,
            "element_id": int(cand_by_key[p]["element_id"]),
            "web_name": str(cand_by_key[p]["web_name"]),
            "player_name": str(cand_by_key[p]["player_name"]),
            "position": str(cand_by_key[p]["position"]),
            "team": str(cand_by_key[p]["team"]),
            "purchase_price_tenths": int(new_purchase_map[p]),
            "current_price_tenths": int(cand_by_key[p]["value"]),
            "expected_points": round(float(cand_by_key[p][score_col]), 4),
            "available": bool(cand_by_key[p]["available"]),
            "playable": bool(cand_by_key[p]["playable"]),
        }
        for p in sorted(
            chosen.squad_ids,
            key=lambda k: (rules.POSITION_ORDER.index(str(cand_by_key[k]["position"])), -float(cand_by_key[k][score_col]), k),
        )
    ]

    # Top 100 candidate players by scoring input
    top100_df = cand_df.sort_values([score_col, "value", "player_key"], ascending=[False, True, True]).head(100)
    candidates_top_100 = [
        {
            "player_key": str(r["player_key"]),
            "element_id": int(r["element_id"]),
            "web_name": str(r["web_name"]),
            "position": str(r["position"]),
            "team": str(r["team"]),
            "value_tenths": int(r["value"]),
            "expected_points": round(float(r[score_col]), 4),
            "status": str(r["status"]),
            "chance_of_playing_next_round": None
            if pd.isna(r["chance_of_playing_next_round"])
            else float(r["chance_of_playing_next_round"]),
            "available": bool(r["available"]),
            "playable": bool(r["playable"]),
        }
        for r in top100_df.to_dict("records")
    ]

    decision_payload: dict[str, Any] = {
        "timestamp_utc": now.isoformat(),
        "deadline_time_utc": deadline_str,
        "season": LIVE_SEASON,
        "agent": agent,
        "gameweek": int(target_gw),
        "is_initial_gw": bool(is_initial_gw),
        "captain_rule": "R0",
        "transfers_out": transfers_out_log,
        "transfers_in": transfers_in_log,
        "hit_cost": int(chosen.hit_points),
        "free_transfers_before": int(ft_before),
        "free_transfers_after": int(ft_after),
        "bank_tenths_before": int(bank_before),
        "bank_tenths_after": int(chosen.bank_tenths_after),
        "expected_xi_points": round(float(chosen.expected_xi_points), 4),
        "expected_gain_over_hold": round(float(expected_gain), 4),
        "threshold_required": round(float(threshold_used), 4),
        "reason": reason,
        "xi": list(chosen.xi_ids),
        "bench_gk": str(chosen.bench_gk_id),
        "bench_outfield": list(chosen.bench_outfield_ids),
        "captain": str(chosen.captain_id),
        "vice_captain": str(chosen.vice_captain_id),
        "squad": squad_snapshot,
        "candidates_top_100": candidates_top_100,
    }

    if not dry_run:
        _write_json(d_path, decision_payload)

    _print_decision_summary(decision_payload, dry_run=dry_run)
    return decision_payload


def _print_decision_summary(dec: Mapping[str, Any], dry_run: bool = False) -> None:
    tag = " [DRY RUN - NOT SAVED]" if dry_run else ""
    print(
        f"\n=== DECIDE ({str(dec['agent']).upper()}) — {dec['season']} GW {dec['gameweek']}{tag} ==="
    )
    print(f"Logged UTC: {dec['timestamp_utc']} | Deadline UTC: {dec['deadline_time_utc']}")
    print(f"Reason: {dec['reason']}")
    print(
        f"Hit: -{dec['hit_cost']} pts | Bank after: £{dec['bank_tenths_after']/10.0:.1f}m | "
        f"FTs: {dec['free_transfers_before']} -> {dec['free_transfers_after']} | "
        f"Projected XI + (C): {dec['expected_xi_points']:.2f} xPts"
    )
    if dec["transfers_out"]:
        print("Transfers OUT:")
        for t in dec["transfers_out"]:
            print(
                f"  - {t['web_name']} ({t['position']}, {t['team']}) "
                f"sell £{t['selling_price_tenths']/10.0:.1f}m | {t['expected_points']:.2f} xPts"
            )
        print("Transfers IN:")
        for t in dec["transfers_in"]:
            print(
                f"  + {t['web_name']} ({t['position']}, {t['team']}) "
                f"buy £{t['buying_price_tenths']/10.0:.1f}m | {t['expected_points']:.2f} xPts"
            )
    else:
        print("Transfers: NONE")

    sq_map = {p["player_key"]: p for p in dec["squad"]}
    xi_set = set(dec["xi"])
    print("Starting XI:")
    for pos in rules.POSITION_ORDER:
        for p in dec["squad"]:
            pk = p["player_key"]
            if pk in xi_set and p["position"] == pos:
                mark = " (C)" if pk == dec["captain"] else (" (V)" if pk == dec["vice_captain"] else "")
                print(
                    f"  {pos:3s} | {p['web_name']:<16s} | {p['team']:<14s} | "
                    f"£{p['current_price_tenths']/10.0:4.1f}m | {p['expected_points']:5.2f} xPts{mark}"
                )
    print("Bench Order:")
    for idx, pk in enumerate([dec["bench_gk"], *dec["bench_outfield"]]):
        p = sq_map[pk]
        lbl = "GKP" if idx == 0 else f"B{idx} "
        print(
            f"  {lbl} | {p['web_name']:<16s} | {p['team']:<14s} | "
            f"£{p['current_price_tenths']/10.0:4.1f}m | {p['expected_points']:5.2f} xPts"
        )


# ---------------------------------------------------------------------------
# Sub-command 3: settle
# ---------------------------------------------------------------------------


def cmd_settle(
    root: Path,
    gw: int,
    agent: str = "model",
    refresh: bool = True,
    *,
    bootstrap: Mapping[str, Any] | None = None,
    live_event_data: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Settle finished GW `gw` by applying the logged immutable decision file exactly."""
    s_path = state_path_for_agent(root, agent)
    d_path = decision_log_path(root, gw, agent=agent)
    settle_path = settle_log_path(root, gw, agent=agent)

    if not s_path.is_file():
        raise FileNotFoundError(f"State file not found: {s_path}")
    if not d_path.is_file():
        raise FileNotFoundError(
            f"Cannot settle GW {gw} ({agent}): decision file missing at {d_path}."
        )
    if settle_path.is_file():
        raise FileExistsError(f"GW {gw} ({agent}) is already settled at {settle_path}.")

    state = _read_json(s_path)
    dec = _read_json(d_path)
    if int(dec["gameweek"]) != int(gw):
        raise ValueError(f"Decision file GW mismatch: expected {gw}, got {dec['gameweek']}")

    already_settled = {int(h["gameweek"]) for h in state.get("history", [])}
    if int(gw) in already_settled:
        raise RuntimeError(f"GW {gw} is already recorded in state history.")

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
        raise RuntimeError(
            f"Refusing to settle GW {gw}: events[{gw}].finished is False in the FPL API."
        )

    if live_event_data is None:
        assert session is not None
        live_event_data = _fetch_cached_json(
            session,
            EVENT_LIVE_URL.format(gw=gw),
            cache_dir / f"event_{gw}_live.json",
            force=refresh,
        )

    # Aggregate actual points & minutes by element_id (sums multiple rows for DGWs; 0 for blanks)
    pts_by_el: dict[int, float] = {}
    mins_by_el: dict[int, int] = {}
    for elem in live_event_data.get("elements", []):
        eid = int(elem["id"])
        st = elem.get("stats", {})
        pts_by_el[eid] = pts_by_el.get(eid, 0.0) + float(st.get("total_points", 0.0))
        mins_by_el[eid] = mins_by_el.get(eid, 0) + int(st.get("minutes", 0))

    # Map actuals onto the logged decision's squad player_keys
    pos_map: dict[str, str] = {}
    team_map: dict[str, str] = {}
    actual_points: dict[str, float] = {}
    actual_minutes: dict[str, int] = {}
    for p in dec["squad"]:
        pk = str(p["player_key"])
        eid = int(p["element_id"])
        pos_map[pk] = str(p["position"])
        team_map[pk] = str(p["team"])
        actual_points[pk] = float(pts_by_el.get(eid, 0.0))
        actual_minutes[pk] = int(mins_by_el.get(eid, 0))

    # Score using exact src/fpl_rules.py autosubs + captain/vice fallback + hits!
    score_res = rules.score_gameweek(
        xi_ids=dec["xi"],
        bench_gk_id=dec["bench_gk"],
        bench_outfield_ids=dec["bench_outfield"],
        captain_id=dec["captain"],
        vice_captain_id=dec["vice_captain"],
        positions_by_id=pos_map,
        actual_minutes=actual_minutes,
        actual_points=actual_points,
        hit_points=int(dec["hit_cost"]),
    )

    # Update owned players' current prices & teams from latest bootstrap API
    el_by_id = {int(el["id"]): el for el in bootstrap.get("elements", [])}
    team_by_id = {int(t["id"]): str(t["name"]) for t in bootstrap.get("teams", [])}

    updated_squad: list[dict[str, Any]] = []
    for p in dec["squad"]:
        eid = int(p["element_id"])
        el_meta = el_by_id.get(eid)
        cur_price = int(el_meta["now_cost"]) if el_meta is not None else int(p["current_price_tenths"])
        cur_team = (
            team_by_id.get(int(el_meta["team"]), str(p["team"]))
            if el_meta is not None
            else str(p["team"])
        )
        updated_squad.append(
            {
                "player_key": str(p["player_key"]),
                "element_id": eid,
                "web_name": str(p["web_name"]),
                "player_name": str(p["player_name"]),
                "position": str(p["position"]),
                "team": cur_team,
                "purchase_price_tenths": int(p["purchase_price_tenths"]),
                "current_price_tenths": cur_price,
            }
        )

    new_bank = int(dec["bank_tenths_after"])
    new_ft = int(dec["free_transfers_after"])

    # Strictly validate post-settlement squad invariants via src/fpl_rules.py
    rules.validate_squad(
        squad_ids=[p["player_key"] for p in updated_squad],
        positions_by_id={p["player_key"]: p["position"] for p in updated_squad},
        teams_by_id={p["player_key"]: p["team"] for p in updated_squad},
        bank_tenths=new_bank,
        check_club_limit=(agent != "notransfers"),
    )

    sell_val = sum(
        rules.selling_price_tenths(p["purchase_price_tenths"], p["current_price_tenths"])
        for p in updated_squad
    ) + new_bank
    mkt_val = sum(p["current_price_tenths"] for p in updated_squad) + new_bank

    new_total_pts = float(state.get("total_points", 0.0)) + float(score_res.net_points)
    hit_pts = int(score_res.hit_points)
    hit_cnt = hit_pts // rules.HIT_COST
    avg_score = ev.get("average_entry_score")
    avg_score_val = float(avg_score) if avg_score is not None else None

    now = now_utc or datetime.now(timezone.utc)
    hist_entry = {
        "gameweek": int(gw),
        "settled_at_utc": now.isoformat(),
        "gross_points": float(score_res.gross_points),
        "hit_points": hit_pts,
        "net_points": float(score_res.net_points),
        "cum_points": new_total_pts,
        "captain_id": str(dec["captain"]),
        "effective_captain": score_res.effective_captain,
        "vice_captain_used": bool(score_res.vice_captain_used),
        "captain_raw_points": float(score_res.captain_raw_points),
        "captain_doubled_points": float(2.0 * score_res.captain_raw_points),
        "transfers_in": [t["player_key"] for t in dec["transfers_in"]],
        "transfers_out": [t["player_key"] for t in dec["transfers_out"]],
        "n_transfers": len(dec["transfers_in"]),
        "subs_in": list(score_res.subs_in),
        "subs_out": list(score_res.subs_out),
        "average_entry_score": avg_score_val,
        "bank_tenths": new_bank,
        "squad_selling_value_tenths": int(sell_val),
        "squad_market_value_tenths": int(mkt_val),
    }

    state["squad"] = updated_squad
    state["bank_tenths"] = new_bank
    state["free_transfers"] = new_ft
    state["total_points"] = new_total_pts
    state["total_hits_count"] = int(state.get("total_hits_count", 0)) + hit_cnt
    state["total_hits_points"] = int(state.get("total_hits_points", 0)) + hit_pts
    state.setdefault("history", []).append(hist_entry)

    settle_payload = {
        **hist_entry,
        "season": LIVE_SEASON,
        "agent": agent,
        "decision_file": str(d_path.relative_to(root).as_posix()),
        "final_xi": list(score_res.final_xi),
        "player_scores": [
            {
                "player_key": p["player_key"],
                "element_id": p["element_id"],
                "web_name": p["web_name"],
                "position": p["position"],
                "minutes": actual_minutes[p["player_key"]],
                "points": actual_points[p["player_key"]],
                "in_final_xi": p["player_key"] in set(score_res.final_xi),
                "is_effective_captain": p["player_key"] == score_res.effective_captain,
            }
            for p in updated_squad
        ],
    }

    _write_json(s_path, state)
    _write_json(settle_path, settle_payload)

    print(
        f"[SETTLE {agent.upper()} GW {gw}] Gross: {score_res.gross_points:.0f} | Hit: -{hit_pts} | "
        f"Net: {score_res.net_points:.0f} | Cum: {new_total_pts:.0f} | "
        f"Cap: {score_res.effective_captain} ({2*score_res.captain_raw_points:.0f} pts"
        f"{', VC' if score_res.vice_captain_used else ''}) | "
        f"Autosubs: {len(score_res.subs_in)} | FPL Avg: {avg_score_val}"
    )
    return settle_payload


# ---------------------------------------------------------------------------
# Sub-command 4: status (+ optional --entry-id)
# ---------------------------------------------------------------------------


def fetch_user_entry_points(entry_id: int, gws: Sequence[int]) -> dict[int, float]:
    """Fetch public FPL net points per GW for `entry_id`. Silently returns {} on any failure."""
    out: dict[int, float] = {}
    try:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        resp = sess.get(ENTRY_HISTORY_URL.format(entry_id=int(entry_id)), timeout=15)
        resp.raise_for_status()
        hist = resp.json()
        gw_set = {int(g) for g in gws}
        for row in hist.get("current", []):
            ev = int(row["event"])
            if ev in gw_set:
                pts = float(row.get("points", 0.0))
                hit = float(row.get("event_transfers_cost", 0.0))
                out[ev] = pts - hit
        # Optionally check picks endpoint for any missing GW in gw_set
        for gw in sorted(gw_set - set(out.keys())):
            pr = sess.get(ENTRY_PICKS_URL.format(entry_id=int(entry_id), gw=gw), timeout=15)
            if pr.status_code == 200:
                eh = pr.json().get("entry_history", {})
                if "points" in eh:
                    out[gw] = float(eh["points"]) - float(eh.get("event_transfers_cost", 0.0))
    except Exception:  # noqa: BLE001 — prompt explicitly requires skipping silently on failure
        return {}
    return out


def build_status_dataframe(
    root: Path,
    entry_id: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build combined per-GW status DataFrame across model, shadows, FPL avg, and optional user entry."""
    states: dict[str, dict[str, Any] | None] = {}
    for ag in AGENT_CHOICES:
        p = state_path_for_agent(root, ag)
        states[ag] = _read_json(p) if p.is_file() else None

    all_gws = sorted(
        {
            int(h["gameweek"])
            for st in states.values()
            if st is not None
            for h in st.get("history", [])
        }
    )

    if not all_gws:
        return pd.DataFrame(), {"states": states, "n_gws": 0, "ci_vs_last5": None}

    by_ag: dict[str, dict[int, dict[str, Any]]] = {
        ag: {int(h["gameweek"]): h for h in (states[ag].get("history", []) if states[ag] else [])}
        for ag in AGENT_CHOICES
    }

    user_pts = fetch_user_entry_points(entry_id, all_gws) if entry_id is not None else {}

    rows: list[dict[str, Any]] = []
    cum_avg = 0.0
    cum_user = 0.0
    for gw in all_gws:
        m = by_ag["model"].get(gw)
        l5 = by_ag["last5"].get(gw)
        nt = by_ag["notransfers"].get(gw)

        avg_val = None
        for rec in (m, l5, nt):
            if rec and rec.get("average_entry_score") is not None:
                avg_val = float(rec["average_entry_score"])
                break
        if avg_val is not None:
            cum_avg += avg_val

        row: dict[str, Any] = {
            "gw": gw,
            "model_pts": float(m["net_points"]) if m else np.nan,
            "model_cum": float(m["cum_points"]) if m else np.nan,
            "model_hits": int(m["hit_points"]) if m else 0,
            "model_cap": float(m["captain_doubled_points"]) if m else np.nan,
            "fpl_avg": avg_val if avg_val is not None else np.nan,
            "fpl_avg_cum": cum_avg if avg_val is not None else np.nan,
            "model_vs_avg": (float(m["net_points"]) - avg_val) if (m and avg_val is not None) else np.nan,
            "last5_pts": float(l5["net_points"]) if l5 else np.nan,
            "last5_cum": float(l5["cum_points"]) if l5 else np.nan,
            "last5_hits": int(l5["hit_points"]) if l5 else 0,
            "last5_cap": float(l5["captain_doubled_points"]) if l5 else np.nan,
            "notr_pts": float(nt["net_points"]) if nt else np.nan,
            "notr_cum": float(nt["cum_points"]) if nt else np.nan,
            "notr_cap": float(nt["captain_doubled_points"]) if nt else np.nan,
        }
        if user_pts:
            u_pt = user_pts.get(gw, np.nan)
            if not pd.isna(u_pt):
                cum_user += float(u_pt)
            row["user_pts"] = u_pt
            row["user_cum"] = cum_user if not pd.isna(u_pt) else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)

    # Bootstrap 95% CI vs Last5 shadow once >= 8 GWs are settled for both
    ci_vs_last5 = None
    paired_mask = df["model_pts"].notna() & df["last5_pts"].notna()
    if int(paired_mask.sum()) >= MIN_GWS_FOR_CI:
        ci_vs_last5 = paired_bootstrap_gw_diff(
            df.loc[paired_mask, "model_pts"].to_numpy(dtype=float),
            df.loc[paired_mask, "last5_pts"].to_numpy(dtype=float),
            n_bootstrap=BOOTSTRAP_ITERATIONS,
            seed=BOOTSTRAP_SEED,
        )

    return df, {"states": states, "n_gws": len(all_gws), "ci_vs_last5": ci_vs_last5, "entry_id": entry_id if user_pts else None}


def cmd_status(root: Path, entry_id: int | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Print paper-trading status table, cumulative diffs, optional CI (>=8 GWs), and noise caveat."""
    df, info = build_status_dataframe(root, entry_id=entry_id)
    print("\n=== PLAY ALONG STATUS (PAPER TEAM — NOT LINKED TO ANY REAL FPL ACCOUNT) ===")
    if df.empty:
        print("No settled gameweeks yet. Run `init`, `decide` (before deadline), and `settle <GW>` (after GW finishes).")
        print(NOISE_WARNING)
        return df, info

    display_cols = [
        "gw", "model_pts", "model_cum", "model_hits", "model_cap",
        "fpl_avg", "model_vs_avg",
        "last5_pts", "last5_cum", "last5_hits", "last5_cap",
        "notr_pts", "notr_cum", "notr_cap",
    ]
    if "user_pts" in df.columns:
        display_cols.extend(["user_pts", "user_cum"])

    print(df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    last = df.iloc[-1]
    print("\nCumulative differences:")
    if pd.notna(last["model_cum"]) and pd.notna(last["fpl_avg_cum"]):
        print(f"  Model - FPL Avg     : {last['model_cum'] - last['fpl_avg_cum']:+.1f} pts")
    if pd.notna(last["model_cum"]) and pd.notna(last["last5_cum"]):
        print(f"  Model - Last5 shadow: {last['model_cum'] - last['last5_cum']:+.1f} pts")
    if pd.notna(last["model_cum"]) and pd.notna(last["notr_cum"]):
        print(f"  Model - NoTransfers : {last['model_cum'] - last['notr_cum']:+.1f} pts")
    if "user_cum" in df.columns and pd.notna(last["model_cum"]) and pd.notna(last["user_cum"]):
        print(f"  Model - User ({info['entry_id']}) : {last['model_cum'] - last['user_cum']:+.1f} pts")

    ci = info["ci_vs_last5"]
    if ci is not None:
        print(
            f"\nBootstrap 95% CI (Model - Last5 per GW, n={ci['n_gws']} GWs): "
            f"mean {ci['mean_diff_per_gw']:+.2f} pts/GW, "
            f"95% CI [{ci['ci_95_low_per_gw']:+.2f}, {ci['ci_95_high_per_gw']:+.2f}]"
        )
    else:
        print(f"\nBootstrap CI vs Last5 shadow will appear once at least {MIN_GWS_FOR_CI} GWs are settled.")

    print(NOISE_WARNING)
    return df, info


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live paper-trading ('play along') FPL forward-test agent."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize starting 15-man squad for the next GW.")
    p_init.add_argument("--agent", choices=list(AGENT_CHOICES), default="model")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing state file.")
    p_init.add_argument("--refresh", action="store_true", help="Refresh live API cache.")
    p_init.add_argument("--gw", type=int, default=None, help="Explicit target GW.")
    p_init.add_argument("--dry-run", action="store_true", help="Run without writing state file.")

    p_dec = sub.add_parser("decide", help="Log immutable pre-deadline decision for the next GW.")
    p_dec.add_argument("--agent", choices=list(AGENT_CHOICES), default="model")
    p_dec.add_argument("--refresh", action="store_true", help="Refresh live predictions & API data.")
    p_dec.add_argument("--gw", type=int, default=None, help="Explicit target GW.")
    p_dec.add_argument("--dry-run", action="store_true", help="Print decision without writing log.")

    p_set = sub.add_parser("settle", help="Settle a finished gameweek from its logged decision.")
    p_set.add_argument("gw", type=int, help="Finished gameweek number to settle.")
    p_set.add_argument("--agent", choices=list(AGENT_CHOICES), default="model")
    p_set.add_argument("--no-refresh", action="store_true", help="Use cached live event JSON.")

    p_stat = sub.add_parser("status", help="Print paper-trading status vs shadows & FPL average.")
    p_stat.add_argument("--entry-id", type=int, default=None, help="Optional public FPL entry ID.")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        if args.command == "init":
            cmd_init(
                root,
                agent=args.agent,
                force=args.force,
                refresh=args.refresh,
                explicit_gw=args.gw,
                dry_run=args.dry_run,
            )
        elif args.command == "decide":
            cmd_decide(
                root,
                agent=args.agent,
                refresh=args.refresh,
                explicit_gw=args.gw,
                dry_run=args.dry_run,
            )
        elif args.command == "settle":
            cmd_settle(
                root,
                gw=args.gw,
                agent=args.agent,
                refresh=not args.no_refresh,
            )
        elif args.command == "status":
            cmd_status(root, entry_id=args.entry_id)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError, requests.RequestException) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
