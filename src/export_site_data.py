"""Stage 9B: Export lightweight static JSON files to docs/data/ for GitHub Pages."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

# Allow running directly as `python src/export_site_data.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import fpl_rules as rules
from src.ledger import get_git_commit_short, ledger_summary_json_path
from src.play_live import build_status_dataframe, is_player_available
from src.predict import LIVE_SEASON

MIN_EXPORT_XPTS = 0.5

# Exact backtest headline numbers copied directly from results/results.md,
# results/simulation_multiseason.md, and results/captain_analysis.md (no new numbers).
BACKTEST_HEADLINE: dict[str, Any] = {
    "seasons": ["2022-23", "2023-24", "2024-25", "2025-26"],
    "total_gameweeks": 151,
    "active_rows": {
        "n": 60247,
        "full_pipeline_rmse": 2.6503,
        "full_pipeline_mae": 1.7667,
        "last5_rmse": 2.8255,
        "last5_mae": 1.8801,
        "no_minutes_rmse": 2.7570,
        "no_minutes_mae": 1.9210,
        "rmse_diff_full_minus_last5": -0.1752,
        "rmse_diff_ci_95": [-0.1915, -0.1574],
        "rmse_diff_full_minus_no_minutes": -0.1067,
        "rmse_diff_no_minutes_ci_95": [-0.1155, -0.0983],
        "spearman_60plus_full": 0.2056,
        "spearman_60plus_last5": 0.1800,
        "precision_at_10_full": 0.1318,
        "precision_at_10_last5": 0.1252,
    },
    "simulation_4_seasons": {
        "seasons_won_model_vs_last5": "3 / 4",
        "pooled_total_diff": 64.0,
        "pooled_mean_diff_per_gw": 0.424,
        "pooled_ci_95_per_gw": [-2.510, 3.477],
        "captain_2x_diff_per_gw": -3.205,
        "captain_2x_total_diff": -484.0,
        "captain_2x_ci_95_per_gw": [-5.298, -1.112],
        "captain_holdout_r1_vs_r0_2x_per_gw": 0.132,
        "captain_holdout_r1_vs_r0_2x_ci_95": [-2.211, 2.526],
        "captain_holdout_r1_vs_r0_net_total": 5.0,
        "per_season": [
            {"season": "2022-23", "gws": 37, "model_pts": 2111.0, "last5_pts": 2103.0, "notransfers_pts": 1814.0, "model_hits": 20, "last5_hits": 32},
            {"season": "2023-24", "gws": 38, "model_pts": 1938.0, "last5_pts": 2146.0, "notransfers_pts": 1741.0, "model_hits": 12, "last5_hits": 19},
            {"season": "2024-25", "gws": 38, "model_pts": 2210.0, "last5_pts": 2075.0, "notransfers_pts": 1688.0, "model_hits": 10, "last5_hits": 20},
            {"season": "2025-26", "gws": 38, "model_pts": 1940.0, "last5_pts": 1811.0, "notransfers_pts": 1510.0, "model_hits": 7, "last5_hits": 23},
        ],
    },
}

# Privacy guard: these keys must NEVER appear in any exported site JSON.
FORBIDDEN_EXPORT_KEYS = frozenset({"entry_id", "user_pts", "user_cum", "real_entry_id", "real_points"})


def _assert_no_private_keys(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_EXPORT_KEYS:
                raise AssertionError(f"Privacy violation: forbidden key '{k}' at {path}")
            _assert_no_private_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_private_keys(item, f"{path}[{idx}]")


def _clean_json_val(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return None if (np.isnan(v) or np.isinf(v)) else float(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if pd.isna(v):
        return None
    return v


def _find_latest_ledger_csv(root: Path) -> Path | None:
    log_dir = root / "results" / "live_log"
    if not log_dir.is_dir():
        return None
    found: list[tuple[int, Path]] = []
    for p in log_dir.glob("ledger_gw*.csv"):
        m = re.match(r"^ledger_gw(\d+)\.csv$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    if not found:
        return None
    found.sort(key=lambda pair: pair[0])
    return found[-1][1]


def _load_fixture_context(root: Path, season: str = LIVE_SEASON) -> dict[str, Any]:
    """Load team short codes and per-GW fixtures from local live_cache if present (no network)."""
    cache_dir = root / "data" / "live_cache" / season
    bs_path = cache_dir / "bootstrap_static.json"
    fix_path = cache_dir / "fixtures.json"

    team_name_to_short: dict[str, str] = {}
    team_name_lower_to_short: dict[str, str] = {}
    team_id_to_short: dict[int, str] = {}
    team_id_to_name: dict[int, str] = {}

    if bs_path.is_file():
        try:
            bs = json.loads(bs_path.read_text(encoding="utf-8"))
            for t in bs.get("teams", []):
                tid = int(t["id"])
                name = str(t["name"])
                short = str(t.get("short_name") or "").strip().upper()
                if short:
                    team_id_to_short[tid] = short
                    team_name_to_short[name] = short
                    team_name_lower_to_short[name.strip().lower()] = short
                team_id_to_name[tid] = name
        except Exception:  # noqa: BLE001
            pass

    # Map (gw, team_name_lower) -> list of {"opponent_short": str, "is_home": bool}
    fixtures_by_gw_team: dict[tuple[int, str], list[dict[str, Any]]] = {}
    if fix_path.is_file() and team_id_to_short and team_id_to_name:
        try:
            raw_fix = json.loads(fix_path.read_text(encoding="utf-8"))
            sorted_fix = sorted(
                (f for f in raw_fix if f.get("event") is not None),
                key=lambda f: (int(f["event"]), str(f.get("kickoff_time") or ""), int(f.get("id") or 0)),
            )
            for f in sorted_fix:
                gw = int(f["event"])
                th = int(f["team_h"])
                ta = int(f["team_a"])
                h_name = team_id_to_name.get(th)
                a_name = team_id_to_name.get(ta)
                h_short = team_id_to_short.get(th)
                a_short = team_id_to_short.get(ta)
                if h_name and a_short:
                    fixtures_by_gw_team.setdefault((gw, h_name.strip().lower()), []).append(
                        {"opponent_short": a_short, "is_home": True}
                    )
                if a_name and h_short:
                    fixtures_by_gw_team.setdefault((gw, a_name.strip().lower()), []).append(
                        {"opponent_short": h_short, "is_home": False}
                    )
        except Exception:  # noqa: BLE001
            pass

    return {
        "team_name_to_short": team_name_to_short,
        "team_name_lower_to_short": team_name_lower_to_short,
        "fixtures_by_gw_team": fixtures_by_gw_team,
    }


def _enrich_player_fixture_fields(
    player: dict[str, Any],
    *,
    gw: int | None,
    fixture_ctx: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Add `team_short`, `opponent_short`, `is_home` (and DGW `fixture_list`) when available."""
    if not fixture_ctx:
        return player
    team_name = str(player.get("team") or "").strip()
    if not team_name:
        return player

    team_short = fixture_ctx.get("team_name_to_short", {}).get(team_name) or fixture_ctx.get(
        "team_name_lower_to_short", {}
    ).get(team_name.lower())
    if team_short:
        player["team_short"] = team_short

    if gw is not None:
        gw_fix = fixture_ctx.get("fixtures_by_gw_team", {}).get((int(gw), team_name.lower()), [])
        if len(gw_fix) == 1:
            player["opponent_short"] = gw_fix[0]["opponent_short"]
            player["is_home"] = bool(gw_fix[0]["is_home"])
        elif len(gw_fix) > 1:
            player["opponent_short"] = gw_fix[0]["opponent_short"]
            player["is_home"] = bool(gw_fix[0]["is_home"])
            player["fixture_list"] = [
                {"opponent_short": fx["opponent_short"], "is_home": bool(fx["is_home"])}
                for fx in gw_fix
            ]
    return player


def _row_to_public_player(
    r: Mapping[str, Any],
    *,
    gw: int | None = None,
    fixture_ctx: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    chance = _clean_json_val(r.get("chance_of_playing"))
    news_val = r.get("news", "")
    news_str = "" if pd.isna(news_val) else str(news_val).strip()
    player = {
        "name": str(r["player"]),
        "player_name": str(r.get("player_name", r["player"])),
        "team": str(r["team"]),
        "position": str(r["position"]),
        "price": round(float(r["price"]), 1),
        "expected_points": round(float(r["expected_points_total"]), 2),
        "expected_minutes": round(float(r.get("expected_minutes", 0.0)), 1),
        "last5_baseline": round(float(r.get("last5_baseline", 0.0)), 2),
        "chance_of_playing": chance,
        "status": str(r.get("status", "a")),
        "news": news_str,
        "fixtures": str(r.get("fixtures", "")),
        "n_fixtures": int(r.get("n_fixtures", 1)),
    }
    return _enrich_player_fixture_fields(player, gw=gw, fixture_ctx=fixture_ctx)


def _select_best_valid_xi(
    ledger_df: pd.DataFrame,
    *,
    gw: int | None = None,
    fixture_ctx: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Pick the best valid 11-player XI by expected points (max 3 per club, playable only)."""
    if ledger_df.empty:
        return None

    # Exclude blank GW players and unavailable players (status i/s/u or chance == 0)
    avail_mask = [
        int(r.get("n_fixtures", 1)) > 0
        and is_player_available(r.get("status", "a"), r.get("chance_of_playing"))
        for r in ledger_df.to_dict("records")
    ]
    pool = ledger_df.loc[avail_mask].sort_values(
        ["expected_points_total", "expected_minutes", "element_id"],
        ascending=[False, False, True],
    )
    if len(pool) < rules.XI_SIZE:
        return None

    best_score = -1.0
    best_form = ""
    best_players: list[dict[str, Any]] = []

    for n_def, n_mid, n_fwd in rules.VALID_OUTFIELD_FORMATIONS:
        quotas = {"GK": 1, "DEF": n_def, "MID": n_mid, "FWD": n_fwd}
        club_counts: dict[str, int] = {}
        chosen: list[dict[str, Any]] = []
        ok = True
        for pos in rules.POSITION_ORDER:
            need = quotas[pos]
            pos_rows = pool[pool["position"] == pos].to_dict("records")
            taken = 0
            for r in pos_rows:
                team = str(r["team"])
                if club_counts.get(team, 0) >= rules.MAX_PER_CLUB:
                    continue
                chosen.append(r)
                club_counts[team] = club_counts.get(team, 0) + 1
                taken += 1
                if taken == need:
                    break
            if taken < need:
                ok = False
                break
        if not ok:
            continue
        xi_sum = sum(float(r["expected_points_total"]) for r in chosen)
        cap_bonus = max(float(r["expected_points_total"]) for r in chosen)
        total_with_cap = xi_sum + cap_bonus
        if total_with_cap > best_score:
            best_score = total_with_cap
            best_form = f"{n_def}-{n_mid}-{n_fwd}"
            best_players = chosen

    if not best_players:
        return None

    ranked = sorted(
        best_players,
        key=lambda r: (-float(r["expected_points_total"]), str(r["player"])),
    )
    cap_name = str(ranked[0]["player"])
    vc_name = str(ranked[1]["player"])
    xi_sum = sum(float(r["expected_points_total"]) for r in best_players)
    cap_pts = float(ranked[0]["expected_points_total"])
    total_price = sum(float(r["price"]) for r in best_players)

    pub_players = []
    for r in best_players:
        p = _row_to_public_player(r, gw=gw, fixture_ctx=fixture_ctx)
        p["is_captain"] = p["name"] == cap_name
        p["is_vice_captain"] = p["name"] == vc_name
        pub_players.append(p)

    return {
        "formation": best_form,
        "total_xpts": round(xi_sum, 2),
        "total_with_captain": round(xi_sum + cap_pts, 2),
        "total_price": round(total_price, 1),
        "captain": cap_name,
        "vice_captain": vc_name,
        "players": pub_players,
    }


def _build_playalong_payload(
    root: Path,
    fixture_ctx: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export public paper-team play-along data (strictly NO entry_id or real-team points)."""
    status_df, info = build_status_dataframe(root, entry_id=None)

    per_gw: list[dict[str, Any]] = []
    if not status_df.empty:
        for r in status_df.to_dict("records"):
            per_gw.append(
                {
                    "gw": int(r["gw"]),
                    "model_pts": _clean_json_val(r.get("model_pts")),
                    "model_cum": _clean_json_val(r.get("model_cum")),
                    "model_hits": int(r.get("model_hits", 0)),
                    "model_cap": _clean_json_val(r.get("model_cap")),
                    "last5_pts": _clean_json_val(r.get("last5_pts")),
                    "last5_cum": _clean_json_val(r.get("last5_cum")),
                    "last5_hits": int(r.get("last5_hits", 0)),
                    "last5_cap": _clean_json_val(r.get("last5_cap")),
                    "notr_pts": _clean_json_val(r.get("notr_pts")),
                    "notr_cum": _clean_json_val(r.get("notr_cum")),
                    "notr_cap": _clean_json_val(r.get("notr_cap")),
                    "fpl_avg": _clean_json_val(r.get("fpl_avg")),
                    "fpl_avg_cum": _clean_json_val(r.get("fpl_avg_cum")),
                }
            )

    # Latest model decision log
    latest_decision = None
    log_dir = root / "results" / "live_log"
    if log_dir.is_dir():
        dec_files: list[tuple[int, Path]] = []
        for p in log_dir.glob("decision_gw*.json"):
            m = re.match(r"^decision_gw(\d+)\.json$", p.name)
            if m:
                dec_files.append((int(m.group(1)), p))
        if dec_files:
            dec_files.sort(key=lambda pair: pair[0])
            raw_dec = json.loads(dec_files[-1][1].read_text(encoding="utf-8"))
            dec_gw = int(raw_dec["gameweek"])
            sq_by_key = {str(p["player_key"]): p for p in raw_dec.get("squad", [])}
            xi_players = [
                _enrich_player_fixture_fields(
                    {
                        "name": sq_by_key[k]["web_name"],
                        "position": sq_by_key[k]["position"],
                        "team": sq_by_key[k]["team"],
                        "price": round(int(sq_by_key[k]["current_price_tenths"]) / 10.0, 1),
                        "expected_points": round(float(sq_by_key[k]["expected_points"]), 2),
                        "is_captain": k == raw_dec.get("captain"),
                        "is_vice_captain": k == raw_dec.get("vice_captain"),
                        **(
                            {"chance_of_playing": _clean_json_val(sq_by_key[k]["chance_of_playing_next_round"])}
                            if "chance_of_playing_next_round" in sq_by_key[k]
                            else {}
                        ),
                        **({"status": str(sq_by_key[k]["status"])} if "status" in sq_by_key[k] else {}),
                        **({"news": str(sq_by_key[k]["news"])} if "news" in sq_by_key[k] else {}),
                    },
                    gw=dec_gw,
                    fixture_ctx=fixture_ctx,
                )
                for k in raw_dec.get("xi", [])
                if k in sq_by_key
            ]
            bench_keys = [raw_dec.get("bench_gk"), *raw_dec.get("bench_outfield", [])]
            bench_players = [
                _enrich_player_fixture_fields(
                    {
                        "name": sq_by_key[k]["web_name"],
                        "position": sq_by_key[k]["position"],
                        "team": sq_by_key[k]["team"],
                        "price": round(int(sq_by_key[k]["current_price_tenths"]) / 10.0, 1),
                        "expected_points": round(float(sq_by_key[k]["expected_points"]), 2),
                        **(
                            {"chance_of_playing": _clean_json_val(sq_by_key[k]["chance_of_playing_next_round"])}
                            if "chance_of_playing_next_round" in sq_by_key[k]
                            else {}
                        ),
                        **({"status": str(sq_by_key[k]["status"])} if "status" in sq_by_key[k] else {}),
                        **({"news": str(sq_by_key[k]["news"])} if "news" in sq_by_key[k] else {}),
                    },
                    gw=dec_gw,
                    fixture_ctx=fixture_ctx,
                )
                for k in bench_keys
                if k and k in sq_by_key
            ]
            def_c = sum(1 for p in xi_players if p["position"] == "DEF")
            mid_c = sum(1 for p in xi_players if p["position"] == "MID")
            fwd_c = sum(1 for p in xi_players if p["position"] == "FWD")
            latest_decision = {
                "gameweek": dec_gw,
                "formation": f"{def_c}-{mid_c}-{fwd_c}",
                "timestamp_utc": raw_dec.get("timestamp_utc"),
                "deadline_time_utc": raw_dec.get("deadline_time_utc"),
                "reason": raw_dec.get("reason", ""),
                "hit_cost": int(raw_dec.get("hit_cost", 0)),
                "expected_xi_points": round(float(raw_dec.get("expected_xi_points", 0.0)), 2),
                "captain": sq_by_key.get(raw_dec.get("captain", ""), {}).get("web_name", raw_dec.get("captain")),
                "vice_captain": sq_by_key.get(raw_dec.get("vice_captain", ""), {}).get("web_name", raw_dec.get("vice_captain")),
                "transfers_out": [
                    {
                        "name": t["web_name"],
                        "position": t["position"],
                        "team": t["team"],
                        "selling_price": round(int(t["selling_price_tenths"]) / 10.0, 1),
                        "expected_points": round(float(t["expected_points"]), 2),
                    }
                    for t in raw_dec.get("transfers_out", [])
                ],
                "transfers_in": [
                    {
                        "name": t["web_name"],
                        "position": t["position"],
                        "team": t["team"],
                        "buying_price": round(int(t["buying_price_tenths"]) / 10.0, 1),
                        "expected_points": round(float(t["expected_points"]), 2),
                    }
                    for t in raw_dec.get("transfers_in", [])
                ],
                "xi": xi_players,
                "bench": bench_players,
            }

    return {
        "has_data": bool(per_gw or latest_decision is not None),
        "is_paper_team": True,
        "n_settled_gws": len(per_gw),
        "per_gw": per_gw,
        "ci_vs_last5": info.get("ci_vs_last5"),
        "latest_decision": latest_decision,
    }


def export_site_data(
    root: Path,
    docs_data_dir: Path | None = None,
    ledger_override_df: pd.DataFrame | None = None,
    dry_run_label: bool = False,
) -> dict[str, Path]:
    """Export all 5 static JSON data files into `docs/data/`."""
    out_dir = docs_data_dir if docs_data_dir is not None else (root / "docs" / "data")
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    repo_commit = get_git_commit_short(root)

    # 1. Load latest ledger (or optional dry-run override DataFrame)
    ledger_df: pd.DataFrame | None = None
    if ledger_override_df is not None:
        ledger_df = ledger_override_df.copy()
    else:
        latest_csv = _find_latest_ledger_csv(root)
        if latest_csv is not None:
            ledger_df = pd.read_csv(latest_csv)

    target_gw: int | None = None
    deadline: str | None = None
    data_cutoff: int | None = None
    season: str = LIVE_SEASON

    if ledger_df is not None and not ledger_df.empty:
        first = ledger_df.iloc[0]
        target_gw = int(first["gameweek"])
        deadline = str(first["deadline_time_utc"])
        data_cutoff = int(first["training_cutoff_gw"]) if "training_cutoff_gw" in ledger_df.columns else None
        season = str(first.get("season", LIVE_SEASON))
        fixture_ctx = _load_fixture_context(root, season=season)

        filtered = ledger_df[ledger_df["expected_points_total"].astype(float) > MIN_EXPORT_XPTS].sort_values(
            ["expected_points_total", "expected_minutes", "element_id"],
            ascending=[False, False, True],
        )
        players_list = [
            _row_to_public_player(r, gw=target_gw, fixture_ctx=fixture_ctx)
            for r in filtered.to_dict("records")
        ]

        next_gw_payload: dict[str, Any] = {
            "has_data": True,
            "dry_run": bool(dry_run_label),
            "target_gw": target_gw,
            "season": season,
            "deadline": deadline,
            "data_cutoff": data_cutoff,
            "generated_at": generated_at,
            "players": players_list,
        }

        playable_sorted = ledger_df[
            (ledger_df["n_fixtures"].astype(int) > 0)
            if "n_fixtures" in ledger_df.columns
            else pd.Series(True, index=ledger_df.index)
        ].sort_values(
            ["expected_points_total", "expected_minutes", "element_id"],
            ascending=[False, False, True],
        )
        top_by_pos = {
            pos: [
                _row_to_public_player(r, gw=target_gw, fixture_ctx=fixture_ctx)
                for r in playable_sorted[playable_sorted["position"] == pos].head(5).to_dict("records")
            ]
            for pos in rules.POSITION_ORDER
        }
        top_15 = [
            _row_to_public_player(r, gw=target_gw, fixture_ctx=fixture_ctx)
            for r in playable_sorted.head(15).to_dict("records")
        ]
        best_xi = _select_best_valid_xi(ledger_df, gw=target_gw, fixture_ctx=fixture_ctx)

        top_picks_payload: dict[str, Any] = {
            "has_data": True,
            "dry_run": bool(dry_run_label),
            "target_gw": target_gw,
            "generated_at": generated_at,
            "top_by_position": top_by_pos,
            "top_15_overall": top_15,
            "best_xi": best_xi,
        }
    else:
        fixture_ctx = _load_fixture_context(root, season=season)
        next_gw_payload = {
            "has_data": False,
            "dry_run": bool(dry_run_label),
            "target_gw": None,
            "season": season,
            "deadline": None,
            "data_cutoff": None,
            "generated_at": generated_at,
            "players": [],
        }
        top_picks_payload = {
            "has_data": False,
            "dry_run": bool(dry_run_label),
            "target_gw": None,
            "generated_at": generated_at,
            "top_by_position": {pos: [] for pos in rules.POSITION_ORDER},
            "top_15_overall": [],
            "best_xi": None,
        }

    # 3. accuracy.json (live ledger summary + exact backtest headline numbers)
    summary_path = ledger_summary_json_path(root)
    if summary_path.is_file():
        live_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        live_summary = {
            "has_data": False,
            "n_gws": 0,
            "n_active_rows": 0,
            "per_gw": [],
            "cumulative": None,
            "bootstrap_ci": None,
            "status_message": "not enough gameweeks yet",
        }
    accuracy_payload: dict[str, Any] = {
        "generated_at": generated_at,
        "live": live_summary,
        "backtest_headline": BACKTEST_HEADLINE,
    }

    # 4. playalong.json (strictly paper team + shadows + FPL avg; never real entry_id)
    playalong_payload = _build_playalong_payload(root, fixture_ctx=fixture_ctx)

    # 5. meta.json
    meta_payload: dict[str, Any] = {
        "generated_at": generated_at,
        "repo_commit": repo_commit,
        "data_cutoff": data_cutoff,
        "target_gw": target_gw,
        "season": season,
        "dry_run": bool(dry_run_label),
    }

    payloads = {
        "next_gw.json": next_gw_payload,
        "top_picks.json": top_picks_payload,
        "accuracy.json": accuracy_payload,
        "playalong.json": playalong_payload,
        "meta.json": meta_payload,
    }

    written: dict[str, Path] = {}
    for fname, obj in payloads.items():
        _assert_no_private_keys(obj, path=fname)
        dest = out_dir / fname
        dest.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written[fname] = dest

    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export static dashboard JSON files to docs/data/.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: docs/data).",
    )
    parser.add_argument(
        "--dry-run-gw",
        type=int,
        default=None,
        help="Generate a clearly labeled DRY RUN preview for GW N without writing to results/live_log/.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refresh API cache when using --dry-run-gw.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]

    override_df = None
    dry_run_label = False
    if args.dry_run_gw is not None:
        from src.ledger import cmd_record

        override_df = cmd_record(root, gw=args.dry_run_gw, refresh=args.refresh, dry_run=True)
        dry_run_label = True

    written = export_site_data(
        root=root,
        docs_data_dir=args.out_dir,
        ledger_override_df=override_df,
        dry_run_label=dry_run_label,
    )
    print("Exported static site data:")
    for fname, path in written.items():
        print(f"  - {fname}: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
