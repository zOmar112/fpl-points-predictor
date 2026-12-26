"""Stage 7a: Leakage-free full-season FPL backtest simulation (2025-26)."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

# Allow running directly as `python src/simulate.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import fpl_rules as rules
from src.load_history import (
    _disambiguate_same_season_collisions,
    _find_merged_gw_path,
    load_player_aliases,
    make_player_key,
)

TARGET_SEASON = "2025-26"
ALL_TEST_SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
RANDOM_AGENT_SEEDS = 200
MULTISEASON_RANDOM_SEEDS = 50
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_SEED = 42

# Columns strictly forbidden inside any pre-deadline decision DataFrame.
FORBIDDEN_DECISION_COLUMNS = frozenset(
    {"total_points", "minutes", "actual_points", "actual_minutes"}
)

DECISION_COLUMNS = (
    "gameweek",
    "player_key",
    "player_name",
    "position",
    "team",
    "value",
    "score",
    "last5_pred",
    "playable",
    "n_fixtures",
)

CAPTAIN_RULES: tuple[str, ...] = ("R0", "R1", "R2", "R3")

# Large penalty preventing non-playable (blank GW) players from being picked in the XI
# whenever any valid playable XI exists.
_BLANK_XI_PENALTY = 1e6


def _prune_dominated_candidates(
    decision_df: pd.DataFrame,
    keep_ids: set[str],
    max_buy: int | None = None,
) -> pd.DataFrame:
    """Exact Pareto pruning within each (position, team) group for non-owned players.

    Within a single (position, team), at most cap = min(MAX_PER_CLUB, SQUAD_POSITIONS[pos], max_buy)
    non-owned players can ever be selected. Any non-owned player dominated by `cap` teammates of the
    same position and playability with value <= v and score >= s cannot strictly improve any feasible
    squad and is safely pruned with zero loss of optimality.
    """
    owned_df = decision_df[decision_df["player_key"].isin(keep_ids)]
    cand_df = decision_df[~decision_df["player_key"].isin(keep_ids)]
    if cand_df.empty:
        return decision_df.reset_index(drop=True)

    kept_parts: list[pd.DataFrame] = [owned_df]
    for (pos, _team, _playable), grp in cand_df.groupby(["position", "team", "playable"], sort=False):
        cap = min(rules.MAX_PER_CLUB, rules.SQUAD_POSITIONS[str(pos)])
        if max_buy is not None:
            cap = min(cap, int(max_buy))
        if len(grp) <= cap:
            kept_parts.append(grp)
            continue

        g = grp.sort_values(
            ["value", "score", "player_key"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        top_scores: list[float] = []
        keep_indices: list[Any] = []
        for idx, sc in zip(g.index, g["score"].to_numpy(dtype=float)):
            if len(top_scores) < cap or sc > top_scores[-1]:
                keep_indices.append(idx)
                top_scores.append(float(sc))
                top_scores.sort(reverse=True)
                if len(top_scores) > cap:
                    top_scores = top_scores[:cap]
        if keep_indices:
            kept_parts.append(g.loc[keep_indices])

    return (
        pd.concat(kept_parts, ignore_index=True)
        .sort_values("player_key", kind="mergesort")
        .reset_index(drop=True)
    )


@dataclass
class SquadState:
    """Mutable manager state carried strictly from GW t-1 into GW t."""

    squad_ids: tuple[str, ...]
    purchase_prices: dict[str, int]
    bank_tenths: int
    free_transfers: int
    last_known_meta: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class GameweekDecision:
    """Locked pre-deadline decision for a single gameweek (before actuals are revealed)."""

    gameweek: int
    transfers_out: tuple[str, ...]
    transfers_in: tuple[str, ...]
    squad_ids: tuple[str, ...]
    xi_ids: tuple[str, ...]
    bench_gk_id: str
    bench_outfield_ids: tuple[str, ...]
    captain_id: str
    vice_captain_id: str
    hit_points: int
    free_transfers_before: int
    free_transfers_after: int
    bank_tenths_after: int
    expected_xi_points: float
    forced_club_compliance: bool = False


@dataclass(frozen=True)
class GameweekRecord:
    """Combined decision + revealed outcome for one gameweek."""

    gameweek: int
    n_transfers: int
    transfers_out: tuple[str, ...]
    transfers_in: tuple[str, ...]
    hit_points: int
    free_transfers_before: int
    free_transfers_after: int
    captain_id: str
    effective_captain: str | None
    vice_captain_used: bool
    captain_raw_points: float
    captain_doubled_points: float
    xi_base_points: float
    gross_points: float
    net_points: float
    expected_xi_points: float
    subs_in: tuple[str, ...]
    subs_out: tuple[str, ...]
    bank_tenths: int
    squad_selling_value_tenths: int
    squad_market_value_tenths: int
    forced_club_compliance: bool


@dataclass(frozen=True)
class SimulationResult:
    """Complete backtest result for one agent across the simulated season."""

    agent_name: str
    gw_records: tuple[GameweekRecord, ...]
    decisions: tuple[GameweekDecision, ...]
    final_state: SquadState

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        cum = 0.0
        for r in self.gw_records:
            cum += r.net_points
            rows.append(
                {
                    "gameweek": r.gameweek,
                    "n_transfers": r.n_transfers,
                    "hit_points": r.hit_points,
                    "free_transfers_before": r.free_transfers_before,
                    "free_transfers_after": r.free_transfers_after,
                    "captain_id": r.captain_id,
                    "effective_captain": r.effective_captain or "",
                    "vice_captain_used": r.vice_captain_used,
                    "captain_raw_points": r.captain_raw_points,
                    "captain_doubled_points": r.captain_doubled_points,
                    "xi_base_points": r.xi_base_points,
                    "gross_points": r.gross_points,
                    "net_points": r.net_points,
                    "cum_net_points": cum,
                    "expected_xi_points": r.expected_xi_points,
                    "n_autosubs": len(r.subs_in),
                    "bank_m": r.bank_tenths / 10.0,
                    "squad_selling_value_m": r.squad_selling_value_tenths / 10.0,
                    "squad_market_value_m": r.squad_market_value_tenths / 10.0,
                    "forced_club_compliance": r.forced_club_compliance,
                }
            )
        return pd.DataFrame(rows)

    def summary_dict(self) -> dict[str, Any]:
        net_pts = [r.net_points for r in self.gw_records]
        hits_count = sum(r.hit_points // rules.HIT_COST for r in self.gw_records)
        hits_pts = sum(r.hit_points for r in self.gw_records)
        total_transfers = sum(r.n_transfers for r in self.gw_records)
        cap_doubled_total = sum(r.captain_doubled_points for r in self.gw_records)
        cap_raw_total = sum(r.captain_raw_points for r in self.gw_records)
        cap_successes = sum(
            1 for r in self.gw_records if r.captain_raw_points >= rules.CAPTAIN_SUCCESS_RAW_THRESHOLD
        )
        n_gws = len(self.gw_records)
        best_r = max(self.gw_records, key=lambda r: r.net_points)
        worst_r = min(self.gw_records, key=lambda r: r.net_points)
        final_r = self.gw_records[-1]
        return {
            "agent": self.agent_name,
            "total_points": float(sum(net_pts)),
            "hits_count": int(hits_count),
            "hits_points": int(hits_pts),
            "total_transfers": int(total_transfers),
            "transfers_per_gw": float(total_transfers / max(n_gws - 1, 1)),
            "avg_points_per_gw": float(np.mean(net_pts)),
            "best_gw_points": float(best_r.net_points),
            "best_gw": int(best_r.gameweek),
            "worst_gw_points": float(worst_r.net_points),
            "worst_gw": int(worst_r.gameweek),
            "captain_points_total": float(cap_doubled_total),
            "captain_raw_points_total": float(cap_raw_total),
            "captain_success_rate": float(cap_successes / n_gws) if n_gws > 0 else 0.0,
            "captain_successes": int(cap_successes),
            "n_gws": int(n_gws),
            "final_squad_selling_value": final_r.squad_selling_value_tenths / 10.0,
            "final_squad_market_value": final_r.squad_market_value_tenths / 10.0,
            "final_bank": final_r.bank_tenths / 10.0,
            "forced_club_fixes": sum(1 for r in self.gw_records if r.forced_club_compliance),
        }


def assert_no_actual_columns(decision_df: pd.DataFrame, expected_gw: int) -> None:
    """Structural leakage guard: decision_df must never contain actuals or future GWs."""
    leaked = FORBIDDEN_DECISION_COLUMNS & set(decision_df.columns)
    if leaked:
        raise AssertionError(
            f"LEAKAGE VIOLATION: decision_df contains forbidden actual columns {sorted(leaked)}"
        )
    if not decision_df.empty and not (decision_df["gameweek"] == expected_gw).all():
        bad_gws = sorted(set(decision_df["gameweek"].unique()) - {expected_gw})
        raise AssertionError(
            f"LEAKAGE VIOLATION: decision_df for GW {expected_gw} contains rows from GWs {bad_gws}"
        )


def aggregate_gw_frame(df: pd.DataFrame, score_cols: Sequence[str]) -> pd.DataFrame:
    """Aggregate player rows within each gameweek (summing DGW expected/actual points & minutes).

    Handles both pre-aggregated frames (expected_points.parquet) and multi-row DGW frames.
    """
    if df.empty:
        return df.copy()

    agg_spec: dict[str, tuple[str, Any]] = {
        "player_name": ("player_name", "first"),
        "position": ("position", "first"),
        "team": ("team", "last"),
        "value": ("value", "first"),
        "total_points": ("total_points", "sum"),
        "minutes": ("minutes", "sum"),
    }
    if "n_fixtures" in df.columns:
        agg_spec["n_fixtures"] = ("n_fixtures", "sum")
    else:
        agg_spec["n_fixtures"] = ("total_points", "size")

    for col in score_cols:
        if col in df.columns and col != "total_points":
            agg_spec[col] = (col, "sum")

    out = df.groupby(["gameweek", "player_key"], as_index=False).agg(**agg_spec)
    out["gameweek"] = out["gameweek"].astype(int)
    out["value"] = pd.to_numeric(out["value"], errors="raise").round().astype(int)
    out["minutes"] = pd.to_numeric(out["minutes"], errors="raise").round().astype(int)
    out["total_points"] = pd.to_numeric(out["total_points"], errors="raise").astype(float)
    out["n_fixtures"] = out["n_fixtures"].astype(int)
    for col in score_cols:
        if col in out.columns and col != "total_points":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)

    return out.sort_values(["gameweek", "player_key"], kind="mergesort").reset_index(drop=True)


class SeasonDataset:
    """Holds one season's pre-deadline and post-GW reveal views, strictly separated."""

    def __init__(
        self,
        df: pd.DataFrame,
        score_cols: Sequence[str] = ("expected_points_total", "last5_pred"),
    ) -> None:
        required = {"gameweek", "player_key", "player_name", "position", "team", "value", "total_points", "minutes"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"SeasonDataset missing required columns: {missing}")

        agg_df = aggregate_gw_frame(df, score_cols=score_cols)
        self.score_cols = tuple(c for c in score_cols if c in agg_df.columns)
        self.gameweeks: tuple[int, ...] = tuple(sorted(int(g) for g in agg_df["gameweek"].unique()))

        # Separate pre-deadline info from actual reveal info at construction time!
        self._pre_deadline_by_gw: dict[int, pd.DataFrame] = {}
        self._reveal_by_gw: dict[int, pd.DataFrame] = {}

        pre_cols = ["gameweek", "player_key", "player_name", "position", "team", "value", "n_fixtures", *self.score_cols]
        # Keep Oracle score ONLY in reveal map so pre_deadline_by_gw never stores actuals.
        for gw in self.gameweeks:
            sub = agg_df[agg_df["gameweek"] == gw].reset_index(drop=True)
            self._pre_deadline_by_gw[gw] = sub[pre_cols].copy()
            self._reveal_by_gw[gw] = sub[["player_key", "total_points", "minutes"]].copy()

    def build_decision_df(
        self,
        gw: int,
        score_source: str,
        owned_ids: Sequence[str] = (),
        last_known_meta: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> pd.DataFrame:
        """Build a strictly leakage-free decision DataFrame for GW `gw`.

        - Contains NO actual columns (`total_points`, `minutes`) and NO rows from other GWs.
        - `score_source == "__oracle__"` is explicitly reserved for OracleAgent hindsight bound.
        - Blank-GW owned players (not present in GW `gw`) are appended with `playable=False`,
          `score=0.0`, and their most recent prior `value`/`team` from `last_known_meta`.
        """
        base = self._pre_deadline_by_gw[gw].copy()
        if score_source == "__oracle__":
            rev = self._reveal_by_gw[gw].set_index("player_key")["total_points"]
            base["score"] = base["player_key"].map(rev).fillna(0.0).astype(float)
        elif score_source == "__zero__":
            base["score"] = 0.0
        else:
            if score_source not in base.columns:
                raise ValueError(f"Unknown score_source '{score_source}'; available: {self.score_cols}")
            base["score"] = base[score_source].astype(float)

        if "last5_pred" in base.columns:
            base["last5_pred"] = base["last5_pred"].astype(float)
        else:
            base["last5_pred"] = 0.0

        base["playable"] = True
        decision_df = base[list(DECISION_COLUMNS)].copy()

        # Append owned players who have a Blank GW (no row in GW `gw`).
        present_keys = set(decision_df["player_key"])
        blank_rows: list[dict[str, Any]] = []
        meta_map = last_known_meta or {}
        for pid in owned_ids:
            if pid not in present_keys:
                if pid not in meta_map:
                    raise ValueError(f"Owned blank-GW player '{pid}' missing from last_known_meta")
                m = meta_map[pid]
                blank_rows.append(
                    {
                        "gameweek": int(gw),
                        "player_key": pid,
                        "player_name": m["player_name"],
                        "position": m["position"],
                        "team": m["team"],
                        "value": int(m["value"]),
                        "score": 0.0,
                        "last5_pred": 0.0,
                        "playable": False,
                        "n_fixtures": 0,
                    }
                )
        if blank_rows:
            decision_df = pd.concat([decision_df, pd.DataFrame(blank_rows)], ignore_index=True)

        decision_df = decision_df.sort_values("player_key", kind="mergesort").reset_index(drop=True)
        assert_no_actual_columns(decision_df, expected_gw=gw)
        return decision_df

    def get_reveal_maps(self, gw: int) -> tuple[dict[str, float], dict[str, int]]:
        """Reveal actual points and minutes for GW `gw` (call ONLY after decision is locked)."""
        rev = self._reveal_by_gw[gw]
        pts = dict(zip(rev["player_key"], rev["total_points"].astype(float)))
        mins = dict(zip(rev["player_key"], rev["minutes"].astype(int)))
        return pts, mins


def inspect_and_load_season(
    repo_root: Path,
    season: str = TARGET_SEASON,
    verbose: bool = True,
) -> tuple[SeasonDataset, dict[str, Any]]:
    """Inspect expected_points.parquet schema and load aligned SeasonDataset for `season`."""
    ep_path = repo_root / "data" / "expected_points.parquet"
    feat_path = repo_root / "data" / "features.parquet"
    raw_dir = repo_root / "data" / "raw"

    ep = pd.read_parquet(ep_path)
    if verbose:
        print("=== data/expected_points.parquet schema ===")
        print(f"Shape: {ep.shape}")
        print(f"Columns ({len(ep.columns)}): {list(ep.columns)}")

    ep_s = ep[ep["season"] == season].copy()
    if ep_s.empty:
        raise ValueError(f"No rows found for season '{season}' in {ep_path}")

    # Load raw merged_gw across all seasons to reproduce exact player_key collision disambiguation
    # from src/load_history.py (ensuring 100% 1-to-1 join with expected_points.parquet).
    aliases = load_player_aliases(repo_root / "data" / "player_aliases.csv")
    season_dirs = sorted(
        d for d in raw_dir.iterdir() if d.is_dir() and _find_merged_gw_path(d) is not None
    )
    raw_frames = []
    am_dropped_by_season: dict[str, int] = {}
    for sdir in season_dirs:
        gw_path = _find_merged_gw_path(sdir)
        assert gw_path is not None
        raw = pd.read_csv(gw_path, low_memory=False)
        gw_col = "GW" if "GW" in raw.columns else "round"
        part = pd.DataFrame(
            {
                "season": sdir.name,
                "gameweek": pd.to_numeric(raw[gw_col], errors="raise").astype(int),
                "player_key": [make_player_key(n, aliases=aliases) for n in raw["name"]],
                "position": raw["position"].astype(str).str.upper().replace({"GKP": "GK"}),
                "team": raw["team"].astype(str),
                "value": pd.to_numeric(raw["value"], errors="raise").astype(int),
                "minutes": pd.to_numeric(raw["minutes"], errors="raise").astype(int),
                "kickoff_time": pd.to_datetime(raw["kickoff_time"], utc=True, errors="raise"),
                "fixture": raw["fixture"] if "fixture" in raw.columns else -1,
            }
        )
        if "element" in raw.columns:
            part["_element"] = raw["element"]
        am_mask = part["position"] == "AM"
        am_dropped_by_season[sdir.name] = int(am_mask.sum())
        part = part[~am_mask].copy()
        raw_frames.append(part)

    all_raw = pd.concat(raw_frames, ignore_index=True)
    all_raw = _disambiguate_same_season_collisions(all_raw)
    raw_s = all_raw[all_raw["season"] == season].copy()
    dup_same_fixture = int(raw_s.duplicated(subset=["gameweek", "player_key", "fixture"]).sum())

    raw_s_gw = (
        raw_s.sort_values(["gameweek", "player_key", "kickoff_time"], kind="mergesort")
        .groupby(["gameweek", "player_key"], as_index=False)
        .agg(
            team=("team", "last"),
            value=("value", "first"),
            minutes=("minutes", "sum"),
        )
    )

    # Load Last-5-GW baseline prediction from features.parquet (aggregated identically to evaluate.py).
    feat = pd.read_parquet(feat_path, columns=["season", "gameweek", "player_key", "points_roll_5"])
    f_s = feat[feat["season"] == season].copy()
    l5_all_nan_rows = int(f_s.groupby(["gameweek", "player_key"])["points_roll_5"].count().eq(0).sum())
    last5_gw = (
        f_s.groupby(["gameweek", "player_key"], as_index=False)
        .agg(last5_pred=("points_roll_5", "sum"))
    )

    merged = ep_s.merge(raw_s_gw, on=["gameweek", "player_key"], how="inner")
    if len(merged) != len(ep_s):
        raise ValueError(
            f"Alignment mismatch for {season} between expected_points.parquet ({len(ep_s)} rows) "
            f"and raw merged_gw ({len(merged)} matched rows)."
        )

    merged = merged.merge(last5_gw, on=["gameweek", "player_key"], how="left")
    merged["last5_pred"] = merged["last5_pred"].fillna(0.0).astype(float)

    present_gws = sorted(int(g) for g in merged["gameweek"].unique())
    missing_gws = sorted(set(range(1, 39)) - set(present_gws))
    blank_gws = {
        int(gw): 20 - int(cnt)
        for gw, cnt in merged.groupby("gameweek")["team"].nunique().items()
        if cnt < 20
    }
    bgw_set = set(blank_gws.keys())
    non_bgw_gap_players = 0
    for _pk, grp in merged.groupby("player_key"):
        pgws = set(int(g) for g in grp["gameweek"])
        after_first = {g for g in present_gws if g >= min(pgws)} - bgw_set
        if after_first - pgws:
            non_bgw_gap_players += 1

    meta = {
        "season": season,
        "n_rows": int(len(merged)),
        "n_players": int(merged["player_key"].nunique()),
        "n_gameweeks": int(len(present_gws)),
        "missing_gws": missing_gws,
        "dgw_player_gws": int((merged["n_fixtures"] > 1).sum()),
        "blank_gws": blank_gws,
        "am_rows_dropped": int(am_dropped_by_season.get(season, 0)),
        "dup_same_fixture_rows": dup_same_fixture,
        "non_bgw_gap_players": non_bgw_gap_players,
        "club_changes": int((merged.groupby("player_key")["team"].nunique() > 1).sum()),
        "l5_all_nan_rows": l5_all_nan_rows,
        "value_min_m": float(merged["value"].min() / 10.0),
        "value_max_m": float(merged["value"].max() / 10.0),
    }
    if verbose:
        print(
            f"Aligned {season} rows: {meta['n_rows']:,} "
            f"({meta['n_players']} players, {meta['n_gameweeks']} GWs, missing={missing_gws})"
        )
        print(
            f"Price range: £{meta['value_min_m']:.1f}m – £{meta['value_max_m']:.1f}m | "
            f"Blank GWs (missing teams): {meta['blank_gws']}"
        )

    dataset = SeasonDataset(merged, score_cols=("expected_points_total", "last5_pred"))
    return dataset, meta


def inspect_and_load_2025_26(
    repo_root: Path,
    verbose: bool = True,
) -> tuple[SeasonDataset, dict[str, Any]]:
    """Backwards-compatible loader for 2025-26."""
    return inspect_and_load_season(repo_root, season=TARGET_SEASON, verbose=verbose)


# ---------------------------------------------------------------------------
# Lineup selection & MILP optimization
# ---------------------------------------------------------------------------


def select_starting_xi(
    squad_df: pd.DataFrame,
) -> tuple[tuple[str, ...], str, tuple[str, ...], str, str, float]:
    """Select the exact optimal 11-man XI, bench GK, ordered bench outfield, captain & vice.

    - Strictly avoids putting non-playable (blank GW) players in the XI whenever ANY valid
      11-player playable formation exists.
    - Optimizes XI + captain (captain counted twice).
    - Bench outfield is ordered by (playable, score) descending.
    """
    if len(squad_df) != rules.SQUAD_SIZE:
        raise ValueError(f"Expected {rules.SQUAD_SIZE} squad players, got {len(squad_df)}")

    by_pos: dict[str, list[dict[str, Any]]] = {p: [] for p in rules.POSITION_ORDER}
    for row in squad_df.to_dict("records"):
        by_pos[row["position"]].append(row)

    # Sort deterministically: playable first, then score desc, then player_key asc.
    for pos in rules.POSITION_ORDER:
        by_pos[pos].sort(key=lambda r: (not bool(r["playable"]), -float(r["score"]), r["player_key"]))

    # GK: always pick best playable GK (index 0) as starter, index 1 as bench GK.
    start_gk = by_pos["GK"][0]
    bench_gk = by_pos["GK"][1]

    best_obj = -np.inf
    best_xi_rows: list[dict[str, Any]] | None = None
    best_bench_out_rows: list[dict[str, Any]] | None = None
    best_cap_row: dict[str, Any] | None = None
    best_vc_row: dict[str, Any] | None = None
    best_true_xpts = -np.inf

    def _effective_rank_score(r: dict[str, Any]) -> float:
        return float(r["score"]) if bool(r["playable"]) else -_BLANK_XI_PENALTY

    for n_def, n_mid, n_fwd in rules.VALID_OUTFIELD_FORMATIONS:
        xi_rows = (
            [start_gk]
            + by_pos["DEF"][:n_def]
            + by_pos["MID"][:n_mid]
            + by_pos["FWD"][:n_fwd]
        )
        bench_out = (
            by_pos["DEF"][n_def:]
            + by_pos["MID"][n_mid:]
            + by_pos["FWD"][n_fwd:]
        )

        # Captain = highest (playable, score) in XI; vice = second highest.
        xi_ranked = sorted(
            xi_rows,
            key=lambda r: (not bool(r["playable"]), -float(r["score"]), r["player_key"]),
        )
        cap = xi_ranked[0]
        vc = xi_ranked[1]

        obj = sum(_effective_rank_score(r) for r in xi_rows) + _effective_rank_score(cap)
        true_xpts = (
            sum(float(r["score"]) if bool(r["playable"]) else 0.0 for r in xi_rows)
            + (float(cap["score"]) if bool(cap["playable"]) else 0.0)
        )

        if obj > best_obj + 1e-12:
            best_obj = obj
            best_xi_rows = xi_rows
            best_bench_out_rows = bench_out
            best_cap_row = cap
            best_vc_row = vc
            best_true_xpts = true_xpts

    assert best_xi_rows is not None and best_bench_out_rows is not None
    assert best_cap_row is not None and best_vc_row is not None

    # Order bench outfield by (playable desc, score desc, player_key asc).
    best_bench_out_rows.sort(
        key=lambda r: (not bool(r["playable"]), -float(r["score"]), r["player_key"])
    )

    xi_ids = tuple(r["player_key"] for r in best_xi_rows)
    bench_out_ids = tuple(r["player_key"] for r in best_bench_out_rows)
    return (
        xi_ids,
        str(bench_gk["player_key"]),
        bench_out_ids,
        str(best_cap_row["player_key"]),
        str(best_vc_row["player_key"]),
        float(best_true_xpts),
    )


def choose_captain_and_vice(
    xi_df: pd.DataFrame,
    decision_df: pd.DataFrame,
    captain_rule: str = "R0",
) -> tuple[str, str]:
    """Select (captain_id, vice_captain_id) from the locked 11-player XI under `captain_rule`.

    Rules (fixed in advance):
    - R0: highest expected_points_total (`score`) within the XI.
    - R1: highest points_roll_5 (`last5_pred`) within the XI.
    - R2: highest average of the two ranks (expected_points_total rank and points_roll_5 rank)
          within the XI; ties broken by expected_points_total.
    - R3: highest expected_points_total among XI players whose price is in the top 20% of their
          position that GW (value >= 80th percentile); fall back to R0 if none (or for vice if 1).
    """
    if captain_rule not in CAPTAIN_RULES:
        raise ValueError(f"Unknown captain_rule '{captain_rule}'; expected one of {CAPTAIN_RULES}")
    if len(xi_df) < 2:
        raise ValueError(f"XI must contain at least 2 players, got {len(xi_df)}")

    df = xi_df.copy().reset_index(drop=True)
    if "last5_pred" not in df.columns:
        df["last5_pred"] = 0.0
    rows = df.to_dict("records")

    r0_ranked = sorted(
        rows,
        key=lambda r: (not bool(r["playable"]), -float(r["score"]), str(r["player_key"])),
    )

    if captain_rule == "R0":
        return str(r0_ranked[0]["player_key"]), str(r0_ranked[1]["player_key"])

    if captain_rule == "R1":
        r1_ranked = sorted(
            rows,
            key=lambda r: (
                not bool(r["playable"]),
                -float(r["last5_pred"]),
                -float(r["score"]),
                str(r["player_key"]),
            ),
        )
        return str(r1_ranked[0]["player_key"]), str(r1_ranked[1]["player_key"])

    if captain_rule == "R2":
        rank_ep = df["score"].astype(float).rank(method="average", ascending=True).to_numpy()
        rank_l5 = df["last5_pred"].astype(float).rank(method="average", ascending=True).to_numpy()
        avg_ranks = 0.5 * (rank_ep + rank_l5)
        indexed = list(zip(rows, avg_ranks))
        indexed.sort(
            key=lambda pair: (
                not bool(pair[0]["playable"]),
                -float(pair[1]),
                -float(pair[0]["score"]),
                str(pair[0]["player_key"]),
            )
        )
        return str(indexed[0][0]["player_key"]), str(indexed[1][0]["player_key"])

    # R3: top 20% price within position that GW (>= 80th percentile among playable players)
    pool = decision_df[decision_df["playable"]]
    if pool.empty:
        pool = decision_df
    pos_p80 = {
        str(pos): float(np.percentile(grp["value"].to_numpy(dtype=float), 80.0))
        for pos, grp in pool.groupby("position", sort=False)
    }
    qualifying = [
        r
        for r in r0_ranked
        if bool(r["playable"]) and float(r["value"]) >= pos_p80.get(str(r["position"]), float("inf"))
    ]
    qual_keys = {str(r["player_key"]) for r in qualifying}
    fallback = [r for r in r0_ranked if str(r["player_key"]) not in qual_keys]
    ordered = qualifying + fallback
    return str(ordered[0]["player_key"]), str(ordered[1]["player_key"])


def solve_initial_squad_milp(
    decision_df: pd.DataFrame,
    budget_tenths: int = rules.INITIAL_BUDGET_TENTHS,
    use_pruning: bool = True,
    mip_rel_gap: float | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], str, tuple[str, ...], str, str, float, int]:
    """GW1 MILP: maximize sum(XI score) + 0.1 * sum(bench score) subject to FPL rules."""
    df = (
        _prune_dominated_candidates(decision_df, keep_ids=set())
        if use_pruning
        else decision_df.reset_index(drop=True)
    )
    n = len(df)
    if n < rules.SQUAD_SIZE:
        raise ValueError(f"Need at least {rules.SQUAD_SIZE} players, got {n}")

    scores = df["score"].to_numpy(dtype=float)
    playable = df["playable"].to_numpy(dtype=bool)
    values = df["value"].to_numpy(dtype=float)
    positions = df["position"].to_numpy()
    teams = df["team"].to_numpy()

    # Variables: [s_0..s_{n-1}, y_0..y_{n-1}]
    # XI score + 0.1 * bench score = sum(0.1 * score * s_i + 0.9 * score * y_i)
    num_vars = 2 * n
    w_bench = rules.BENCH_OBJECTIVE_WEIGHT
    c_obj = np.zeros(num_vars, dtype=float)
    eff_scores = np.where(playable, scores, 0.0)
    c_obj[:n] = -w_bench * eff_scores
    c_obj[n:] = -(1.0 - w_bench) * eff_scores + np.where(playable, 0.0, _BLANK_XI_PENALTY)

    data: list[float] = []
    row_ind: list[int] = []
    col_ind: list[int] = []
    lb_c: list[float] = []
    ub_c: list[float] = []
    r_idx = 0

    def add_row(cols: Sequence[int] | np.ndarray, vals: Sequence[float] | np.ndarray, lo: float, hi: float) -> None:
        nonlocal r_idx
        cols_arr = np.asarray(cols, dtype=int)
        vals_arr = np.asarray(vals, dtype=float)
        row_ind.extend([r_idx] * len(cols_arr))
        col_ind.extend(cols_arr.tolist())
        data.extend(vals_arr.tolist())
        lb_c.append(lo)
        ub_c.append(hi)
        r_idx += 1

    all_s = np.arange(n, dtype=int)
    all_y = np.arange(n, 2 * n, dtype=int)

    # 1. Squad size == 15
    add_row(all_s, np.ones(n), float(rules.SQUAD_SIZE), float(rules.SQUAD_SIZE))
    # 2. XI size == 11
    add_row(all_y, np.ones(n), float(rules.XI_SIZE), float(rules.XI_SIZE))
    # 3. Budget <= budget_tenths
    add_row(all_s, values, -np.inf, float(budget_tenths))
    # 4. Squad position quotas
    for pos, quota in rules.SQUAD_POSITIONS.items():
        idx = np.flatnonzero(positions == pos)
        add_row(idx, np.ones(len(idx)), float(quota), float(quota))
    # 5. XI formation bounds
    for pos in rules.POSITION_ORDER:
        idx = np.flatnonzero(positions == pos)
        add_row(
            n + idx,
            np.ones(len(idx)),
            float(rules.XI_MIN_POSITIONS[pos]),
            float(rules.XI_MAX_POSITIONS[pos]),
        )
    # 6. Max 3 per club
    for club in np.unique(teams):
        idx = np.flatnonzero(teams == club)
        add_row(idx, np.ones(len(idx)), 0.0, float(rules.MAX_PER_CLUB))
    # 7. Linking y_i - s_i <= 0
    for i in range(n):
        row_ind.extend([r_idx, r_idx])
        col_ind.extend([n + i, i])
        data.extend([1.0, -1.0])
        lb_c.append(-np.inf)
        ub_c.append(0.0)
        r_idx += 1

    A = csc_matrix((data, (row_ind, col_ind)), shape=(r_idx, num_vars))
    milp_opts = {"mip_rel_gap": float(mip_rel_gap)} if mip_rel_gap is not None else None
    res = milp(
        c=c_obj,
        integrality=np.ones(num_vars, dtype=int),
        bounds=Bounds(lb=np.zeros(num_vars), ub=np.ones(num_vars)),
        constraints=LinearConstraint(A, np.asarray(lb_c), np.asarray(ub_c)),
        options=milp_opts,
    )
    if not res.success:
        raise RuntimeError(f"Initial GW1 MILP failed: {res.message}")

    sol = np.round(res.x).astype(int)
    squad_mask = sol[:n] == 1
    squad_df = df.loc[squad_mask].copy()
    squad_ids = tuple(sorted(squad_df["player_key"].tolist()))
    bank_tenths = int(budget_tenths - int(squad_df["value"].sum()))

    xi_ids, bench_gk_id, bench_out_ids, cap_id, vc_id, expected_xi_pts = select_starting_xi(squad_df)
    return squad_ids, xi_ids, bench_gk_id, bench_out_ids, cap_id, vc_id, expected_xi_pts, bank_tenths


@dataclass(frozen=True)
class TransferPlan:
    """Candidate transfer plan for GW t >= 2."""

    n_transfers: int
    squad_ids: tuple[str, ...]
    xi_ids: tuple[str, ...]
    bench_gk_id: str
    bench_outfield_ids: tuple[str, ...]
    captain_id: str
    vice_captain_id: str
    expected_xi_points: float  # Captain counted twice
    hit_points: int
    net_value: float
    bank_tenths_after: int
    transfers_out: tuple[str, ...]
    transfers_in: tuple[str, ...]


def solve_transfer_plan_milp(
    decision_df: pd.DataFrame,
    current_squad_ids: Sequence[str],
    purchase_prices: Mapping[str, int],
    bank_tenths: int,
    free_transfers: int,
    n_transfers: int,
    use_pruning: bool = True,
    mip_rel_gap: float | None = None,
) -> TransferPlan | None:
    """Solve exact MILP for making exactly `n_transfers` transfers in GW t >= 2.

    Maximizes expected XI points (captain counted twice) subject to FPL selling-price
    budget, position quotas, club <= 3, and valid XI formation.
    Returns None if infeasible.
    """
    owned_set = set(current_squad_ids)
    df = (
        decision_df.reset_index(drop=True)
        if (n_transfers == 0 or not use_pruning)
        else _prune_dominated_candidates(decision_df, keep_ids=owned_set, max_buy=n_transfers)
    )
    n = len(df)
    keys = df["player_key"].tolist()
    key_to_idx = {k: i for i, k in enumerate(keys)}

    missing_owned = [p for p in owned_set if p not in key_to_idx]
    if missing_owned:
        raise ValueError(f"Owned players missing from decision_df: {missing_owned}")

    values = df["value"].to_numpy(dtype=int)
    scores = df["score"].to_numpy(dtype=float)
    playable = df["playable"].to_numpy(dtype=bool)
    positions = df["position"].to_numpy()
    teams = df["team"].to_numpy()

    # Exact selling price for owned players, buying price for non-owned players.
    owned_indices = np.array([key_to_idx[p] for p in sorted(owned_set)], dtype=int)
    eff_costs = values.astype(float).copy()
    total_sell_value = 0
    for idx in owned_indices:
        pid = keys[idx]
        sp = rules.selling_price_tenths(purchase_prices[pid], int(values[idx]))
        eff_costs[idx] = float(sp)
        total_sell_value += sp

    liquidation_funds = int(bank_tenths) + int(total_sell_value)
    hit_pts = rules.compute_transfer_hit(n_transfers, free_transfers)

    # Fast exact path for 0 transfers (no MILP needed).
    if n_transfers == 0:
        squad_df = df.iloc[owned_indices].copy()
        xi_ids, bench_gk_id, bench_out_ids, cap_id, vc_id, exp_xi = select_starting_xi(squad_df)
        return TransferPlan(
            n_transfers=0,
            squad_ids=tuple(sorted(owned_set)),
            xi_ids=xi_ids,
            bench_gk_id=bench_gk_id,
            bench_outfield_ids=bench_out_ids,
            captain_id=cap_id,
            vice_captain_id=vc_id,
            expected_xi_points=exp_xi,
            hit_points=0,
            net_value=exp_xi,
            bank_tenths_after=int(bank_tenths),
            transfers_out=(),
            transfers_in=(),
        )

    # MILP for n_transfers in {1, 2, 3}:
    # Variables: [s_0..s_{n-1}, y_0..y_{n-1}, c_0..c_{n-1}]
    num_vars = 3 * n
    eff_scores = np.where(playable, scores, 0.0)
    blank_pen = np.where(playable, 0.0, _BLANK_XI_PENALTY)

    c_obj = np.zeros(num_vars, dtype=float)
    c_obj[n : 2 * n] = -eff_scores + blank_pen
    c_obj[2 * n :] = -eff_scores + blank_pen

    data: list[float] = []
    row_ind: list[int] = []
    col_ind: list[int] = []
    lb_c: list[float] = []
    ub_c: list[float] = []
    r_idx = 0

    def add_row(cols: Sequence[int] | np.ndarray, vals: Sequence[float] | np.ndarray, lo: float, hi: float) -> None:
        nonlocal r_idx
        cols_arr = np.asarray(cols, dtype=int)
        vals_arr = np.asarray(vals, dtype=float)
        row_ind.extend([r_idx] * len(cols_arr))
        col_ind.extend(cols_arr.tolist())
        data.extend(vals_arr.tolist())
        lb_c.append(lo)
        ub_c.append(hi)
        r_idx += 1

    all_s = np.arange(n, dtype=int)
    all_y = np.arange(n, 2 * n, dtype=int)
    all_c = np.arange(2 * n, 3 * n, dtype=int)

    # 1. Squad size == 15
    add_row(all_s, np.ones(n), float(rules.SQUAD_SIZE), float(rules.SQUAD_SIZE))
    # 2. XI size == 11
    add_row(all_y, np.ones(n), float(rules.XI_SIZE), float(rules.XI_SIZE))
    # 3. Captain count == 1
    add_row(all_c, np.ones(n), 1.0, 1.0)
    # 4. Exact transfer count: sum_{i in owned} s_i == 15 - n_transfers
    keep_count = float(rules.SQUAD_SIZE - n_transfers)
    add_row(owned_indices, np.ones(len(owned_indices)), keep_count, keep_count)
    # 5. Exact selling-price budget constraint: sum_i eff_cost_i * s_i <= bank + sum_{owned} sell_i
    add_row(all_s, eff_costs, -np.inf, float(liquidation_funds))
    # 6. Squad position quotas
    for pos, quota in rules.SQUAD_POSITIONS.items():
        idx = np.flatnonzero(positions == pos)
        add_row(idx, np.ones(len(idx)), float(quota), float(quota))
    # 7. XI formation bounds
    for pos in rules.POSITION_ORDER:
        idx = np.flatnonzero(positions == pos)
        add_row(
            n + idx,
            np.ones(len(idx)),
            float(rules.XI_MIN_POSITIONS[pos]),
            float(rules.XI_MAX_POSITIONS[pos]),
        )
    # 8. Max 3 per club (using current GW teams)
    for club in np.unique(teams):
        idx = np.flatnonzero(teams == club)
        add_row(idx, np.ones(len(idx)), 0.0, float(rules.MAX_PER_CLUB))
    # 9. Linking: y_i - s_i <= 0 and c_i - y_i <= 0
    for i in range(n):
        row_ind.extend([r_idx, r_idx])
        col_ind.extend([n + i, i])
        data.extend([1.0, -1.0])
        lb_c.append(-np.inf)
        ub_c.append(0.0)
        r_idx += 1
    for i in range(n):
        row_ind.extend([r_idx, r_idx])
        col_ind.extend([2 * n + i, n + i])
        data.extend([1.0, -1.0])
        lb_c.append(-np.inf)
        ub_c.append(0.0)
        r_idx += 1

    A = csc_matrix((data, (row_ind, col_ind)), shape=(r_idx, num_vars))
    milp_opts = {"mip_rel_gap": float(mip_rel_gap)} if mip_rel_gap is not None else None
    res = milp(
        c=c_obj,
        integrality=np.ones(num_vars, dtype=int),
        bounds=Bounds(lb=np.zeros(num_vars), ub=np.ones(num_vars)),
        constraints=LinearConstraint(A, np.asarray(lb_c), np.asarray(ub_c)),
        options=milp_opts,
    )
    if not res.success:
        return None

    sol = np.round(res.x).astype(int)
    new_squad_mask = sol[:n] == 1
    new_squad_df = df.loc[new_squad_mask].copy()
    new_squad_ids = tuple(sorted(new_squad_df["player_key"].tolist()))
    new_squad_set = set(new_squad_ids)

    transfers_out = tuple(sorted(owned_set - new_squad_set))
    transfers_in = tuple(sorted(new_squad_set - owned_set))
    if len(transfers_out) != n_transfers or len(transfers_in) != n_transfers:
        raise RuntimeError(
            f"Transfer count mismatch: expected {n_transfers}, got out={len(transfers_out)}, in={len(transfers_in)}"
        )

    # Exact integer-tenths bank update
    sell_proceeds = sum(
        rules.selling_price_tenths(purchase_prices[p], int(values[key_to_idx[p]]))
        for p in transfers_out
    )
    buy_cost = sum(int(values[key_to_idx[p]]) for p in transfers_in)
    new_bank = int(bank_tenths) + int(sell_proceeds) - int(buy_cost)
    if new_bank < 0:
        raise RuntimeError(f"Negative bank after MILP transfer plan: {new_bank}")

    # Re-derive exact XI/bench/captain/vice deterministically from chosen 15
    xi_ids, bench_gk_id, bench_out_ids, cap_id, vc_id, exp_xi = select_starting_xi(new_squad_df)
    return TransferPlan(
        n_transfers=n_transfers,
        squad_ids=new_squad_ids,
        xi_ids=xi_ids,
        bench_gk_id=bench_gk_id,
        bench_outfield_ids=bench_out_ids,
        captain_id=cap_id,
        vice_captain_id=vc_id,
        expected_xi_points=exp_xi,
        hit_points=hit_pts,
        net_value=exp_xi - float(hit_pts),
        bank_tenths_after=new_bank,
        transfers_out=transfers_out,
        transfers_in=transfers_in,
    )


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------


class BaseAgent:
    """Base interface for all FPL simulation agents."""

    name: str
    score_source: str
    allow_midseason_club_exception: bool = False

    def decide_gw1(
        self,
        gw: int,
        decision_df: pd.DataFrame,
    ) -> tuple[GameweekDecision, SquadState]:
        raise NotImplementedError

    def decide_next_gw(
        self,
        gw: int,
        state: SquadState,
        decision_df: pd.DataFrame,
    ) -> tuple[GameweekDecision, SquadState]:
        raise NotImplementedError


def _update_last_known_meta(
    prev_meta: Mapping[str, Mapping[str, Any]],
    decision_df: pd.DataFrame,
    squad_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Carry forward latest pre-deadline metadata for owned players (strictly <= current GW)."""
    meta = {k: dict(v) for k, v in prev_meta.items()}
    sub = decision_df[decision_df["player_key"].isin(squad_ids)]
    for row in sub.to_dict("records"):
        meta[row["player_key"]] = {
            "player_name": row["player_name"],
            "position": row["position"],
            "team": row["team"],
            "value": int(row["value"]),
        }
    return meta


class OptimizingAgent(BaseAgent):
    """MILP agent: picks GW1 squad and optimizes 0..3 transfers each GW with hit thresholds."""

    def __init__(
        self,
        name: str,
        score_source: str,
        allow_transfers: bool = True,
        free_transfer_min_gain: float = rules.FREE_TRANSFER_MIN_GAIN,
        paid_transfer_min_gain: float = rules.PAID_TRANSFER_MIN_GAIN,
        max_transfers_per_gw: int = rules.MAX_TRANSFERS_PER_GW,
        captain_rule: str = "R0",
    ) -> None:
        if captain_rule not in CAPTAIN_RULES:
            raise ValueError(f"Unknown captain_rule '{captain_rule}'; expected one of {CAPTAIN_RULES}")
        self.name = name
        self.score_source = score_source
        self.allow_transfers = allow_transfers
        self.free_transfer_min_gain = float(free_transfer_min_gain)
        self.paid_transfer_min_gain = float(paid_transfer_min_gain)
        self.max_transfers_per_gw = int(max_transfers_per_gw)
        self.captain_rule = captain_rule
        self.allow_midseason_club_exception = not allow_transfers

    def _min_required_gain(self, n_transfers: int, free_transfers: int) -> float:
        if n_transfers <= 0:
            return 0.0
        n_free = min(n_transfers, free_transfers)
        n_paid = max(0, n_transfers - free_transfers)
        return n_free * self.free_transfer_min_gain + n_paid * self.paid_transfer_min_gain

    def decide_gw1(
        self,
        gw: int,
        decision_df: pd.DataFrame,
    ) -> tuple[GameweekDecision, SquadState]:
        assert_no_actual_columns(decision_df, expected_gw=gw)
        squad_ids, xi_ids, bench_gk, bench_out, cap, vc, exp_xi, bank = solve_initial_squad_milp(
            decision_df, budget_tenths=rules.INITIAL_BUDGET_TENTHS
        )
        if self.captain_rule != "R0":
            xi_df = decision_df[decision_df["player_key"].isin(xi_ids)].copy()
            cap, vc = choose_captain_and_vice(xi_df, decision_df, captain_rule=self.captain_rule)
        val_map = dict(zip(decision_df["player_key"], decision_df["value"].astype(int)))
        purchase_prices = {p: val_map[p] for p in squad_ids}
        meta = _update_last_known_meta({}, decision_df, squad_ids)

        decision = GameweekDecision(
            gameweek=gw,
            transfers_out=(),
            transfers_in=(),
            squad_ids=squad_ids,
            xi_ids=xi_ids,
            bench_gk_id=bench_gk,
            bench_outfield_ids=bench_out,
            captain_id=cap,
            vice_captain_id=vc,
            hit_points=0,
            free_transfers_before=0,
            free_transfers_after=rules.GW2_INITIAL_FREE_TRANSFERS,
            bank_tenths_after=bank,
            expected_xi_points=exp_xi,
        )
        state = SquadState(
            squad_ids=squad_ids,
            purchase_prices=purchase_prices,
            bank_tenths=bank,
            free_transfers=rules.GW2_INITIAL_FREE_TRANSFERS,
            last_known_meta=meta,
        )
        return decision, state

    def decide_next_gw(
        self,
        gw: int,
        state: SquadState,
        decision_df: pd.DataFrame,
    ) -> tuple[GameweekDecision, SquadState]:
        assert_no_actual_columns(decision_df, expected_gw=gw)

        team_map = dict(zip(decision_df["player_key"], decision_df["team"]))
        val_map = dict(zip(decision_df["player_key"], decision_df["value"].astype(int)))

        plan_0 = solve_transfer_plan_milp(
            decision_df=decision_df,
            current_squad_ids=state.squad_ids,
            purchase_prices=state.purchase_prices,
            bank_tenths=state.bank_tenths,
            free_transfers=state.free_transfers,
            n_transfers=0,
        )
        assert plan_0 is not None

        club_counts_0 = Counter(team_map[p] for p in state.squad_ids)
        club_violation_0 = any(cnt > rules.MAX_PER_CLUB for cnt in club_counts_0.values())

        forced_fix = False
        chosen = plan_0

        if self.allow_transfers:
            candidates: list[TransferPlan] = []
            for k in range(1, self.max_transfers_per_gw + 1):
                plan_k = solve_transfer_plan_milp(
                    decision_df=decision_df,
                    current_squad_ids=state.squad_ids,
                    purchase_prices=state.purchase_prices,
                    bank_tenths=state.bank_tenths,
                    free_transfers=state.free_transfers,
                    n_transfers=k,
                )
                if plan_k is not None:
                    candidates.append(plan_k)

            if club_violation_0 and candidates:
                # Real-world mid-season transfer gave >3 players from one club; enforce club <= 3.
                chosen = max(candidates, key=lambda p: (p.net_value, -p.n_transfers))
                forced_fix = True
            else:
                eligible: list[TransferPlan] = [plan_0]
                for plan_k in candidates:
                    raw_gain = plan_k.expected_xi_points - plan_0.expected_xi_points
                    min_gain = self._min_required_gain(plan_k.n_transfers, state.free_transfers)
                    if raw_gain > min_gain:
                        eligible.append(plan_k)
                chosen = max(eligible, key=lambda p: (p.net_value, -p.n_transfers))

        # Update purchase prices: kept players retain original purchase price; new buys use current price.
        new_purchase_prices = {
            p: state.purchase_prices[p]
            for p in chosen.squad_ids
            if p in state.purchase_prices
        }
        for p in chosen.transfers_in:
            new_purchase_prices[p] = val_map[p]

        ft_after = (
            rules.next_free_transfers(state.free_transfers, chosen.n_transfers)
            if self.allow_transfers
            else rules.next_free_transfers(state.free_transfers, 0)
        )
        new_meta = _update_last_known_meta(state.last_known_meta, decision_df, chosen.squad_ids)

        cap_id = chosen.captain_id
        vc_id = chosen.vice_captain_id
        if self.captain_rule != "R0":
            xi_df = decision_df[decision_df["player_key"].isin(chosen.xi_ids)].copy()
            cap_id, vc_id = choose_captain_and_vice(xi_df, decision_df, captain_rule=self.captain_rule)

        decision = GameweekDecision(
            gameweek=gw,
            transfers_out=chosen.transfers_out,
            transfers_in=chosen.transfers_in,
            squad_ids=chosen.squad_ids,
            xi_ids=chosen.xi_ids,
            bench_gk_id=chosen.bench_gk_id,
            bench_outfield_ids=chosen.bench_outfield_ids,
            captain_id=cap_id,
            vice_captain_id=vc_id,
            hit_points=chosen.hit_points,
            free_transfers_before=state.free_transfers,
            free_transfers_after=ft_after,
            bank_tenths_after=chosen.bank_tenths_after,
            expected_xi_points=chosen.expected_xi_points,
            forced_club_compliance=forced_fix,
        )
        next_state = SquadState(
            squad_ids=chosen.squad_ids,
            purchase_prices=new_purchase_prices,
            bank_tenths=chosen.bank_tenths_after,
            free_transfers=ft_after,
            last_known_meta=new_meta,
        )
        return decision, next_state


class RandomValidAgent(BaseAgent):
    """Random valid GW1 squad, no transfers, random valid XI and random captain each GW."""

    def __init__(self, seed: int) -> None:
        self.name = f"RandomValidAgent(seed={seed})"
        self.score_source = "__zero__"
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.allow_midseason_club_exception = True

    def _sample_random_squad(self, decision_df: pd.DataFrame) -> tuple[tuple[str, ...], int]:
        by_pos = {
            pos: decision_df[decision_df["position"] == pos].reset_index(drop=True)
            for pos in rules.POSITION_ORDER
        }
        for _ in range(2000):
            chosen_parts = []
            for pos, quota in rules.SQUAD_POSITIONS.items():
                pool = by_pos[pos]
                idx = self.rng.choice(len(pool), size=quota, replace=False)
                chosen_parts.append(pool.iloc[idx])
            cand = pd.concat(chosen_parts, ignore_index=True)
            total_cost = int(cand["value"].sum())
            if total_cost > rules.INITIAL_BUDGET_TENTHS:
                continue
            if cand["team"].value_counts().max() > rules.MAX_PER_CLUB:
                continue
            squad_ids = tuple(sorted(cand["player_key"].tolist()))
            return squad_ids, int(rules.INITIAL_BUDGET_TENTHS - total_cost)

        # Fallback for tight synthetic budgets: solve MILP with random player scores.
        rand_df = decision_df.copy()
        rand_df["score"] = self.rng.uniform(0.0, 1.0, size=len(rand_df))
        squad_ids, _, _, _, _, _, _, bank = solve_initial_squad_milp(
            rand_df, budget_tenths=rules.INITIAL_BUDGET_TENTHS
        )
        return squad_ids, bank

    def _pick_random_lineup(
        self, squad_df: pd.DataFrame
    ) -> tuple[tuple[str, ...], str, tuple[str, ...], str, str]:
        by_pos: dict[str, list[dict[str, Any]]] = {p: [] for p in rules.POSITION_ORDER}
        for row in squad_df.to_dict("records"):
            by_pos[row["position"]].append(row)

        # Within each position, keep playable players ahead of blank players, shuffling within each group.
        for pos in rules.POSITION_ORDER:
            play_grp = [r for r in by_pos[pos] if bool(r["playable"])]
            blank_grp = [r for r in by_pos[pos] if not bool(r["playable"])]
            self.rng.shuffle(play_grp)
            self.rng.shuffle(blank_grp)
            by_pos[pos] = play_grp + blank_grp

        start_gk = by_pos["GK"][0]
        bench_gk = by_pos["GK"][1]

        # Choose uniformly among valid formations that minimize blank starters.
        best_blanks = 99
        valid_options: list[tuple[int, int, int]] = []
        for n_def, n_mid, n_fwd in rules.VALID_OUTFIELD_FORMATIONS:
            sel = by_pos["DEF"][:n_def] + by_pos["MID"][:n_mid] + by_pos["FWD"][:n_fwd]
            n_blanks = sum(0 if bool(r["playable"]) else 1 for r in sel)
            if n_blanks < best_blanks:
                best_blanks = n_blanks
                valid_options = [(n_def, n_mid, n_fwd)]
            elif n_blanks == best_blanks:
                valid_options.append((n_def, n_mid, n_fwd))

        n_def, n_mid, n_fwd = valid_options[int(self.rng.integers(0, len(valid_options)))]
        xi_rows = (
            [start_gk]
            + by_pos["DEF"][:n_def]
            + by_pos["MID"][:n_mid]
            + by_pos["FWD"][:n_fwd]
        )
        bench_out_rows = (
            by_pos["DEF"][n_def:]
            + by_pos["MID"][n_mid:]
            + by_pos["FWD"][n_fwd:]
        )
        self.rng.shuffle(bench_out_rows)

        # Pick random captain and vice-captain from playable XI players (fallback to full XI if needed).
        xi_ids = [str(r["player_key"]) for r in xi_rows]
        playable_xi_ids = [str(r["player_key"]) for r in xi_rows if bool(r["playable"])]
        cap_pool = playable_xi_ids if len(playable_xi_ids) >= 2 else xi_ids
        cap_pair = self.rng.choice(cap_pool, size=2, replace=False)

        return (
            tuple(xi_ids),
            str(bench_gk["player_key"]),
            tuple(str(r["player_key"]) for r in bench_out_rows),
            str(cap_pair[0]),
            str(cap_pair[1]),
        )

    def decide_gw1(
        self,
        gw: int,
        decision_df: pd.DataFrame,
    ) -> tuple[GameweekDecision, SquadState]:
        assert_no_actual_columns(decision_df, expected_gw=gw)
        squad_ids, bank = self._sample_random_squad(decision_df)
        squad_df = decision_df[decision_df["player_key"].isin(squad_ids)].copy()
        xi_ids, bench_gk, bench_out, cap, vc = self._pick_random_lineup(squad_df)

        val_map = dict(zip(decision_df["player_key"], decision_df["value"].astype(int)))
        purchase_prices = {p: val_map[p] for p in squad_ids}
        meta = _update_last_known_meta({}, decision_df, squad_ids)

        decision = GameweekDecision(
            gameweek=gw,
            transfers_out=(),
            transfers_in=(),
            squad_ids=squad_ids,
            xi_ids=xi_ids,
            bench_gk_id=bench_gk,
            bench_outfield_ids=bench_out,
            captain_id=cap,
            vice_captain_id=vc,
            hit_points=0,
            free_transfers_before=0,
            free_transfers_after=rules.GW2_INITIAL_FREE_TRANSFERS,
            bank_tenths_after=bank,
            expected_xi_points=0.0,
        )
        state = SquadState(
            squad_ids=squad_ids,
            purchase_prices=purchase_prices,
            bank_tenths=bank,
            free_transfers=rules.GW2_INITIAL_FREE_TRANSFERS,
            last_known_meta=meta,
        )
        return decision, state

    def decide_next_gw(
        self,
        gw: int,
        state: SquadState,
        decision_df: pd.DataFrame,
    ) -> tuple[GameweekDecision, SquadState]:
        assert_no_actual_columns(decision_df, expected_gw=gw)
        squad_df = decision_df[decision_df["player_key"].isin(state.squad_ids)].copy()
        xi_ids, bench_gk, bench_out, cap, vc = self._pick_random_lineup(squad_df)
        ft_after = rules.next_free_transfers(state.free_transfers, 0)
        new_meta = _update_last_known_meta(state.last_known_meta, decision_df, state.squad_ids)

        decision = GameweekDecision(
            gameweek=gw,
            transfers_out=(),
            transfers_in=(),
            squad_ids=state.squad_ids,
            xi_ids=xi_ids,
            bench_gk_id=bench_gk,
            bench_outfield_ids=bench_out,
            captain_id=cap,
            vice_captain_id=vc,
            hit_points=0,
            free_transfers_before=state.free_transfers,
            free_transfers_after=ft_after,
            bank_tenths_after=state.bank_tenths,
            expected_xi_points=0.0,
        )
        next_state = SquadState(
            squad_ids=state.squad_ids,
            purchase_prices=dict(state.purchase_prices),
            bank_tenths=state.bank_tenths,
            free_transfers=ft_after,
            last_known_meta=new_meta,
        )
        return decision, next_state


# ---------------------------------------------------------------------------
# Simulation Engine
# ---------------------------------------------------------------------------


def run_season_simulation(
    dataset: SeasonDataset,
    agent: BaseAgent,
    strict_club_validation: bool = True,
) -> SimulationResult:
    """Run a strict pre-deadline decision -> post-GW reveal loop across all GWs."""
    records: list[GameweekRecord] = []
    decisions: list[GameweekDecision] = []
    state: SquadState | None = None

    for idx, gw in enumerate(dataset.gameweeks):
        # Step 1: Build leakage-free pre-deadline view for GW t.
        decision_df = dataset.build_decision_df(
            gw=gw,
            score_source=agent.score_source,
            owned_ids=state.squad_ids if state is not None else (),
            last_known_meta=state.last_known_meta if state is not None else None,
        )

        # Step 2: Lock decision BEFORE any actual points or minutes for GW t are read.
        if idx == 0:
            decision, state = agent.decide_gw1(gw, decision_df)
        else:
            assert state is not None
            decision, state = agent.decide_next_gw(gw, state, decision_df)

        # Step 3: Validate squad and lineup strictly at GW t deadline.
        pos_map = dict(zip(decision_df["player_key"], decision_df["position"]))
        team_map = dict(zip(decision_df["player_key"], decision_df["team"]))
        val_map = dict(zip(decision_df["player_key"], decision_df["value"].astype(int)))

        check_clubs = strict_club_validation and not (
            agent.allow_midseason_club_exception and idx > 0
        )
        rules.validate_squad(
            squad_ids=decision.squad_ids,
            positions_by_id=pos_map,
            teams_by_id=team_map,
            bank_tenths=decision.bank_tenths_after,
            purchase_prices_tenths=state.purchase_prices if idx == 0 else None,
            check_club_limit=check_clubs,
            max_initial_budget_tenths=rules.INITIAL_BUDGET_TENTHS if idx == 0 else None,
        )
        rules.validate_lineup(
            squad_ids=decision.squad_ids,
            xi_ids=decision.xi_ids,
            bench_gk_id=decision.bench_gk_id,
            bench_outfield_ids=decision.bench_outfield_ids,
            captain_id=decision.captain_id,
            vice_captain_id=decision.vice_captain_id,
            positions_by_id=pos_map,
        )

        # Step 4: REVEAL actual points & minutes for GW t and score with autosubs + captaincy.
        actual_points, actual_minutes = dataset.get_reveal_maps(gw)
        score_res = rules.score_gameweek(
            xi_ids=decision.xi_ids,
            bench_gk_id=decision.bench_gk_id,
            bench_outfield_ids=decision.bench_outfield_ids,
            captain_id=decision.captain_id,
            vice_captain_id=decision.vice_captain_id,
            positions_by_id=pos_map,
            actual_minutes=actual_minutes,
            actual_points=actual_points,
            hit_points=decision.hit_points,
        )

        # Compute squad value (selling value + bank, and market value + bank)
        sell_val = sum(
            rules.selling_price_tenths(state.purchase_prices[p], val_map[p])
            for p in decision.squad_ids
        ) + state.bank_tenths
        mkt_val = sum(val_map[p] for p in decision.squad_ids) + state.bank_tenths

        decisions.append(decision)
        records.append(
            GameweekRecord(
                gameweek=gw,
                n_transfers=len(decision.transfers_in),
                transfers_out=decision.transfers_out,
                transfers_in=decision.transfers_in,
                hit_points=decision.hit_points,
                free_transfers_before=decision.free_transfers_before,
                free_transfers_after=decision.free_transfers_after,
                captain_id=decision.captain_id,
                effective_captain=score_res.effective_captain,
                vice_captain_used=score_res.vice_captain_used,
                captain_raw_points=score_res.captain_raw_points,
                captain_doubled_points=2.0 * score_res.captain_raw_points,
                xi_base_points=score_res.xi_base_points,
                gross_points=score_res.gross_points,
                net_points=score_res.net_points,
                expected_xi_points=decision.expected_xi_points,
                subs_in=score_res.subs_in,
                subs_out=score_res.subs_out,
                bank_tenths=state.bank_tenths,
                squad_selling_value_tenths=sell_val,
                squad_market_value_tenths=mkt_val,
                forced_club_compliance=decision.forced_club_compliance,
            )
        )

    assert state is not None
    return SimulationResult(
        agent_name=agent.name,
        gw_records=tuple(records),
        decisions=tuple(decisions),
        final_state=state,
    )


def paired_bootstrap_gw_diff(
    model_pts: Sequence[float],
    baseline_pts: Sequence[float],
    n_bootstrap: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Paired bootstrap over gameweeks for ModelAgent - Last5Agent (same style as evaluate.py)."""
    a = np.asarray(model_pts, dtype=float)
    b = np.asarray(baseline_pts, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Paired series must be non-empty and have equal length")

    diffs = a - b
    n_gws = len(diffs)
    mean_diff = float(diffs.mean())
    total_diff = float(diffs.sum())

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n_gws, size=n_gws)
        boot_means[i] = diffs[idx].mean()

    ci_lo, ci_hi = [float(x) for x in np.percentile(boot_means, [2.5, 97.5])]
    return {
        "n_gws": int(n_gws),
        "mean_diff_per_gw": mean_diff,
        "ci_95_low_per_gw": ci_lo,
        "ci_95_high_per_gw": ci_hi,
        "total_diff": total_diff,
        "ci_95_low_total": ci_lo * n_gws,
        "ci_95_high_total": ci_hi * n_gws,
        "model_wins_gws": int(np.sum(diffs > 0)),
        "last5_wins_gws": int(np.sum(diffs < 0)),
        "ties_gws": int(np.sum(diffs == 0)),
        "n_bootstrap": int(n_bootstrap),
    }


def _plot_cumulative_points(
    results: Mapping[str, SimulationResult],
    random_cum_matrix: np.ndarray,
    gameweeks: Sequence[int],
    output_png: Path,
) -> None:
    """Save a clean cumulative points line chart PNG across all agents."""
    gws = np.asarray(gameweeks, dtype=int)
    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=150)

    style_map = {
        "ModelAgent": {"color": "#1f77b4", "linewidth": 2.4, "linestyle": "-"},
        "Last5Agent": {"color": "#ff7f0e", "linewidth": 2.2, "linestyle": "--"},
        "NoTransfersAgent": {"color": "#2ca02c", "linewidth": 1.9, "linestyle": "-."},
        "OracleAgent": {"color": "#9467bd", "linewidth": 1.8, "linestyle": ":"},
    }

    # RandomValidAgent mean + 5th-95th percentile band
    rand_mean = random_cum_matrix.mean(axis=0)
    rand_p5 = np.percentile(random_cum_matrix, 5, axis=0)
    rand_p95 = np.percentile(random_cum_matrix, 95, axis=0)
    ax.fill_between(gws, rand_p5, rand_p95, color="#7f7f7f", alpha=0.18, label="RandomValidAgent (5th–95th pct)")
    ax.plot(gws, rand_mean, color="#555555", linewidth=1.6, linestyle="-", label=f"RandomValidAgent mean ({rand_mean[-1]:.0f})")

    for name in ("ModelAgent", "Last5Agent", "NoTransfersAgent", "OracleAgent"):
        if name not in results:
            continue
        df = results[name].to_dataframe()
        cum = df["cum_net_points"].to_numpy(dtype=float)
        st = style_map[name]
        ax.plot(gws, cum, label=f"{name} ({cum[-1]:.0f})", **st)

    ax.set_title(f"FPL {TARGET_SEASON} Full-Season Backtest — Cumulative Net Points", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gameweek", fontsize=11)
    ax.set_ylabel("Cumulative Net Points (after hits)", fontsize=11)
    ax.set_xlim(int(gws[0]), int(gws[-1]))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def _format_summary_table(
    summaries: list[dict[str, Any]],
    random_summaries: list[dict[str, Any]],
) -> str:
    """Format the main results Markdown table."""
    header = (
        "| agent | total points (after hits) | hits taken (count / pts) "
        "| avg points per GW | best / worst GW | captain points total (2x) | final squad value |"
    )
    sep = "| --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, sep]

    for s in summaries:
        lines.append(
            f"| {s['agent']} "
            f"| {s['total_points']:.1f} "
            f"| {s['hits_count']} (-{s['hits_points']} pts) "
            f"| {s['avg_points_per_gw']:.2f} "
            f"| {s['best_gw_points']:.0f} (GW{s['best_gw']}) / {s['worst_gw_points']:.0f} (GW{s['worst_gw']}) "
            f"| {s['captain_points_total']:.0f} "
            f"| £{s['final_squad_selling_value']:.1f}m (mkt £{s['final_squad_market_value']:.1f}m) |"
        )

    # Aggregate RandomValidAgent across seeds
    r_tot = np.array([s["total_points"] for s in random_summaries], dtype=float)
    r_avg = np.array([s["avg_points_per_gw"] for s in random_summaries], dtype=float)
    r_best = np.array([s["best_gw_points"] for s in random_summaries], dtype=float)
    r_worst = np.array([s["worst_gw_points"] for s in random_summaries], dtype=float)
    r_cap = np.array([s["captain_points_total"] for s in random_summaries], dtype=float)
    r_val = np.array([s["final_squad_selling_value"] for s in random_summaries], dtype=float)
    r_mkt = np.array([s["final_squad_market_value"] for s in random_summaries], dtype=float)

    p5_tot, p95_tot = np.percentile(r_tot, [5, 95])
    p5_avg, p95_avg = np.percentile(r_avg, [5, 95])
    lines.append(
        f"| RandomValidAgent ({len(random_summaries)} seeds) "
        f"| {r_tot.mean():.1f} [5th: {p5_tot:.1f}, 95th: {p95_tot:.1f}] "
        f"| 0 (0 pts) "
        f"| {r_avg.mean():.2f} [{p5_avg:.2f}, {p95_avg:.2f}] "
        f"| {r_best.mean():.1f} / {r_worst.mean():.1f} (mean) "
        f"| {r_cap.mean():.1f} "
        f"| £{r_val.mean():.1f}m (mkt £{r_mkt.mean():.1f}m) |"
    )
    return "\n".join(lines)


def write_simulation_outputs(
    repo_root: Path,
    dataset: SeasonDataset,
    meta: Mapping[str, Any],
    results: Mapping[str, SimulationResult],
    random_results: Sequence[SimulationResult],
) -> dict[str, Any]:
    """Write results/simulation_by_gw.csv, results/simulation_cumulative.png, and results/simulation.md."""
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_df = results["ModelAgent"].to_dataframe()
    last5_df = results["Last5Agent"].to_dataframe()

    # 1. Per-GW comparison CSV (ModelAgent vs Last5Agent)
    by_gw_df = pd.DataFrame(
        {
            "gameweek": model_df["gameweek"],
            "model_points_gross": model_df["gross_points"],
            "model_hits": model_df["hit_points"],
            "model_points_net": model_df["net_points"],
            "model_cum_points": model_df["cum_net_points"],
            "model_transfers": model_df["n_transfers"],
            "model_captain": model_df["captain_id"],
            "model_captain_raw_pts": model_df["captain_raw_points"],
            "last5_points_gross": last5_df["gross_points"],
            "last5_hits": last5_df["hit_points"],
            "last5_points_net": last5_df["net_points"],
            "last5_cum_points": last5_df["cum_net_points"],
            "last5_transfers": last5_df["n_transfers"],
            "last5_captain": last5_df["captain_id"],
            "last5_captain_raw_pts": last5_df["captain_raw_points"],
            "diff_model_minus_last5": model_df["net_points"] - last5_df["net_points"],
        }
    )
    csv_path = results_dir / "simulation_by_gw.csv"
    by_gw_df.to_csv(csv_path, index=False)

    # 2. Cumulative points PNG chart
    rand_cum_matrix = np.vstack(
        [r.to_dataframe()["cum_net_points"].to_numpy(dtype=float) for r in random_results]
    )
    png_path = results_dir / "simulation_cumulative.png"
    _plot_cumulative_points(results, rand_cum_matrix, dataset.gameweeks, png_path)

    # 3. Summaries & paired bootstrap comparison
    season_label = str(meta.get("season", TARGET_SEASON))
    agent_order = [
        name for name in ("ModelAgent", "Last5Agent", "NoTransfersAgent", "OracleAgent")
        if name in results
    ]
    summaries = [results[name].summary_dict() for name in agent_order]
    random_summaries = [r.summary_dict() for r in random_results]
    paired = paired_bootstrap_gw_diff(
        model_df["net_points"].to_numpy(dtype=float),
        last5_df["net_points"].to_numpy(dtype=float),
        n_bootstrap=BOOTSTRAP_ITERATIONS,
        seed=BOOTSTRAP_SEED,
    )

    # Transfer activity & captaincy table
    act_lines = [
        "| agent | total transfers (GW2–38) | avg transfers / GW | hits count | hit points | captain success rate (raw >= 6 pts) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        act_lines.append(
            f"| {s['agent']} | {s['total_transfers']} | {s['transfers_per_gw']:.2f} "
            f"| {s['hits_count']} | -{s['hits_points']} "
            f"| {s['captain_success_rate']:.1%} ({s['captain_successes']}/{s['n_gws']}) |"
        )
    r_cap_rate = np.mean([s["captain_success_rate"] for s in random_summaries])
    act_lines.append(
        f"| RandomValidAgent ({len(random_summaries)} seeds mean) | 0 | 0.00 | 0 | 0 | {r_cap_rate:.1%} |"
    )

    # Per-GW transfers breakdown for ModelAgent vs Last5Agent
    m_tr_counts = Counter(int(r.n_transfers) for r in results["ModelAgent"].gw_records[1:])
    l_tr_counts = Counter(int(r.n_transfers) for r in results["Last5Agent"].gw_records[1:])

    model_tot = results["ModelAgent"].summary_dict()["total_points"]
    last5_tot = results["Last5Agent"].summary_dict()["total_points"]
    if model_tot > last5_tot:
        verdict = (
            f"`ModelAgent` finished ahead of `Last5Agent` by **{paired['total_diff']:+.1f} points** "
            f"({model_tot:.1f} vs {last5_tot:.1f}; mean {paired['mean_diff_per_gw']:+.2f} pts/GW, "
            f"bootstrap 95% CI `[{paired['ci_95_low_per_gw']:+.2f}, {paired['ci_95_high_per_gw']:+.2f}]` pts/GW)."
        )
    elif model_tot < last5_tot:
        verdict = (
            f"`ModelAgent` did **NOT** beat `Last5Agent`, finishing behind by **{paired['total_diff']:+.1f} points** "
            f"({model_tot:.1f} vs {last5_tot:.1f}; mean {paired['mean_diff_per_gw']:+.2f} pts/GW, "
            f"bootstrap 95% CI `[{paired['ci_95_low_per_gw']:+.2f}, {paired['ci_95_high_per_gw']:+.2f}]` pts/GW)."
        )
    else:
        verdict = (
            f"`ModelAgent` tied `Last5Agent` at **{model_tot:.1f} points** "
            f"(mean {paired['mean_diff_per_gw']:+.2f} pts/GW, "
            f"bootstrap 95% CI `[{paired['ci_95_low_per_gw']:+.2f}, {paired['ci_95_high_per_gw']:+.2f}]` pts/GW)."
        )

    ci_crosses_zero = paired["ci_95_low_per_gw"] <= 0.0 <= paired["ci_95_high_per_gw"]
    sig_note = (
        "The 95% bootstrap confidence interval **includes 0**, so this single-season difference is not statistically distinguishable from noise."
        if ci_crosses_zero
        else "The 95% bootstrap confidence interval excludes 0 on this single season, though single-season FPL variance remains high."
    )

    md_lines = [
        f"# Stage 7a: {season_label} Full-Season FPL Simulation",
        "",
        f"Walk-forward backtest over `{season_label}` ({meta['n_rows']:,} player-GW rows, {meta['n_players']} players, {meta['n_gameweeks']} GWs) using `scipy.optimize.milp` under standard FPL squad, formation, autosub, selling-price, and transfer/hit rules (no chips).",
        "",
        "## Headline Summary",
        "",
        verdict,
        "",
        sig_note,
        "",
        "## Season Results Table",
        "",
        "Notes:",
        "- `captain points total (2x)` = sum of doubled points contributed by the effective captain (or vice-captain when captain played 0 minutes).",
        "- `final squad value` reports selling value + bank (`mkt` = market value + bank) at GW38.",
        "",
        _format_summary_table(summaries, random_summaries),
        "",
        "## Cumulative Net Points Chart",
        "",
        "![Cumulative Net Points](simulation_cumulative.png)",
        "",
        "Per-GW breakdown saved to [`results/simulation_by_gw.csv`](simulation_by_gw.csv).",
        "",
        "## Transfers & Captaincy Activity",
        "",
        *act_lines,
        "",
        f"- **ModelAgent transfers distribution (GW2–38):** 0 transfers in {m_tr_counts.get(0, 0)} GWs, 1 in {m_tr_counts.get(1, 0)}, 2 in {m_tr_counts.get(2, 0)}, 3 in {m_tr_counts.get(3, 0)}.",
        f"- **Last5Agent transfers distribution (GW2–38):** 0 transfers in {l_tr_counts.get(0, 0)} GWs, 1 in {l_tr_counts.get(1, 0)}, 2 in {l_tr_counts.get(2, 0)}, 3 in {l_tr_counts.get(3, 0)}.",
        "",
        "## Paired Comparison: ModelAgent vs Last5Agent (Per GW)",
        "",
        f"Bootstrap over {paired['n_gws']} paired gameweeks (`n_bootstrap={paired['n_bootstrap']}`, `seed={BOOTSTRAP_SEED}`, matching `src/evaluate.py`).",
        "",
        "| metric | point estimate | 95% CI low | 95% CI high |",
        "| --- | --- | --- | --- |",
        f"| Mean net points diff / GW (Model - Last5) | {paired['mean_diff_per_gw']:+.3f} | {paired['ci_95_low_per_gw']:+.3f} | {paired['ci_95_high_per_gw']:+.3f} |",
        f"| Total season points diff (Model - Last5) | {paired['total_diff']:+.1f} | {paired['ci_95_low_total']:+.1f} | {paired['ci_95_high_total']:+.1f} |",
        "",
        f"GW head-to-head record: ModelAgent won **{paired['model_wins_gws']}**, Last5Agent won **{paired['last5_wins_gws']}**, tied **{paired['ties_gws']}**.",
        "",
        "## Optimizer Thresholds & Rules Used",
        "",
        f"- Initial budget: £{rules.INITIAL_BUDGET_MILLIONS:.1f}m | Squad: 15 (2 GK, 5 DEF, 5 MID, 3 FWD, max {rules.MAX_PER_CLUB} per club).",
        f"- GW1 objective: `sum(XI expected points) + {rules.BENCH_OBJECTIVE_WEIGHT} * sum(bench expected points)`.",
        f"- GW2–38 transfer candidates: 0, 1, 2, or 3 transfers (1-GW horizon, captain counted twice). Free transfers roll over up to {rules.MAX_FREE_TRANSFERS}; each extra transfer costs -{rules.HIT_COST} points.",
        f"- Gain thresholds over 0-transfer plan: `FREE_TRANSFER_MIN_GAIN = {rules.FREE_TRANSFER_MIN_GAIN}` per free transfer used and `PAID_TRANSFER_MIN_GAIN = {rules.PAID_TRANSFER_MIN_GAIN}` per paid transfer (`n_free_used * 1.0 + n_paid * 4.5` raw expected-points gain required).",
        "",
        "## Caveats & Assumptions",
        "",
        "- **ASSUMPTION A1 (Deadline Prices):** The `value` column in `data/raw/2025-26/merged_gw.csv` (tenths of £m) is treated as each player's buying/selling reference price at that GW's deadline, because `data/expected_points.parquet` does not store `value`, `team`, or actual `minutes` (joined 1-to-1 via `(gameweek, player_key)` using the exact same collision disambiguation as `src/load_history.py`).",
        "- **ASSUMPTION A2 (Blank-GW Carry-Forward & Unavoidable Blanks):** In Blank Gameweeks (`GW31`: 4 blank teams, `GW34`: 6 blank teams), owned players with no row receive `expected=0`, `actual=0`, `minutes=0`, are excluded from the XI whenever a valid 11-player playable formation exists, and carry forward their last known prior-GW `value` and `team` (strictly no future lookahead). If a no-transfer squad cannot form a valid 11-man playable XI (e.g. both GKs blank), the minimum necessary blank player(s) occupy the forced slot(s) with 0 points/minutes.",
        "- **ASSUMPTION A3 (Mid-Season Club Transfers):** 27 players changed clubs mid-season in 2025-26. For transferring agents, if an owned player transfers into a club where the manager already holds 3 players, a mandatory transfer (`k >= 1`) restores `club <= 3`. For no-transfer baselines (`NoTransfersAgent`, `RandomValidAgent`), keeping the existing GW1 squad is allowed as in real FPL.",
        "- **ASSUMPTION A4 (Last5Agent Missing History):** Players with no prior 5-match history (NaN `points_roll_5` in `features.parquet`, 271 rows in 2025-26) receive `0.0` under `Last5Agent` (matching `sum` aggregation in `src/evaluate.py`).",
        "- **ASSUMPTION A5 (Upstream Raw Data Artifact):** `data/raw/2025-26/merged_gw.csv` contains duplicate upstream rows for Junior Kroupi (GW1–9) and Ben Gannon-Doak (GW1), which were already summed into `data/expected_points.parquet`. No existing model/data files were modified.",
        "- **Single Season = Very Noisy:** 38 gameweeks is a tiny sample in high-variance football; wide bootstrap CIs reflect real uncertainty.",
        "- **No Chips:** Wildcard, Free Hit, Bench Boost, and Triple Captain are omitted.",
        "- **1-GW Myopic Horizon:** Transfers only optimize the immediately upcoming GW and do not plan ahead for fixture swings, DGWs, or BGWs.",
        "- **Dataset Prices vs Live FPL:** 2025-26 prices come from the historical dataset rather than live deadline snapshots.",
        "- **Not Proof Against Real Managers:** These backtest results compare internal predictors under simplified rules and do **NOT** prove the agent beats real human FPL managers.",
        "",
    ]

    md_path = results_dir / "simulation.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {
        "summaries": summaries,
        "random_summaries": random_summaries,
        "paired": paired,
        "csv_path": csv_path,
        "png_path": png_path,
        "md_path": md_path,
    }


def run_season_agents(
    dataset: SeasonDataset,
    skip_oracle: bool = False,
    random_seeds: int = RANDOM_AGENT_SEEDS,
    captain_rule: str = "R0",
) -> tuple[dict[str, SimulationResult], list[SimulationResult]]:
    """Run all configured agents and RandomValidAgent seeds on a single SeasonDataset."""
    agents: list[BaseAgent] = [
        OptimizingAgent(
            "ModelAgent",
            score_source="expected_points_total",
            allow_transfers=True,
            captain_rule=captain_rule,
        ),
        OptimizingAgent("Last5Agent", score_source="last5_pred", allow_transfers=True),
        OptimizingAgent(
            "NoTransfersAgent",
            score_source="expected_points_total",
            allow_transfers=False,
            captain_rule=captain_rule,
        ),
    ]
    if not skip_oracle:
        agents.append(OptimizingAgent("OracleAgent", score_source="__oracle__", allow_transfers=True))

    results: dict[str, SimulationResult] = {}
    for agent in agents:
        print(f"Running {agent.name}...", flush=True)
        res = run_season_simulation(dataset, agent)
        results[agent.name] = res
        s = res.summary_dict()
        print(
            f"  -> Total: {s['total_points']:.1f} pts | Transfers: {s['total_transfers']} | "
            f"Hits: {s['hits_count']} (-{s['hits_points']} pts) | "
            f"Cap pts(2x): {s['captain_points_total']:.0f} | "
            f"Cap success: {s['captain_success_rate']:.1%} | "
            f"Final value: £{s['final_squad_selling_value']:.1f}m",
            flush=True,
        )

    print(f"Running RandomValidAgent across {random_seeds} seeds...", flush=True)
    random_results = [
        run_season_simulation(dataset, RandomValidAgent(seed=seed))
        for seed in range(random_seeds)
    ]
    rand_totals = np.array([r.summary_dict()["total_points"] for r in random_results], dtype=float)
    p5, p95 = np.percentile(rand_totals, [5, 95])
    print(f"  -> RandomValidAgent mean: {rand_totals.mean():.1f} pts (5th={p5:.1f}, 95th={p95:.1f})", flush=True)
    return results, random_results


def write_multiseason_report(
    repo_root: Path,
    season_bundles: Sequence[tuple[str, dict[str, Any], dict[str, SimulationResult], list[SimulationResult]]],
    random_seeds: int,
) -> Path:
    """Write results/simulation_multiseason.md across all simulated seasons."""
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Pooled per-GW arrays for ModelAgent vs Last5Agent (net points and captain doubled points)
    pooled_model_net: list[float] = []
    pooled_last5_net: list[float] = []
    pooled_model_cap: list[float] = []
    pooled_last5_cap: list[float] = []

    seasons_model_beat_last5 = 0
    total_gws = 0

    main_rows: list[str] = []
    cap_rows: list[str] = []
    season_diffs_rows: list[str] = []
    data_notes: list[str] = []

    for season, meta, res_map, rand_list in season_bundles:
        m_df = res_map["ModelAgent"].to_dataframe()
        l_df = res_map["Last5Agent"].to_dataframe()
        n_df = res_map["NoTransfersAgent"].to_dataframe()
        total_gws += int(meta["n_gameweeks"])

        pooled_model_net.extend(m_df["net_points"].to_numpy(dtype=float).tolist())
        pooled_last5_net.extend(l_df["net_points"].to_numpy(dtype=float).tolist())
        pooled_model_cap.extend(m_df["captain_doubled_points"].to_numpy(dtype=float).tolist())
        pooled_last5_cap.extend(l_df["captain_doubled_points"].to_numpy(dtype=float).tolist())

        ms = res_map["ModelAgent"].summary_dict()
        ls = res_map["Last5Agent"].summary_dict()
        ns = res_map["NoTransfersAgent"].summary_dict()
        if ms["total_points"] > ls["total_points"]:
            seasons_model_beat_last5 += 1

        # Per-season paired diff
        s_pair = paired_bootstrap_gw_diff(
            m_df["net_points"].to_numpy(dtype=float),
            l_df["net_points"].to_numpy(dtype=float),
            n_bootstrap=BOOTSTRAP_ITERATIONS,
            seed=BOOTSTRAP_SEED,
        )
        season_diffs_rows.append(
            f"| {season} | {meta['n_gameweeks']} | {ms['total_points']:.1f} | {ls['total_points']:.1f} "
            f"| {s_pair['total_diff']:+.1f} | {s_pair['mean_diff_per_gw']:+.2f} "
            f"| [{s_pair['ci_95_low_per_gw']:+.2f}, {s_pair['ci_95_high_per_gw']:+.2f}] |"
        )

        # Main per-season table (total points, hits, captain success rate)
        for s in (ms, ls, ns):
            main_rows.append(
                f"| {season} | {meta['n_gameweeks']} | {s['agent']} | {s['total_points']:.1f} "
                f"| {s['total_transfers']} | {s['hits_count']} (-{s['hits_points']} pts) "
                f"| {s['captain_success_rate']:.1%} ({s['captain_successes']}/{s['n_gws']}) |"
            )

        r_sums = [r.summary_dict() for r in rand_list]
        r_tot = np.array([x["total_points"] for x in r_sums], dtype=float)
        r_p5, r_p95 = np.percentile(r_tot, [5, 95])
        r_cap_rate = float(np.mean([x["captain_success_rate"] for x in r_sums]))
        main_rows.append(
            f"| {season} | {meta['n_gameweeks']} | RandomValidAgent ({random_seeds} seeds) "
            f"| {r_tot.mean():.1f} [{r_p5:.1f}, {r_p95:.1f}] | 0 | 0 (0 pts) | {r_cap_rate:.1%} |"
        )

        # Captain-points-only table
        for s in (ms, ls, ns):
            cap_rows.append(
                f"| {season} | {meta['n_gameweeks']} | {s['agent']} | {s['captain_points_total']:.0f} "
                f"| {s['captain_points_total'] / s['n_gws']:.2f} "
                f"| {s['captain_success_rate']:.1%} ({s['captain_successes']}/{s['n_gws']}) |"
            )
        r_cap_tot = np.array([x["captain_points_total"] for x in r_sums], dtype=float)
        rc_p5, rc_p95 = np.percentile(r_cap_tot, [5, 95])
        cap_rows.append(
            f"| {season} | {meta['n_gameweeks']} | RandomValidAgent ({random_seeds} seeds) "
            f"| {r_cap_tot.mean():.1f} [{rc_p5:.1f}, {rc_p95:.1f}] "
            f"| {r_cap_tot.mean() / meta['n_gameweeks']:.2f} | {r_cap_rate:.1%} |"
        )

        # Season-specific data notes
        notes_parts = [
            f"{meta['n_rows']:,} rows, {meta['n_players']} players, {meta['n_gameweeks']} GWs",
            f"missing GWs: {meta['missing_gws'] or 'none'}",
            f"blank GWs (missing teams): {meta['blank_gws'] or 'none'}",
            f"DGW player-GWs: {meta['dgw_player_gws']}",
            f"AM rows dropped: {meta['am_rows_dropped']}",
            f"duplicate same-fixture rows: {meta['dup_same_fixture_rows']}",
            f"non-BGW gap players: {meta['non_bgw_gap_players']}",
            f"mid-season club changes: {meta['club_changes']}",
            f"Last5 NaN→0 rows: {meta['l5_all_nan_rows']}",
        ]
        data_notes.append(f"- **`{season}`:** " + "; ".join(notes_parts) + ".")

    pooled_net = paired_bootstrap_gw_diff(
        pooled_model_net,
        pooled_last5_net,
        n_bootstrap=BOOTSTRAP_ITERATIONS,
        seed=BOOTSTRAP_SEED,
    )
    pooled_cap = paired_bootstrap_gw_diff(
        pooled_model_cap,
        pooled_last5_cap,
        n_bootstrap=BOOTSTRAP_ITERATIONS,
        seed=BOOTSTRAP_SEED,
    )

    n_seasons = len(season_bundles)
    net_ci_excludes_zero = not (pooled_net["ci_95_low_per_gw"] <= 0.0 <= pooled_net["ci_95_high_per_gw"])
    cap_ci_excludes_zero = not (pooled_cap["ci_95_low_per_gw"] <= 0.0 <= pooled_cap["ci_95_high_per_gw"])

    net_sig_text = (
        f"The 95% bootstrap CI (`[{pooled_net['ci_95_low_per_gw']:+.3f}, {pooled_net['ci_95_high_per_gw']:+.3f}]` pts/GW) excludes 0."
        if net_ci_excludes_zero
        else f"The 95% bootstrap CI (`[{pooled_net['ci_95_low_per_gw']:+.3f}, {pooled_net['ci_95_high_per_gw']:+.3f}]` pts/GW) **includes 0**, so the pooled net-points difference is not statistically distinguishable from zero."
    )
    cap_sig_text = (
        f"The 95% bootstrap CI (`[{pooled_cap['ci_95_low_per_gw']:+.3f}, {pooled_cap['ci_95_high_per_gw']:+.3f}]` captain pts/GW) excludes 0."
        if cap_ci_excludes_zero
        else f"The 95% bootstrap CI (`[{pooled_cap['ci_95_low_per_gw']:+.3f}, {pooled_cap['ci_95_high_per_gw']:+.3f}]` captain pts/GW) **includes 0**, so captaincy performance is not statistically distinguishable from `Last5Agent`."
    )

    md_lines = [
        "# Stage 7a-2: Multi-Season FPL Simulation (2022-23 to 2025-26)",
        "",
        f"Walk-forward backtest across `{n_seasons}` seasons (`{total_gws}` total gameweeks; `OracleAgent` skipped, `RandomValidAgent` run with `{random_seeds}` seeds per season) using the identical `scipy.optimize.milp` engine and FPL rules (no chips).",
        "",
        "## Headline Summary",
        "",
        f"- **Seasons won (`ModelAgent` vs `Last5Agent`):** `ModelAgent` beat `Last5Agent` in **{seasons_model_beat_last5} / {n_seasons}** seasons.",
        f"- **Pooled net points (`ModelAgent - Last5Agent`, {total_gws} GWs):** mean **{pooled_net['mean_diff_per_gw']:+.3f} pts/GW** (total **{pooled_net['total_diff']:+.1f} pts** across {n_seasons} seasons), 95% bootstrap CI `[{pooled_net['ci_95_low_per_gw']:+.3f}, {pooled_net['ci_95_high_per_gw']:+.3f}]` pts/GW (`[{pooled_net['ci_95_low_total']:+.1f}, {pooled_net['ci_95_high_total']:+.1f}]` total). {net_sig_text}",
        f"- **Pooled captain points only (`ModelAgent - Last5Agent`, 2x doubled, {total_gws} GWs):** mean **{pooled_cap['mean_diff_per_gw']:+.3f} pts/GW** (total **{pooled_cap['total_diff']:+.1f} pts**), 95% bootstrap CI `[{pooled_cap['ci_95_low_per_gw']:+.3f}, {pooled_cap['ci_95_high_per_gw']:+.3f}]` pts/GW. {cap_sig_text}",
        "",
        "## Per-Season Results (Total Points, Transfers, Hits, Captain Success)",
        "",
        "| season | GWs | agent | total points (after hits) | transfers | hits (count / pts) | captain success (raw >= 6) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *main_rows,
        "",
        "## ModelAgent vs Last5Agent by Season",
        "",
        "| season | GWs | ModelAgent | Last5Agent | season diff | mean diff / GW | 95% CI / GW |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *season_diffs_rows,
        "",
        f"## Pooled Paired Comparison: ModelAgent vs Last5Agent ({total_gws} Gameweeks)",
        "",
        f"Bootstrap resampling gameweeks with replacement (`n_bootstrap={BOOTSTRAP_ITERATIONS}`, `seed={BOOTSTRAP_SEED}`, same style as `src/evaluate.py`).",
        "",
        "| metric | point estimate | 95% CI low | 95% CI high |",
        "| --- | --- | --- | --- |",
        f"| Mean net points diff / GW (Model - Last5) | {pooled_net['mean_diff_per_gw']:+.3f} | {pooled_net['ci_95_low_per_gw']:+.3f} | {pooled_net['ci_95_high_per_gw']:+.3f} |",
        f"| Total net points diff ({total_gws} GWs) | {pooled_net['total_diff']:+.1f} | {pooled_net['ci_95_low_total']:+.1f} | {pooled_net['ci_95_high_total']:+.1f} |",
        "",
        f"Pooled GW head-to-head: ModelAgent won **{pooled_net['model_wins_gws']}**, Last5Agent won **{pooled_net['last5_wins_gws']}**, tied **{pooled_net['ties_gws']}**.",
        "",
        "## Captain Points Only (Per Season & Pooled)",
        "",
        "Captain points are reported doubled (`2x` effective captain raw points, using vice-captain when captain played 0 minutes).",
        "",
        "| season | GWs | agent | captain points total (2x) | avg captain pts / GW | captain success (raw >= 6) |",
        "| --- | --- | --- | --- | --- | --- |",
        *cap_rows,
        "",
        "| captain metric (Model - Last5) | point estimate | 95% CI low | 95% CI high |",
        "| --- | --- | --- | --- |",
        f"| Mean captain points diff / GW (2x) | {pooled_cap['mean_diff_per_gw']:+.3f} | {pooled_cap['ci_95_low_per_gw']:+.3f} | {pooled_cap['ci_95_high_per_gw']:+.3f} |",
        f"| Total captain points diff ({total_gws} GWs, 2x) | {pooled_cap['total_diff']:+.1f} | {pooled_cap['ci_95_low_total']:+.1f} | {pooled_cap['ci_95_high_total']:+.1f} |",
        "",
        f"Pooled captain GW head-to-head: ModelAgent won **{pooled_cap['model_wins_gws']}**, Last5Agent won **{pooled_cap['last5_wins_gws']}**, tied **{pooled_cap['ties_gws']}**.",
        "",
        "## Season-Specific Data Issues & Differences",
        "",
        "All four seasons achieved 100% 1-to-1 row alignment between `data/expected_points.parquet` and `data/raw/<season>/merged_gw.csv` (exact `total_points` match = 1.0000). Differences handled identically by the simulation loader:",
        "",
        *data_notes,
        "",
        "Key cross-season differences:",
        "- **`2022-23` missing GW7:** All GW7 fixtures were postponed (Queen Elizabeth II mourning), leaving 37 playable gameweeks (151 total across 4 seasons, matching `src/evaluate.py`). The simulator iterates existing gameweeks, granting 1 FT rollover per played GW (no phantom GW7 FT).",
        "- **`2023-24` heavy BGW29 & 4 non-BGW gap players:** 12 teams blanked in GW29 (only 8 teams played), and 4 players had isolated missing non-BGW rows; both are handled cleanly by the blank-GW carry-forward rule (A2).",
        "- **`2024-25` AM rows:** 322 Assistant Manager non-player rows were dropped from raw `merged_gw.csv` (matching `src/load_history.py`); other seasons had 0 AM rows.",
        "- **`2025-26` upstream duplicate rows:** 10 duplicate same-fixture rows (Junior Kroupi GW1–9, Ben Gannon-Doak GW1) existed in raw `merged_gw.csv` and were already summed in `expected_points.parquet`; earlier seasons had 0 duplicate same-fixture rows.",
        "",
        "## Caveats",
        "",
        "- **No Chips:** Wildcard, Free Hit, Bench Boost, and Triple Captain are excluded.",
        "- **1-GW Myopic Horizon:** Transfers optimize only the immediately upcoming gameweek and do not plan ahead for fixture swings, DGWs, or BGWs.",
        "- **ASSUMPTION A1 (Prices):** The dataset's `value` column per GW is treated as the deadline price, with selling price = `purchase + floor((current - purchase)/2)` on rises and `current` on falls; prices are taken from historical CSVs, not live FPL snapshots.",
        "- **Backtest Only:** These results compare internal predictors under simplified rules and do **NOT** prove the agent beats real human FPL managers.",
        "- **Limited Sample:** Even pooled across 4 seasons (`151` GWs), football scoring variance is large; only claims supported by the bootstrap CIs above should be made.",
        "",
    ]

    md_path = results_dir / "simulation_multiseason.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return md_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FPL walk-forward season simulation backtest")
    parser.add_argument(
        "--season",
        type=str,
        default=TARGET_SEASON,
        help=f"Season to simulate (default: {TARGET_SEASON}), or 'all' for 2022-23..2025-26",
    )
    parser.add_argument(
        "--random-seeds",
        type=int,
        default=None,
        help="Number of seeds for RandomValidAgent (default: 200 single-season, 50 for --season all)",
    )
    parser.add_argument(
        "--skip-oracle",
        action="store_true",
        help="Skip OracleAgent (always skipped when --season all)",
    )
    parser.add_argument(
        "--captain-rule",
        type=str,
        default="R0",
        choices=list(CAPTAIN_RULES),
        help="Captain selection rule for ModelAgent/NoTransfersAgent (default: R0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]

    if args.season.lower() == "all":
        n_seeds = args.random_seeds if args.random_seeds is not None else MULTISEASON_RANDOM_SEEDS
        bundles: list[tuple[str, dict[str, Any], dict[str, SimulationResult], list[SimulationResult]]] = []
        for season in ALL_TEST_SEASONS:
            print(f"\n==================== SEASON {season} ====================", flush=True)
            dataset, meta = inspect_and_load_season(repo_root, season=season, verbose=True)
            res_map, rand_list = run_season_agents(
                dataset, skip_oracle=True, random_seeds=n_seeds, captain_rule=args.captain_rule
            )
            bundles.append((season, meta, res_map, rand_list))
        md_path = write_multiseason_report(repo_root, bundles, random_seeds=n_seeds)
        print(f"\nWrote multi-season report to {md_path}", flush=True)
        return 0

    n_seeds = args.random_seeds if args.random_seeds is not None else RANDOM_AGENT_SEEDS
    dataset, meta = inspect_and_load_season(repo_root, season=args.season, verbose=True)
    results, random_results = run_season_agents(
        dataset, skip_oracle=args.skip_oracle, random_seeds=n_seeds, captain_rule=args.captain_rule
    )
    out = write_simulation_outputs(repo_root, dataset, meta, results, random_results)
    print(f"\nWrote:\n  - {out['md_path']}\n  - {out['csv_path']}\n  - {out['png_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
