"""Stage 7a-3: Captaincy diagnosis (Part 1) and out-of-sample rule selection (Parts 2 & 3)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

# Allow running directly as `python src/captain_analysis.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import fpl_rules as rules
from src.simulate import (
    ALL_TEST_SEASONS,
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    CAPTAIN_RULES,
    OptimizingAgent,
    SeasonDataset,
    SimulationResult,
    choose_captain_and_vice,
    inspect_and_load_season,
    paired_bootstrap_gw_diff,
    run_season_simulation,
)

SELECTION_SEASONS: tuple[str, ...] = ("2022-23", "2023-24")
HOLDOUT_SEASONS: tuple[str, ...] = ("2024-25", "2025-26")

RULE_DESCRIPTIONS: dict[str, str] = {
    "R0": "Current rule: highest `expected_points_total` within XI",
    "R1": "Highest `points_roll_5` (last-5 average) within XI",
    "R2": "Highest average of `expected_points_total` rank and `points_roll_5` rank within XI (ties by `expected_points_total`)",
    "R3": "Highest `expected_points_total` among XI players in top 20% price of their position that GW (fallback to R0)",
}


def extract_captain_diagnostics(
    season: str,
    dataset: SeasonDataset,
    sim_result: SimulationResult,
) -> pd.DataFrame:
    """Extract per-GW chosen-captain diagnostics for one agent and season."""
    rows: list[dict[str, Any]] = []
    # Track last_known_meta strictly in chronological order for blank-GW lookup if any
    last_meta: dict[str, dict[str, Any]] = {}

    for dec, rec in zip(sim_result.decisions, sim_result.gw_records):
        gw = dec.gameweek
        # Build pre-deadline view with model expected_points_total AND last5_pred
        ddf_model = dataset.build_decision_df(
            gw=gw,
            score_source="expected_points_total",
            owned_ids=dec.squad_ids,
            last_known_meta=last_meta,
        )
        # Update last_meta strictly from current GW
        for r in ddf_model[ddf_model["player_key"].isin(dec.squad_ids)].to_dict("records"):
            last_meta[r["player_key"]] = {
                "player_name": r["player_name"],
                "position": r["position"],
                "team": r["team"],
                "value": int(r["value"]),
            }

        pts_map, mins_map = dataset.get_reveal_maps(gw)
        cap_id = dec.captain_id
        cap_row = ddf_model[ddf_model["player_key"] == cap_id].iloc[0]

        cap_actual_raw = float(pts_map.get(cap_id, 0.0))
        cap_actual_mins = int(mins_map.get(cap_id, 0))
        cap_model_ep = float(cap_row["score"])
        cap_last5 = float(cap_row["last5_pred"])
        cap_price_m = float(int(cap_row["value"]) / 10.0)
        cap_pos = str(cap_row["position"])

        # Rank of chosen captain among the 11 starters by actual points (1 = highest, 11 = lowest)
        xi_pts = pd.Series(
            [float(pts_map.get(p, 0.0)) for p in dec.xi_ids],
            index=list(dec.xi_ids),
            dtype=float,
        )
        xi_ranks = xi_pts.rank(method="average", ascending=False)
        cap_xi_rank = float(xi_ranks[cap_id])
        xi_max_pts = float(xi_pts.max())
        cap_is_xi_best = bool(cap_actual_raw >= xi_max_pts - 1e-12)

        # Also check same-XI R1 pick (highest last5 within this agent's XI)
        xi_df = ddf_model[ddf_model["player_key"].isin(dec.xi_ids)].copy()
        r1_cap_in_xi, _ = choose_captain_and_vice(xi_df, ddf_model, captain_rule="R1")
        r1_cap_actual_raw = float(pts_map.get(r1_cap_in_xi, 0.0))

        rows.append(
            {
                "season": season,
                "gameweek": gw,
                "agent": sim_result.agent_name,
                "captain_id": cap_id,
                "captain_name": str(cap_row["player_name"]),
                "position": cap_pos,
                "price_m": cap_price_m,
                "model_ep": cap_model_ep,
                "last5_pred": cap_last5,
                "actual_raw_points": cap_actual_raw,
                "actual_minutes": cap_actual_mins,
                "played_0_min": cap_actual_mins == 0,
                "played_lt_60_min": cap_actual_mins < 60,
                "played_1_to_59_min": 0 < cap_actual_mins < 60,
                "bias_ep_minus_actual": cap_model_ep - cap_actual_raw,
                "effective_captain": rec.effective_captain or "",
                "vice_captain_used": rec.vice_captain_used,
                "effective_raw_points": rec.captain_raw_points,
                "effective_doubled_points": rec.captain_doubled_points,
                "xi_rank_by_actual": cap_xi_rank,
                "cap_is_xi_best": cap_is_xi_best,
                "cap_in_xi_top3": cap_xi_rank <= 3.0,
                "r1_in_same_xi_id": r1_cap_in_xi,
                "r1_in_same_xi_actual_raw": r1_cap_actual_raw,
            }
        )

    return pd.DataFrame(rows)


def _format_agent_diag_summary(df: pd.DataFrame, label: str) -> dict[str, Any]:
    n = len(df)
    pos_counts = df["position"].value_counts().to_dict()
    return {
        "agent": label,
        "n_gws": n,
        "GK": f"{pos_counts.get('GK', 0)} ({pos_counts.get('GK', 0) / n:.1%})",
        "DEF": f"{pos_counts.get('DEF', 0)} ({pos_counts.get('DEF', 0) / n:.1%})",
        "MID": f"{pos_counts.get('MID', 0)} ({pos_counts.get('MID', 0) / n:.1%})",
        "FWD": f"{pos_counts.get('FWD', 0)} ({pos_counts.get('FWD', 0) / n:.1%})",
        "mean_price_m": float(df["price_m"].mean()),
        "mean_model_ep": float(df["model_ep"].mean()),
        "mean_actual_raw": float(df["actual_raw_points"].mean()),
        "mean_eff_raw": float(df["effective_raw_points"].mean()),
        "pct_0_min": float(df["played_0_min"].mean()),
        "n_0_min": int(df["played_0_min"].sum()),
        "pct_lt_60": float(df["played_lt_60_min"].mean()),
        "n_lt_60": int(df["played_lt_60_min"].sum()),
        "pct_1_59": float(df["played_1_to_59_min"].mean()),
        "n_1_59": int(df["played_1_to_59_min"].sum()),
        "mean_xi_rank": float(df["xi_rank_by_actual"].mean()),
        "median_xi_rank": float(df["xi_rank_by_actual"].median()),
        "pct_xi_best": float(df["cap_is_xi_best"].mean()),
        "pct_xi_top3": float(df["cap_in_xi_top3"].mean()),
    }


def run_captain_analysis(repo_root: Path) -> dict[str, Any]:
    """Run Part 1 diagnosis and Parts 2–3 rule evaluation/selection across all 4 seasons."""
    datasets: dict[str, SeasonDataset] = {}
    metas: dict[str, dict[str, Any]] = {}
    for season in ALL_TEST_SEASONS:
        ds, meta = inspect_and_load_season(repo_root, season=season, verbose=False)
        datasets[season] = ds
        metas[season] = meta

    # Run Last5Agent (all 4 seasons) and ModelAgent under all 4 captain rules (R0..R3)
    last5_results: dict[str, SimulationResult] = {}
    model_rule_results: dict[str, dict[str, SimulationResult]] = {r: {} for r in CAPTAIN_RULES}

    for season in ALL_TEST_SEASONS:
        print(f"=== Simulating {season} (Last5Agent + ModelAgent R0..R3) ===", flush=True)
        ds = datasets[season]
        last5_results[season] = run_season_simulation(
            ds, OptimizingAgent("Last5Agent", score_source="last5_pred", allow_transfers=True)
        )
        for rule in CAPTAIN_RULES:
            res = run_season_simulation(
                ds,
                OptimizingAgent(
                    f"ModelAgent({rule})",
                    score_source="expected_points_total",
                    allow_transfers=True,
                    captain_rule=rule,
                ),
            )
            model_rule_results[rule][season] = res

            # Structural verification: XI and transfers must be 100% identical to R0!
            if rule != "R0":
                r0_res = model_rule_results["R0"][season]
                for d0, dr in zip(r0_res.decisions, res.decisions):
                    if (
                        d0.squad_ids != dr.squad_ids
                        or d0.xi_ids != dr.xi_ids
                        or d0.transfers_in != dr.transfers_in
                        or d0.transfers_out != dr.transfers_out
                    ):
                        raise AssertionError(
                            f"Rule {rule} changed squad/XI/transfers in {season} GW{d0.gameweek}!"
                        )

    # ------------------------------------------------------------------
    # PART 1: Diagnosis (ModelAgent R0 vs Last5Agent across all 4 seasons)
    # ------------------------------------------------------------------
    model_diag = pd.concat(
        [extract_captain_diagnostics(s, datasets[s], model_rule_results["R0"][s]) for s in ALL_TEST_SEASONS],
        ignore_index=True,
    )
    last5_diag = pd.concat(
        [extract_captain_diagnostics(s, datasets[s], last5_results[s]) for s in ALL_TEST_SEASONS],
        ignore_index=True,
    )

    m_sum = _format_agent_diag_summary(model_diag, "ModelAgent (R0)")
    l_sum = _format_agent_diag_summary(last5_diag, "Last5Agent")

    # Model captain bias by position
    bias_by_pos_rows: list[dict[str, Any]] = []
    for pos in rules.POSITION_ORDER:
        sub = model_diag[model_diag["position"] == pos]
        if sub.empty:
            bias_by_pos_rows.append(
                {"position": pos, "n": 0, "mean_price_m": np.nan, "mean_model_ep": np.nan, "mean_actual_raw": np.nan, "mean_bias": np.nan}
            )
        else:
            bias_by_pos_rows.append(
                {
                    "position": pos,
                    "n": int(len(sub)),
                    "mean_price_m": float(sub["price_m"].mean()),
                    "mean_model_ep": float(sub["model_ep"].mean()),
                    "mean_actual_raw": float(sub["actual_raw_points"].mean()),
                    "mean_bias": float(sub["bias_ep_minus_actual"].mean()),
                }
            )
    bias_by_pos_rows.append(
        {
            "position": "ALL",
            "n": int(len(model_diag)),
            "mean_price_m": float(model_diag["price_m"].mean()),
            "mean_model_ep": float(model_diag["model_ep"].mean()),
            "mean_actual_raw": float(model_diag["actual_raw_points"].mean()),
            "mean_bias": float(model_diag["bias_ep_minus_actual"].mean()),
        }
    )

    # Agreement / disagreement: ModelAgent captain vs Last5Agent captain
    paired_diag = model_diag[["season", "gameweek", "captain_id", "actual_raw_points", "effective_raw_points"]].merge(
        last5_diag[["season", "gameweek", "captain_id", "actual_raw_points", "effective_raw_points"]],
        on=["season", "gameweek"],
        suffixes=("_model", "_last5"),
    )
    same_cap_mask = paired_diag["captain_id_model"] == paired_diag["captain_id_last5"]
    n_total_gws = int(len(paired_diag))
    n_same_cap = int(same_cap_mask.sum())
    n_diff_cap = n_total_gws - n_same_cap
    diff_df = paired_diag[~same_cap_mask]

    # Same-XI disagreement: within ModelAgent's own XI, R0 vs R1
    same_xi_agree_mask = model_diag["captain_id"] == model_diag["r1_in_same_xi_id"]
    n_same_xi_agree = int(same_xi_agree_mask.sum())
    n_same_xi_diff = n_total_gws - n_same_xi_agree
    same_xi_diff_df = model_diag[~same_xi_agree_mask]

    # ------------------------------------------------------------------
    # PART 3: Selection protocol (2022-23 + 2023-24 -> select; 2024-25 + 2025-26 -> holdout)
    # ------------------------------------------------------------------
    def _collect_series(rule: str, seasons: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cap_2x: list[float] = []
        cap_raw: list[float] = []
        net_pts: list[float] = []
        for s in seasons:
            df = model_rule_results[rule][s].to_dataframe()
            cap_2x.extend(df["captain_doubled_points"].to_numpy(dtype=float).tolist())
            cap_raw.extend(df["captain_raw_points"].to_numpy(dtype=float).tolist())
            net_pts.extend(df["net_points"].to_numpy(dtype=float).tolist())
        return np.asarray(cap_2x), np.asarray(cap_raw), np.asarray(net_pts)

    selection_means: dict[str, float] = {}
    selection_rows: list[dict[str, Any]] = []
    for rule in CAPTAIN_RULES:
        sel_2x, sel_raw, sel_net = _collect_series(rule, SELECTION_SEASONS)
        selection_means[rule] = float(sel_2x.mean())
        selection_rows.append(
            {
                "rule": rule,
                "n_gws": len(sel_2x),
                "mean_cap_2x_per_gw": float(sel_2x.mean()),
                "mean_cap_raw_per_gw": float(sel_raw.mean()),
                "total_cap_2x": float(sel_2x.sum()),
                "cap_success_rate": float((sel_raw >= rules.CAPTAIN_SUCCESS_RAW_THRESHOLD).mean()),
                "total_net_points": float(sel_net.sum()),
            }
        )

    # Strict out-of-sample selection: ONLY 2022-23 and 2023-24!
    selected_rule = max(CAPTAIN_RULES, key=lambda r: selection_means[r])

    # Holdout paired comparisons (every rule R1..R3 vs R0 on 2024-25 + 2025-26)
    r0_hold_2x, r0_hold_raw, r0_hold_net = _collect_series("R0", HOLDOUT_SEASONS)
    holdout_paired_cap: dict[str, dict[str, float]] = {}
    holdout_paired_net: dict[str, dict[str, float]] = {}
    for rule in CAPTAIN_RULES:
        if rule == "R0":
            continue
        r_hold_2x, _r_hold_raw, r_hold_net = _collect_series(rule, HOLDOUT_SEASONS)
        holdout_paired_cap[rule] = paired_bootstrap_gw_diff(
            r_hold_2x, r0_hold_2x, n_bootstrap=BOOTSTRAP_ITERATIONS, seed=BOOTSTRAP_SEED
        )
        holdout_paired_net[rule] = paired_bootstrap_gw_diff(
            r_hold_net, r0_hold_net, n_bootstrap=BOOTSTRAP_ITERATIONS, seed=BOOTSTRAP_SEED
        )

    # Full 4-season transparency table for all 4 rules
    all_rules_table_rows: list[str] = []
    for season in ALL_TEST_SEASONS:
        split_tag = "SELECTION" if season in SELECTION_SEASONS else "HOLDOUT"
        for rule in CAPTAIN_RULES:
            s = model_rule_results[rule][season].summary_dict()
            mark = " **" if rule == selected_rule else ""
            mark_end = "**" if rule == selected_rule else ""
            all_rules_table_rows.append(
                f"| {season} ({split_tag}) | {mark}{rule}{mark_end} | {s['n_gws']} "
                f"| {s['captain_points_total']:.0f} | {s['captain_points_total'] / s['n_gws']:.2f} "
                f"| {s['captain_success_rate']:.1%} ({s['captain_successes']}/{s['n_gws']}) "
                f"| {s['total_points']:.1f} |"
            )

    # Build Markdown report results/captain_analysis.md
    sel_cap_ci = holdout_paired_cap.get(selected_rule)
    sel_net_ci = holdout_paired_net.get(selected_rule)
    if selected_rule == "R0":
        holdout_verdict = (
            "Selection seasons (`2022-23` + `2023-24`) selected **`R0`** (the existing rule) "
            "as the highest mean captain points/GW rule; therefore no change to the captain rule is warranted."
        )
    else:
        assert sel_cap_ci is not None and sel_net_ci is not None
        ci_positive = sel_cap_ci["ci_95_low_per_gw"] > 0.0
        if ci_positive:
            holdout_verdict = (
                f"Selection seasons (`2022-23` + `2023-24`) chose **`{selected_rule}`**. "
                f"On the holdout seasons (`2024-25` + `2025-26`, {sel_cap_ci['n_gws']} GWs), `{selected_rule}` changed "
                f"captain points (2x) by **`{sel_cap_ci['mean_diff_per_gw']:+.3f}` pts/GW** "
                f"(95% CI `[{sel_cap_ci['ci_95_low_per_gw']:+.3f}, {sel_cap_ci['ci_95_high_per_gw']:+.3f}]`) "
                f"and ModelAgent total points by **`{sel_net_ci['total_diff']:+.1f}` pts** "
                f"(`{sel_net_ci['mean_diff_per_gw']:+.3f}` pts/GW, 95% CI `[{sel_net_ci['ci_95_low_per_gw']:+.3f}, {sel_net_ci['ci_95_high_per_gw']:+.3f}]`). "
                "The 95% holdout bootstrap CI excludes 0 in the positive direction."
            )
        else:
            holdout_verdict = (
                f"Selection seasons (`2022-23` + `2023-24`) chose **`{selected_rule}`**. "
                f"On the holdout seasons (`2024-25` + `2025-26`, {sel_cap_ci['n_gws']} GWs), `{selected_rule}` changed "
                f"captain points (2x) by **`{sel_cap_ci['mean_diff_per_gw']:+.3f}` pts/GW** "
                f"(95% CI `[{sel_cap_ci['ci_95_low_per_gw']:+.3f}, {sel_cap_ci['ci_95_high_per_gw']:+.3f}]`) "
                f"and ModelAgent total points by **`{sel_net_ci['total_diff']:+.1f}` pts** "
                f"(`{sel_net_ci['mean_diff_per_gw']:+.3f}` pts/GW, 95% CI `[{sel_net_ci['ci_95_low_per_gw']:+.3f}, {sel_net_ci['ci_95_high_per_gw']:+.3f}]`). "
                "Because the 95% holdout bootstrap CI **includes 0** (or is negative), we do **NOT** claim statistically significant improvement on holdout."
            )

    md_lines = [
        "# Stage 7a-3: Captain Diagnosis & Rule Selection",
        "",
        "Diagnosis of why `ModelAgent` trailed `Last5Agent` on captain points across `2022-23`–`2025-26` (`151` GWs), followed by a pre-registered 4-rule comparison (`R0`, `R1`, `R2`, `R3`) with strict chronological selection (`2022-23` + `2023-24`) and holdout evaluation (`2024-25` + `2025-26`). Squad selection, transfers, and starting XI are kept 100% identical across all 4 rules.",
        "",
        "---",
        "",
        "## Part 1: Diagnosis (`ModelAgent` vs `Last5Agent`, All 4 Seasons, 151 GWs)",
        "",
        "### 1.1 Captain Position Distribution, Price, Expected vs Actual Points, Minutes & XI Rank",
        "",
        "Metrics below evaluate the **chosen captain** at deadline (plus `mean eff raw` with vice-captain fallback when the chosen captain played 0 minutes). `XI rank` ranks the 11 chosen starters by actual points (`1` = highest scorer in XI, `11` = lowest).",
        "",
        "| metric | ModelAgent (R0) | Last5Agent |",
        "| --- | --- | --- |",
        f"| Gameweeks | {m_sum['n_gws']} | {l_sum['n_gws']} |",
        f"| Position: GK | {m_sum['GK']} | {l_sum['GK']} |",
        f"| Position: DEF | {m_sum['DEF']} | {l_sum['DEF']} |",
        f"| Position: MID | {m_sum['MID']} | {l_sum['MID']} |",
        f"| Position: FWD | {m_sum['FWD']} | {l_sum['FWD']} |",
        f"| Mean captain price (£m) | £{m_sum['mean_price_m']:.2f}m | £{l_sum['mean_price_m']:.2f}m |",
        f"| Mean model expected points (`expected_points_total`) | {m_sum['mean_model_ep']:.3f} | {l_sum['mean_model_ep']:.3f} |",
        f"| Mean chosen captain actual raw points | {m_sum['mean_actual_raw']:.3f} | {l_sum['mean_actual_raw']:.3f} |",
        f"| Mean effective captain raw points (after VC fallback) | {m_sum['mean_eff_raw']:.3f} | {l_sum['mean_eff_raw']:.3f} |",
        f"| Captain played 0 minutes | {m_sum['n_0_min']}/{m_sum['n_gws']} ({m_sum['pct_0_min']:.1%}) | {l_sum['n_0_min']}/{l_sum['n_gws']} ({l_sum['pct_0_min']:.1%}) |",
        f"| Captain played < 60 minutes (includes 0 min) | {m_sum['n_lt_60']}/{m_sum['n_gws']} ({m_sum['pct_lt_60']:.1%}) | {l_sum['n_lt_60']}/{l_sum['n_gws']} ({l_sum['pct_lt_60']:.1%}) |",
        f"| Captain played 1–59 minutes | {m_sum['n_1_59']}/{m_sum['n_gws']} ({m_sum['pct_1_59']:.1%}) | {l_sum['n_1_59']}/{l_sum['n_gws']} ({l_sum['pct_1_59']:.1%}) |",
        f"| Mean rank of captain among XI by actual points (1=best, 11=worst) | {m_sum['mean_xi_rank']:.2f} (median {m_sum['median_xi_rank']:.1f}) | {l_sum['mean_xi_rank']:.2f} (median {l_sum['median_xi_rank']:.1f}) |",
        f"| Captain was #1 actual scorer in XI | {m_sum['pct_xi_best']:.1%} | {l_sum['pct_xi_best']:.1%} |",
        f"| Captain was in top 3 actual scorers in XI | {m_sum['pct_xi_top3']:.1%} | {l_sum['pct_xi_top3']:.1%} |",
        "",
        "### 1.2 Model Captain Bias (`expected_points_total - actual_raw_points`) by Position",
        "",
        "| position | n | mean price (£m) | mean expected (model) | mean actual raw | mean bias (expected - actual) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in bias_by_pos_rows:
        if r["n"] == 0:
            md_lines.append(f"| {r['position']} | 0 | — | — | — | — |")
        else:
            md_lines.append(
                f"| {r['position']} | {r['n']} | £{r['mean_price_m']:.2f}m "
                f"| {r['mean_model_ep']:.3f} | {r['mean_actual_raw']:.3f} | {r['mean_bias']:+.3f} |"
            )

    md_lines.extend(
        [
            "",
            "### 1.3 Agreement & Disagreement (`ModelAgent` vs `Last5Agent`)",
            "",
            f"- **Cross-agent captain agreement (`ModelAgent` captain == `Last5Agent` captain):** **{n_same_cap} / {n_total_gws}** GWs (**{n_same_cap / n_total_gws:.1%}**); disagreed in **{n_diff_cap}** GWs (**{n_diff_cap / n_total_gws:.1%}**).",
            f"- **When `ModelAgent` and `Last5Agent` chose different captains (`n = {n_diff_cap}` GWs):**",
            f"  - `ModelAgent` chosen captain mean actual raw points: **{diff_df['actual_raw_points_model'].mean():.3f}** (effective raw w/ VC: **{diff_df['effective_raw_points_model'].mean():.3f}**; 2x: **{2.0 * diff_df['effective_raw_points_model'].mean():.2f}**).",
            f"  - `Last5Agent` chosen captain mean actual raw points: **{diff_df['actual_raw_points_last5'].mean():.3f}** (effective raw w/ VC: **{diff_df['effective_raw_points_last5'].mean():.3f}**; 2x: **{2.0 * diff_df['effective_raw_points_last5'].mean():.2f}**).",
            f"- **Same-XI check (`R0` vs `R1` inside `ModelAgent`'s identical XI):** agreed in **{n_same_xi_agree} / {n_total_gws}** GWs (**{n_same_xi_agree / n_total_gws:.1%}**); disagreed in **{n_same_xi_diff}** GWs (**{n_same_xi_diff / n_total_gws:.1%}**).",
            f"  - On those **{n_same_xi_diff}** disagreeing GWs (same XI): `R0` (model top pick) mean actual raw = **{same_xi_diff_df['actual_raw_points'].mean():.3f}** vs `R1` (Last5 top pick in XI) mean actual raw = **{same_xi_diff_df['r1_in_same_xi_actual_raw'].mean():.3f}**.",
            "",
            "---",
            "",
            "## Part 2: Candidate Captain Rules (Fixed in Advance)",
            "",
            *[f"- **`{r}`:** {RULE_DESCRIPTIONS[r]}" for r in CAPTAIN_RULES],
            "- Vice-captain = second best under the same rule (fallback to `R0` if `R3` has fewer than 2 qualifying XI players).",
            "- Squad, transfers, and starting XI are identical across `R0`, `R1`, `R2`, and `R3`.",
            "",
            "---",
            "",
            "## Part 3: Selection Protocol (`2022-23` + `2023-24`) & Holdout Evaluation (`2024-25` + `2025-26`)",
            "",
            f"### Headline Result",
            "",
            holdout_verdict,
            "",
            "### 3.1 Selection Split (`2022-23` + `2023-24`, 75 GWs — USED FOR RULE SELECTION)",
            "",
            "| rule | GWs | mean captain pts / GW (2x) | mean captain raw / GW | total captain pts (2x) | captain success (raw >= 6) | ModelAgent total net pts |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in selection_rows:
        tag = " **(SELECTED)**" if row["rule"] == selected_rule else ""
        md_lines.append(
            f"| {row['rule']}{tag} | {row['n_gws']} | {row['mean_cap_2x_per_gw']:.3f} "
            f"| {row['mean_cap_raw_per_gw']:.3f} | {row['total_cap_2x']:.0f} "
            f"| {row['cap_success_rate']:.1%} | {row['total_net_points']:.1f} |"
        )

    md_lines.extend(
        [
            "",
            "### 3.2 Holdout Evaluation (`2024-25` + `2025-26`, 76 GWs — NOT USED FOR SELECTION)",
            "",
            f"Paired bootstrap over the `76` holdout gameweeks (`n_bootstrap={BOOTSTRAP_ITERATIONS}`, `seed={BOOTSTRAP_SEED}`). Note: because XI and transfers are identical across rules, the net total-points change equals the effective captain bonus change (`1x` raw captain diff = half of `2x` captain pts diff).",
            "",
            "| rule vs R0 (holdout 76 GWs) | captain 2x diff / GW | captain 2x 95% CI / GW | ModelAgent total pts diff (holdout) | net pts diff / GW | net pts 95% CI / GW |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for rule in ("R1", "R2", "R3"):
        c_ci = holdout_paired_cap[rule]
        n_ci = holdout_paired_net[rule]
        tag = " **(SELECTED)**" if rule == selected_rule else ""
        md_lines.append(
            f"| {rule}{tag} - R0 | {c_ci['mean_diff_per_gw']:+.3f} "
            f"| [{c_ci['ci_95_low_per_gw']:+.3f}, {c_ci['ci_95_high_per_gw']:+.3f}] "
            f"| {n_ci['total_diff']:+.1f} "
            f"| {n_ci['mean_diff_per_gw']:+.3f} "
            f"| [{n_ci['ci_95_low_per_gw']:+.3f}, {n_ci['ci_95_high_per_gw']:+.3f}] |"
        )

    # Holdout per-season total-points effect for selected rule vs R0
    r0_24 = model_rule_results["R0"]["2024-25"].summary_dict()["total_points"]
    r0_25 = model_rule_results["R0"]["2025-26"].summary_dict()["total_points"]
    sel_24 = model_rule_results[selected_rule]["2024-25"].summary_dict()["total_points"]
    sel_25 = model_rule_results[selected_rule]["2025-26"].summary_dict()["total_points"]

    md_lines.extend(
        [
            "",
            f"**Holdout total-points effect for selected rule (`{selected_rule}` vs `R0`):**",
            f"- `2024-25` (HOLDOUT): `{selected_rule}` = **{sel_24:.1f}** vs `R0` = **{r0_24:.1f}** (diff **`{sel_24 - r0_24:+.1f}` pts**)",
            f"- `2025-26` (HOLDOUT): `{selected_rule}` = **{sel_25:.1f}** vs `R0` = **{r0_25:.1f}** (diff **`{sel_25 - r0_25:+.1f}` pts**)",
            f"- Combined holdout (`2024-25` + `2025-26`): `{selected_rule}` = **{sel_24 + sel_25:.1f}** vs `R0` = **{r0_24 + r0_25:.1f}** (diff **`{(sel_24 + sel_25) - (r0_24 + r0_25):+.1f}` pts**)",
            "",
            "### 3.3 Full Transparency Table: All 4 Rules Across All 4 Seasons",
            "",
            f"Selection seasons (`2022-23`, `2023-24`) are marked `SELECTION`; holdout seasons (`2024-25`, `2025-26`) are marked `HOLDOUT`. The rule selected on the selection split (`{selected_rule}`) is highlighted in bold.",
            "",
            "| season (split) | rule | GWs | captain pts (2x) | avg captain pts / GW (2x) | captain success (raw >= 6) | ModelAgent total net pts |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            *all_rules_table_rows,
            "",
            "## Caveats",
            "",
            "- Only 2 holdout seasons (`76` GWs) are available; captaincy has extreme right-tail variance, so confidence intervals are wide.",
            "- Same simulation caveats apply (no chips, 1-GW transfer horizon, price assumption A1, dataset prices rather than live snapshots, backtest only).",
            "",
        ]
    )

    out_path = repo_root / "results" / "captain_analysis.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nWrote captain analysis report to {out_path}", flush=True)

    return {
        "selected_rule": selected_rule,
        "model_diag_summary": m_sum,
        "last5_diag_summary": l_sum,
        "bias_by_pos": bias_by_pos_rows,
        "selection_rows": selection_rows,
        "holdout_paired_cap": holdout_paired_cap,
        "holdout_paired_net": holdout_paired_net,
        "out_path": out_path,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    run_captain_analysis(repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
