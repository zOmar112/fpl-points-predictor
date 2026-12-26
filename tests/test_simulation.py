"""Unit and integration tests for Stage 7a FPL season simulation and rules."""

from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src import fpl_rules as rules
from src.simulate import (
    OptimizingAgent,
    RandomValidAgent,
    SeasonDataset,
    assert_no_actual_columns,
    inspect_and_load_season,
    run_season_simulation,
    select_starting_xi,
    solve_initial_squad_milp,
    solve_transfer_plan_milp,
)


def _make_synthetic_season(
    n_gws: int = 5,
    include_dgw_gw: int | None = 3,
    include_bgw_gw: int | None = 4,
    seed: int = 123,
) -> pd.DataFrame:
    """Build a synthetic multi-GW FPL season with 8 clubs, 40 players, price changes, DGW & BGW."""
    rng = np.random.default_rng(seed)
    clubs = [f"Club_{i}" for i in range(1, 9)]
    # 5 players per club: 1 GK, 2 DEF, 1 MID, 1 FWD -> 8 GK, 16 DEF, 8 MID, 8 FWD = 40 players.
    # Add 1 extra MID & 1 extra FWD per club? Wait: 8 MID & 8 FWD is already >= 5 MID & 3 FWD.
    roster: list[dict[str, object]] = []
    pos_template = ["GK", "DEF", "DEF", "MID", "MID", "FWD"]  # 6 per club = 48 players
    base_price_by_pos = {"GK": 40, "DEF": 45, "MID": 55, "FWD": 60}

    pid = 0
    for c_idx, club in enumerate(clubs):
        for p_idx, pos in enumerate(pos_template):
            pid += 1
            price0 = base_price_by_pos[pos] + (c_idx % 4) * 5 + (p_idx % 2) * 5
            roster.append(
                {
                    "player_key": f"p_{pid:02d}",
                    "player_name": f"Player {pid:02d}",
                    "position": pos,
                    "team": club,
                    "base_price": price0,
                    "base_skill": 2.0 + (c_idx % 5) * 0.6 + (0.5 if pos in ("MID", "FWD") else 0.0),
                }
            )

    rows: list[dict[str, object]] = []
    for gw in range(1, n_gws + 1):
        for r in roster:
            # Blank GW: Club_1 has no fixture in include_bgw_gw
            if include_bgw_gw is not None and gw == include_bgw_gw and r["team"] == "Club_1":
                continue

            # Price drifts modestly across GWs (some rise, some fall)
            drift = (gw - 1) * (1 if int(str(r["player_key"])[-2:]) % 2 == 0 else -1)
            val = max(40, int(r["base_price"]) + drift)

            # Double GW: Club_2 plays 2 fixtures in include_dgw_gw (2 raw rows!)
            n_fix = 2 if (include_dgw_gw is not None and gw == include_dgw_gw and r["team"] == "Club_2") else 1
            for _ in range(n_fix):
                ep = float(max(0.1, float(r["base_skill"]) + rng.normal(0.0, 1.2)))
                l5 = float(max(0.0, float(r["base_skill"]) + rng.normal(0.0, 1.5)))
                mins = int(0 if rng.random() < 0.15 else 90)
                actual_pts = float(0.0 if mins == 0 else round(max(0.0, ep + rng.normal(0.0, 3.0))))
                rows.append(
                    {
                        "gameweek": gw,
                        "player_key": r["player_key"],
                        "player_name": r["player_name"],
                        "position": r["position"],
                        "team": r["team"],
                        "value": val,
                        "expected_points_total": ep,
                        "last5_pred": l5,
                        "total_points": actual_pts,
                        "minutes": mins,
                    }
                )
    return pd.DataFrame(rows)


class TestFPLRulesUnit(unittest.TestCase):
    def test_selling_price_rule(self) -> None:
        # Rise by +0.1m (odd tenth) -> floor(1/2)=0 -> sell at purchase price
        self.assertEqual(rules.selling_price_tenths(100, 101), 100)
        # Rise by +0.2m (even tenth) -> +0.1m profit
        self.assertEqual(rules.selling_price_tenths(100, 102), 101)
        # Rise by +0.5m (odd tenth) -> floor(5/2)=2 -> +0.2m profit
        self.assertEqual(rules.selling_price_tenths(100, 105), 102)
        # Rise by +0.6m -> +0.3m profit
        self.assertEqual(rules.selling_price_tenths(80, 86), 83)
        # Price fell -> sell at current price
        self.assertEqual(rules.selling_price_tenths(100, 97), 97)
        # Unchanged -> sell at current price
        self.assertEqual(rules.selling_price_tenths(65, 65), 65)
        # Float convenience wrapper
        self.assertAlmostEqual(rules.selling_price_millions(10.0, 10.5), 10.2, places=6)
        self.assertAlmostEqual(rules.selling_price_millions(10.0, 9.8), 9.8, places=6)

    def test_hit_and_free_transfer_accounting(self) -> None:
        # 2 transfers with 1 free = -4 hit
        self.assertEqual(rules.compute_transfer_hit(2, 1), 4)
        # 3 transfers with 1 free = -8 hit
        self.assertEqual(rules.compute_transfer_hit(3, 1), 8)
        # 1 transfer with 1 free = 0 hit
        self.assertEqual(rules.compute_transfer_hit(1, 1), 0)
        # 3 transfers with 3 banked free = 0 hit
        self.assertEqual(rules.compute_transfer_hit(3, 3), 0)

        # Rollover up to max 5 banked
        ft = rules.GW2_INITIAL_FREE_TRANSFERS
        self.assertEqual(ft, 1)
        ft = rules.next_free_transfers(ft, 0)  # -> 2
        self.assertEqual(ft, 2)
        ft = rules.next_free_transfers(ft, 0)  # -> 3
        self.assertEqual(ft, 3)
        ft = rules.next_free_transfers(ft, 0)  # -> 4
        self.assertEqual(ft, 4)
        ft = rules.next_free_transfers(ft, 0)  # -> 5
        self.assertEqual(ft, 5)
        ft = rules.next_free_transfers(ft, 0)  # capped at 5
        self.assertEqual(ft, 5)
        # Spend 2 out of 5 banked -> 3 remaining + 1 new = 4
        ft = rules.next_free_transfers(ft, 2)
        self.assertEqual(ft, 4)
        # Spend 3 out of 1 (took -8 hit) -> 0 remaining + 1 new = 1
        ft = rules.next_free_transfers(1, 3)
        self.assertEqual(ft, 1)

        # Threshold constants & required gain calculation
        self.assertEqual(rules.FREE_TRANSFER_MIN_GAIN, 1.0)
        self.assertEqual(rules.PAID_TRANSFER_MIN_GAIN, 4.5)
        self.assertAlmostEqual(rules.required_transfer_gain(1, 1), 1.0)
        self.assertAlmostEqual(rules.required_transfer_gain(2, 1), 5.5)  # 1 free (1.0) + 1 paid (4.5)
        self.assertAlmostEqual(rules.required_transfer_gain(3, 2), 6.5)  # 2 free (2.0) + 1 paid (4.5)

    def test_autosub_gk_and_formation_preserving_outfield_order(self) -> None:
        positions = {
            "gk1": "GK",
            "gk2": "GK",
            "d1": "DEF",
            "d2": "DEF",
            "d3": "DEF",
            "d4": "DEF",
            "d5": "DEF",
            "m1": "MID",
            "m2": "MID",
            "m3": "MID",
            "m4": "MID",
            "m5": "MID",
            "f1": "FWD",
            "f2": "FWD",
            "f3": "FWD",
        }
        # Starting XI: 3-4-3 (minimum 3 DEF!).
        xi = ["gk1", "d1", "d2", "d3", "m1", "m2", "m3", "m4", "f1", "f2", "f3"]
        bench_gk = "gk2"
        # Bench order: m5 (1st), d4 (2nd), d5 (3rd)
        bench_out = ["m5", "d4", "d5"]

        # Case 1: gk1 played 0 min, d1 played 0 min.
        # Because XI only has 3 DEFs, m5 (1st bench) CANNOT replace d1 (would drop DEF to 2).
        # Must skip m5 and bring on d4 (2nd bench), plus gk2 replaces gk1!
        minutes = {p: 90 for p in positions}
        minutes["gk1"] = 0
        minutes["d1"] = 0
        points = {p: 2.0 for p in positions}
        points["gk1"] = 0.0
        points["gk2"] = 6.0
        points["d1"] = 0.0
        points["m5"] = 10.0  # Higher points, but illegal to sub on for d1!
        points["d4"] = 5.0
        points["f1"] = 8.0  # Captain

        res = rules.score_gameweek(
            xi_ids=xi,
            bench_gk_id=bench_gk,
            bench_outfield_ids=bench_out,
            captain_id="f1",
            vice_captain_id="m1",
            positions_by_id=positions,
            actual_minutes=minutes,
            actual_points=points,
            hit_points=4,
        )
        self.assertIn("gk2", res.final_xi)
        self.assertNotIn("gk1", res.final_xi)
        self.assertIn("d4", res.final_xi)
        self.assertNotIn("d1", res.final_xi)
        self.assertNotIn("m5", res.final_xi)
        self.assertTrue(rules.is_valid_xi_formation([positions[p] for p in res.final_xi]))
        # Base XI = gk2(6) + d2(2)+d3(2)+d4(5) + 4*MID(8) + f1(8)+f2(2)+f3(2) = 35; cap bonus = +8 -> gross 43; hit 4 -> net 39
        self.assertAlmostEqual(res.xi_base_points, 35.0)
        self.assertAlmostEqual(res.captain_bonus_points, 8.0)
        self.assertAlmostEqual(res.gross_points, 43.0)
        self.assertAlmostEqual(res.net_points, 39.0)

        # Case 2: 2 DEFs (d1, d2) didn't play in 3-4-3 -> skip m5, bring on BOTH d4 and d5!
        minutes2 = {p: 90 for p in positions}
        minutes2["d1"] = 0
        minutes2["d2"] = 0
        final_xi2, subs_in2, subs_out2 = rules.apply_autosubs(
            xi_ids=xi,
            bench_gk_id=bench_gk,
            bench_outfield_ids=bench_out,
            positions_by_id=positions,
            actual_minutes=minutes2,
        )
        self.assertEqual(set(subs_in2), {"d4", "d5"})
        self.assertEqual(set(subs_out2), {"d1", "d2"})
        self.assertTrue(rules.is_valid_xi_formation([positions[p] for p in final_xi2]))

        # Case 3: m1 (MID) didn't play in 3-4-3 -> m5 (1st bench) IS allowed (3-4-3 stays valid).
        minutes3 = {p: 90 for p in positions}
        minutes3["m1"] = 0
        final_xi3, subs_in3, subs_out3 = rules.apply_autosubs(
            xi_ids=xi,
            bench_gk_id=bench_gk,
            bench_outfield_ids=bench_out,
            positions_by_id=positions,
            actual_minutes=minutes3,
        )
        self.assertEqual(subs_in3, ("m5",))
        self.assertEqual(subs_out3, ("m1",))
        self.assertTrue(rules.is_valid_xi_formation([positions[p] for p in final_xi3]))

    def test_captain_to_vice_captain_fallback(self) -> None:
        positions = {
            "gk1": "GK", "gk2": "GK",
            "d1": "DEF", "d2": "DEF", "d3": "DEF", "d4": "DEF", "d5": "DEF",
            "m1": "MID", "m2": "MID", "m3": "MID", "m4": "MID", "m5": "MID",
            "f1": "FWD", "f2": "FWD", "f3": "FWD",
        }
        xi = ["gk1", "d1", "d2", "d3", "d4", "m1", "m2", "m3", "m4", "f1", "f2"]
        minutes = {p: 90 for p in positions}
        points = {p: 2.0 for p in positions}
        # Captain f1 plays 0 minutes -> vice-captain m1 scores x2 AND f1 autosubbed for m5
        minutes["f1"] = 0
        points["f1"] = 0.0
        points["m1"] = 11.0  # Vice-captain
        points["m5"] = 4.0   # First bench outfielder

        res = rules.score_gameweek(
            xi_ids=xi,
            bench_gk_id="gk2",
            bench_outfield_ids=["m5", "d5", "f3"],
            captain_id="f1",
            vice_captain_id="m1",
            positions_by_id=positions,
            actual_minutes=minutes,
            actual_points=points,
        )
        self.assertEqual(res.effective_captain, "m1")
        self.assertTrue(res.vice_captain_used)
        self.assertAlmostEqual(res.captain_raw_points, 11.0)
        self.assertAlmostEqual(res.captain_bonus_points, 11.0)
        self.assertIn("m5", res.final_xi)

        # Both captain and vice play 0 minutes -> no captain doubling
        minutes["m1"] = 0
        points["m1"] = 0.0
        res_both_zero = rules.score_gameweek(
            xi_ids=xi,
            bench_gk_id="gk2",
            bench_outfield_ids=["m5", "d5", "f3"],
            captain_id="f1",
            vice_captain_id="m1",
            positions_by_id=positions,
            actual_minutes=minutes,
            actual_points=points,
        )
        self.assertIsNone(res_both_zero.effective_captain)
        self.assertAlmostEqual(res_both_zero.captain_bonus_points, 0.0)


class TestSimulationEngine(unittest.TestCase):
    def test_squad_and_xi_always_valid_every_gw(self) -> None:
        raw_df = _make_synthetic_season(n_gws=6, include_dgw_gw=3, include_bgw_gw=4, seed=7)
        dataset = SeasonDataset(raw_df)

        for agent in (
            OptimizingAgent("ModelAgent", score_source="expected_points_total", allow_transfers=True),
            OptimizingAgent("Last5Agent", score_source="last5_pred", allow_transfers=True),
            OptimizingAgent("NoTransfersAgent", score_source="expected_points_total", allow_transfers=False),
            RandomValidAgent(seed=0),
        ):
            res = run_season_simulation(dataset, agent)
            self.assertEqual(len(res.gw_records), 6)

            for idx, dec in enumerate(res.decisions):
                gw = dec.gameweek
                # Rebuild GW metadata to verify squad & XI independently
                ddf = dataset.build_decision_df(
                    gw=gw,
                    score_source=agent.score_source,
                    owned_ids=dec.squad_ids,
                    last_known_meta=res.final_state.last_known_meta,
                )
                pos_map = dict(zip(ddf["player_key"], ddf["position"]))
                team_map = dict(zip(ddf["player_key"], ddf["team"]))

                # 15 unique players, exact positions, club <= 3, non-negative bank
                self.assertEqual(len(dec.squad_ids), 15)
                self.assertEqual(len(set(dec.squad_ids)), 15)
                self.assertEqual(Counter(pos_map[p] for p in dec.squad_ids), rules.SQUAD_POSITIONS)
                self.assertLessEqual(max(Counter(team_map[p] for p in dec.squad_ids).values()), 3)
                self.assertGreaterEqual(dec.bank_tenths_after, 0)

                if idx == 0:
                    val_map = dict(zip(ddf["player_key"], ddf["value"].astype(int)))
                    gw1_spend = sum(val_map[p] for p in dec.squad_ids)
                    self.assertLessEqual(gw1_spend + dec.bank_tenths_after, rules.INITIAL_BUDGET_TENTHS)
                    self.assertEqual(gw1_spend + dec.bank_tenths_after, rules.INITIAL_BUDGET_TENTHS)

                # Valid 11-player XI formation
                self.assertTrue(rules.is_valid_xi_formation([pos_map[p] for p in dec.xi_ids]))

    def test_no_leakage_shuffling_actuals_does_not_change_decisions(self) -> None:
        base_df = _make_synthetic_season(n_gws=5, include_dgw_gw=3, include_bgw_gw=4, seed=42)
        base_dataset = SeasonDataset(base_df)
        base_agent = OptimizingAgent("ModelAgent", score_source="expected_points_total")
        base_res = run_season_simulation(base_dataset, base_agent)

        # Shuffle actual total_points AND actual minutes within every GW drastically!
        rng = np.random.default_rng(999)
        shuffled_df = base_df.copy()
        for gw in shuffled_df["gameweek"].unique():
            mask = shuffled_df["gameweek"] == gw
            shuffled_df.loc[mask, "total_points"] = rng.permutation(
                shuffled_df.loc[mask, "total_points"].to_numpy()
            ) + 50.0  # Also shift actuals by +50!
            shuffled_df.loc[mask, "minutes"] = rng.permutation(
                shuffled_df.loc[mask, "minutes"].to_numpy()
            )

        shuf_dataset = SeasonDataset(shuffled_df)
        shuf_agent = OptimizingAgent("ModelAgent", score_source="expected_points_total")
        shuf_res = run_season_simulation(shuf_dataset, shuf_agent)

        # Every single pre-deadline decision across ALL GWs must be 100% IDENTICAL!
        self.assertEqual(len(base_res.decisions), len(shuf_res.decisions))
        for d_base, d_shuf in zip(base_res.decisions, shuf_res.decisions):
            self.assertEqual(d_base, d_shuf)

        # Structural guard rejects any decision_df with actual columns or wrong GW
        ddf = base_dataset.build_decision_df(gw=2, score_source="expected_points_total")
        assert_no_actual_columns(ddf, expected_gw=2)

        leaked_df = ddf.copy()
        leaked_df["total_points"] = 5.0
        with self.assertRaises(AssertionError):
            assert_no_actual_columns(leaked_df, expected_gw=2)

        future_df = ddf.copy()
        future_df.loc[0, "gameweek"] = 3
        with self.assertRaises(AssertionError):
            assert_no_actual_columns(future_df, expected_gw=2)

    def test_double_and_blank_gameweek_handling(self) -> None:
        # 1. Double gameweek: player with 2 rows in GW1 sums expected points, actual points, and minutes.
        raw_df = _make_synthetic_season(n_gws=3, include_dgw_gw=2, include_bgw_gw=3, seed=55)
        dgw_player = raw_df[(raw_df["gameweek"] == 2) & (raw_df["team"] == "Club_2")]["player_key"].iloc[0]
        raw_rows = raw_df[(raw_df["gameweek"] == 2) & (raw_df["player_key"] == dgw_player)]
        self.assertEqual(len(raw_rows), 2)

        dataset = SeasonDataset(raw_df)
        ddf_gw2 = dataset.build_decision_df(gw=2, score_source="expected_points_total")
        row_gw2 = ddf_gw2[ddf_gw2["player_key"] == dgw_player].iloc[0]
        self.assertEqual(int(row_gw2["n_fixtures"]), 2)
        self.assertAlmostEqual(float(row_gw2["score"]), float(raw_rows["expected_points_total"].sum()), places=6)

        pts_map, mins_map = dataset.get_reveal_maps(gw=2)
        self.assertAlmostEqual(pts_map[dgw_player], float(raw_rows["total_points"].sum()), places=6)
        self.assertEqual(mins_map[dgw_player], int(raw_rows["minutes"].sum()))

        # 2. Blank gameweek: owned player with no row in GW3 -> playable=False, score=0,
        #    cannot be selected in XI (even when playable teammates have negative scores!),
        #    and counts as 0 minutes (not played) for autosubs.
        squad_rows = [
            {"player_key": "gk1", "position": "GK", "score": 3.0, "playable": True},
            {"player_key": "gk2", "position": "GK", "score": 0.0, "playable": False},  # Blank GK
            {"player_key": "d1", "position": "DEF", "score": 2.0, "playable": True},
            {"player_key": "d2", "position": "DEF", "score": 2.0, "playable": True},
            {"player_key": "d3", "position": "DEF", "score": 2.0, "playable": True},
            {"player_key": "d4", "position": "DEF", "score": -1.0, "playable": True},  # Playable negative!
            {"player_key": "d5", "position": "DEF", "score": 0.0, "playable": False},  # Blank DEF
            {"player_key": "m1", "position": "MID", "score": 5.0, "playable": True},
            {"player_key": "m2", "position": "MID", "score": 4.0, "playable": True},
            {"player_key": "m3", "position": "MID", "score": 3.0, "playable": True},
            {"player_key": "m4", "position": "MID", "score": -0.5, "playable": True},  # Playable negative!
            {"player_key": "m5", "position": "MID", "score": 0.0, "playable": False},  # Blank MID
            {"player_key": "f1", "position": "FWD", "score": 6.0, "playable": True},
            {"player_key": "f2", "position": "FWD", "score": 3.0, "playable": True},
            {"player_key": "f3", "position": "FWD", "score": 0.0, "playable": False},  # Blank FWD
        ]
        squad_df = pd.DataFrame(squad_rows)
        xi_ids, bench_gk, bench_out, cap, vc, _ = select_starting_xi(squad_df)

        # None of the 4 blank players may be in the XI!
        blank_set = {"gk2", "d5", "m5", "f3"}
        self.assertTrue(blank_set.isdisjoint(set(xi_ids)))
        self.assertEqual(bench_gk, "gk2")
        self.assertEqual(set(bench_out), {"d5", "m5", "f3"})
        self.assertEqual(cap, "f1")
        self.assertEqual(vc, "m1")

        # Blank player in reveal maps defaults to 0 points and 0 minutes (counts as not played for autosubs)
        bgw_player = raw_df[(raw_df["gameweek"] == 1) & (raw_df["team"] == "Club_1")]["player_key"].iloc[0]
        pts_gw3, mins_gw3 = dataset.get_reveal_maps(gw=3)
        self.assertEqual(pts_gw3.get(bgw_player, 0.0), 0.0)
        self.assertEqual(mins_gw3.get(bgw_player, 0), 0)

        # If a blank player were forced into XI (e.g. missing from actual_minutes), autosub replaces them
        pos_map = dict(zip(squad_df["player_key"], squad_df["position"]))
        forced_xi = ["gk1", "d1", "d2", "d3", "m1", "m2", "m3", "m4", "f1", "f2", "f3"]  # f3 is blank
        actual_mins = {p: 90 for p in pos_map if p != "f3"}  # f3 omitted -> 0 min
        final_xi, subs_in, subs_out = rules.apply_autosubs(
            xi_ids=forced_xi,
            bench_gk_id="gk2",
            bench_outfield_ids=["d4", "d5", "m5"],
            positions_by_id=pos_map,
            actual_minutes=actual_mins,
        )
        self.assertEqual(subs_out, ("f3",))
        self.assertEqual(subs_in, ("d4",))
        self.assertNotIn("f3", final_xi)

    def test_transfer_milp_uses_selling_price_and_hit_thresholds(self) -> None:
        # Build a controlled 2-GW dataset where 15 owned players cost exactly 1000 (£100.0m, bank=0),
        # and all same-position players have identical prices so no cash can be freed via downgrades.
        # At GW2, owned striker f1 rises from 100 -> 104 (selling price = 102, NOT 104!).
        # Two replacement strikers exist:
        #   - f_cheap (price 102, score 12.0): affordable via selling price (102 <= 102)
        #   - f_too_expensive (price 103, score 40.0): ONLY affordable if market price 104 were wrongly used!
        # Plus m_hit_star (price 60, same as all MIDs, score 14.0): justifies a 2nd paid (-4) transfer!
        base_roster = [
            ("gk1", "GK", "C1", 50), ("gk2", "GK", "C2", 50),
            ("d1", "DEF", "C1", 60), ("d2", "DEF", "C2", 60), ("d3", "DEF", "C3", 60),
            ("d4", "DEF", "C4", 60), ("d5", "DEF", "C5", 60),
            ("m1", "MID", "C3", 60), ("m2", "MID", "C4", 60), ("m3", "MID", "C5", 60),
            ("m4", "MID", "C6", 60), ("m5", "MID", "C6", 60),
            ("f1", "FWD", "C7", 100), ("f2", "FWD", "C7", 100), ("f3", "FWD", "C8", 100),
        ]
        # Sum of base_roster prices = 2*50 + 5*60 + 5*60 + 3*100 = 100 + 300 + 300 + 300 = 1000!
        self.assertEqual(sum(p[3] for p in base_roster), 1000)

        rows = []
        for gw in (1, 2):
            for pk, pos, club, pr in base_roster:
                val = 104 if (gw == 2 and pk == "f1") else pr
                ep = 5.0 if gw == 1 else (1.0 if pk == "f1" else 5.0)
                rows.append(
                    {
                        "gameweek": gw, "player_key": pk, "player_name": pk, "position": pos,
                        "team": club, "value": val, "expected_points_total": ep,
                        "last5_pred": ep, "total_points": ep, "minutes": 90,
                    }
                )
            # Extra candidates unavailable at GW1 (very low score), high score at GW2
            for pk, pos, club, pr, ep2 in [
                ("f_cheap", "FWD", "C8", 102, 12.0),
                ("f_too_expensive", "FWD", "C8", 103, 40.0),
                ("m_hit_star", "MID", "C8", 60, 14.0),  # Same price as MIDs, +9.0 gain -> justifies -4 hit!
            ]:
                rows.append(
                    {
                        "gameweek": gw, "player_key": pk, "player_name": pk, "position": pos,
                        "team": club, "value": pr, "expected_points_total": 0.1 if gw == 1 else ep2,
                        "last5_pred": 0.1 if gw == 1 else ep2, "total_points": 5.0, "minutes": 90,
                    }
                )

        ds = SeasonDataset(pd.DataFrame(rows))
        agent = OptimizingAgent("ModelAgent", score_source="expected_points_total")
        res = run_season_simulation(ds, agent)

        dec_gw2 = res.decisions[1]
        # Must NOT have bought f_too_expensive (price 103 > selling price 102)
        self.assertNotIn("f_too_expensive", dec_gw2.squad_ids)
        # Should buy BOTH f_cheap (free transfer) AND m_hit_star (paid -4 hit, huge gain >> 4.5)
        self.assertIn("f_cheap", dec_gw2.transfers_in)
        self.assertIn("m_hit_star", dec_gw2.transfers_in)
        self.assertEqual(len(dec_gw2.transfers_in), 2)
        self.assertEqual(dec_gw2.hit_points, 4)
        self.assertEqual(dec_gw2.bank_tenths_after, 0)

    def test_pareto_pruning_matches_unpruned_milp_objective(self) -> None:
        """Regression test: Pareto pruning must yield exact same MILP objective (tol 1e-9) on 5 random GWs."""
        repo_root = Path(__file__).resolve().parents[1]
        dataset, _ = inspect_and_load_season(repo_root, season="2025-26", verbose=False)

        rng = np.random.default_rng(42)
        sampled_gws = sorted(int(g) for g in rng.choice(dataset.gameweeks, size=5, replace=False))

        def _exact_gw1_objective(ddf: pd.DataFrame, squad_ids: tuple[str, ...]) -> float:
            sub = ddf[ddf["player_key"].isin(squad_ids)]
            by_pos = {p: [] for p in rules.POSITION_ORDER}
            for row in sub.to_dict("records"):
                sc = float(row["score"]) if bool(row["playable"]) else 0.0
                by_pos[row["position"]].append((bool(row["playable"]), sc))
            for p in rules.POSITION_ORDER:
                by_pos[p].sort(reverse=True)
            gk_xi = by_pos["GK"][0][1]
            gk_bench = by_pos["GK"][1][1]
            best = -np.inf
            for d, m, f in rules.VALID_OUTFIELD_FORMATIONS:
                xi_sum = gk_xi + sum(x[1] for x in by_pos["DEF"][:d] + by_pos["MID"][:m] + by_pos["FWD"][:f])
                bench_sum = gk_bench + sum(x[1] for x in by_pos["DEF"][d:] + by_pos["MID"][m:] + by_pos["FWD"][f:])
                best = max(best, xi_sum + rules.BENCH_OBJECTIVE_WEIGHT * bench_sum)
            return float(best)

        # Build a valid baseline squad once (GW1) to also test transfer MILPs on the 5 sampled GWs.
        ddf_gw1 = dataset.build_decision_df(1, score_source="expected_points_total")
        base_squad, _, _, _, _, _, _, base_bank = solve_initial_squad_milp(ddf_gw1)
        val_gw1 = dict(zip(ddf_gw1["player_key"], ddf_gw1["value"].astype(int)))
        base_purchase = {p: val_gw1[p] for p in base_squad}
        base_meta = {
            row["player_key"]: {
                "player_name": row["player_name"],
                "position": row["position"],
                "team": row["team"],
                "value": int(row["value"]),
            }
            for row in ddf_gw1[ddf_gw1["player_key"].isin(base_squad)].to_dict("records")
        }

        for gw in sampled_gws:
            ddf = dataset.build_decision_df(
                gw=gw,
                score_source="expected_points_total",
                owned_ids=base_squad,
                last_known_meta=base_meta,
            )

            # 1. Initial-squad MILP objective with vs without Pareto pruning
            sq_pruned, *_ = solve_initial_squad_milp(ddf, use_pruning=True, mip_rel_gap=0.0)
            sq_full, *_ = solve_initial_squad_milp(ddf, use_pruning=False, mip_rel_gap=0.0)
            obj_pruned = _exact_gw1_objective(ddf, sq_pruned)
            obj_full = _exact_gw1_objective(ddf, sq_full)
            self.assertAlmostEqual(
                obj_pruned,
                obj_full,
                delta=1e-9,
                msg=f"GW{gw} initial MILP mismatch: pruned={obj_pruned} vs full={obj_full}",
            )

            # 2. Transfer MILP (k=1 and k=2) objective with vs without Pareto pruning
            for k in (1, 2):
                p_pruned = solve_transfer_plan_milp(
                    ddf, base_squad, base_purchase, base_bank, 1, k,
                    use_pruning=True, mip_rel_gap=0.0,
                )
                p_full = solve_transfer_plan_milp(
                    ddf, base_squad, base_purchase, base_bank, 1, k,
                    use_pruning=False, mip_rel_gap=0.0,
                )
                self.assertIsNotNone(p_pruned)
                self.assertIsNotNone(p_full)
                assert p_pruned is not None and p_full is not None
                self.assertAlmostEqual(
                    p_pruned.expected_xi_points,
                    p_full.expected_xi_points,
                    delta=1e-9,
                    msg=f"GW{gw} k={k} transfer MILP mismatch: pruned={p_pruned.expected_xi_points} vs full={p_full.expected_xi_points}",
                )


if __name__ == "__main__":
    unittest.main()
