"""Unit and regression tests for Stage 7a-3 captain selection rules (R0–R3)."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from src.simulate import (
    CAPTAIN_RULES,
    OptimizingAgent,
    choose_captain_and_vice,
    inspect_and_load_season,
    run_season_simulation,
)


def _make_sample_gw_and_xi() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a synthetic GW player pool and 11-player XI covering R0/R1/R2/R3 distinctions."""
    # Pool of 25 players (5 per position? 5 GK, 8 DEF, 7 MID, 5 FWD) so 80th percentile is clean.
    rows = [
        # GK (values: 40, 42, 45, 48, 55 -> p80 = 49.4 -> only value >= 50 qualifies)
        {"player_key": "gk1", "position": "GK", "value": 45, "score": 4.0, "last5_pred": 3.0, "playable": True},
        {"player_key": "gk2", "position": "GK", "value": 55, "score": 3.5, "last5_pred": 2.5, "playable": True},
        {"player_key": "gk3", "position": "GK", "value": 40, "score": 1.0, "last5_pred": 1.0, "playable": True},
        {"player_key": "gk4", "position": "GK", "value": 42, "score": 1.5, "last5_pred": 1.5, "playable": True},
        {"player_key": "gk5", "position": "GK", "value": 48, "score": 2.0, "last5_pred": 2.0, "playable": True},
        # DEF (values: 40, 42, 45, 48, 50, 55, 65 -> p80 = 54.0 -> 55, 65 qualify)
        {"player_key": "d1", "position": "DEF", "value": 45, "score": 4.2, "last5_pred": 4.0, "playable": True},
        {"player_key": "d2", "position": "DEF", "value": 48, "score": 4.1, "last5_pred": 3.5, "playable": True},
        {"player_key": "d3", "position": "DEF", "value": 55, "score": 3.8, "last5_pred": 3.8, "playable": True},
        {"player_key": "d4", "position": "DEF", "value": 65, "score": 3.0, "last5_pred": 2.0, "playable": True},
        {"player_key": "d5", "position": "DEF", "value": 40, "score": 1.0, "last5_pred": 1.0, "playable": True},
        {"player_key": "d6", "position": "DEF", "value": 42, "score": 1.2, "last5_pred": 1.1, "playable": True},
        {"player_key": "d7", "position": "DEF", "value": 50, "score": 2.0, "last5_pred": 2.0, "playable": True},
        # MID (values: 45, 50, 55, 60, 65, 100, 125 -> p80 = 93.0 -> 100, 125 qualify)
        # m_cheap_ep: highest model EP (7.5), low last5 (2.0), cheap (55) -> R0 winner!
        {"player_key": "m_cheap_ep", "position": "MID", "value": 55, "score": 7.5, "last5_pred": 2.0, "playable": True},
        # m_hot_l5: highest last5 (11.0), moderate model EP (4.5), cheap (60) -> R1 winner!
        {"player_key": "m_hot_l5", "position": "MID", "value": 60, "score": 4.5, "last5_pred": 11.0, "playable": True},
        # m_balanced: #2 model EP (7.0) AND #2 last5 (9.5), premium (125) -> R2 winner AND R3 winner!
        {"player_key": "m_balanced", "position": "MID", "value": 125, "score": 7.0, "last5_pred": 9.5, "playable": True},
        # m_prem2: premium (100), EP 5.8 -> R3 vice!
        {"player_key": "m_prem2", "position": "MID", "value": 100, "score": 5.8, "last5_pred": 5.0, "playable": True},
        {"player_key": "m5", "position": "MID", "value": 45, "score": 1.0, "last5_pred": 1.0, "playable": True},
        {"player_key": "m6", "position": "MID", "value": 50, "score": 1.5, "last5_pred": 1.5, "playable": True},
        {"player_key": "m7", "position": "MID", "value": 65, "score": 2.0, "last5_pred": 2.0, "playable": True},
        # FWD (values: 45, 50, 55, 60, 110 -> p80 = 70.0 -> 110 qualifies)
        {"player_key": "f1", "position": "FWD", "value": 60, "score": 5.2, "last5_pred": 6.0, "playable": True},
        {"player_key": "f2", "position": "FWD", "value": 55, "score": 4.8, "last5_pred": 5.5, "playable": True},
        {"player_key": "f3", "position": "FWD", "value": 45, "score": 1.0, "last5_pred": 1.0, "playable": True},
        {"player_key": "f4", "position": "FWD", "value": 50, "score": 1.5, "last5_pred": 1.5, "playable": True},
        {"player_key": "f5", "position": "FWD", "value": 110, "score": 3.0, "last5_pred": 3.0, "playable": True},
    ]
    decision_df = pd.DataFrame(rows)
    xi_keys = [
        "gk1",
        "d1", "d2", "d3", "d4",
        "m_cheap_ep", "m_hot_l5", "m_balanced", "m_prem2",
        "f1", "f2",
    ]
    xi_df = decision_df[decision_df["player_key"].isin(xi_keys)].copy().reset_index(drop=True)
    return decision_df, xi_df


class TestCaptainRules(unittest.TestCase):
    def test_all_rules_pick_from_xi_and_distinct_vice(self) -> None:
        decision_df, xi_df = _make_sample_gw_and_xi()
        xi_set = set(xi_df["player_key"])

        for rule in CAPTAIN_RULES:
            cap, vc = choose_captain_and_vice(xi_df, decision_df, captain_rule=rule)
            self.assertIn(cap, xi_set, f"{rule}: captain not in XI")
            self.assertIn(vc, xi_set, f"{rule}: vice-captain not in XI")
            self.assertNotEqual(cap, vc, f"{rule}: vice-captain must differ from captain")

        # Verify exact intended selections on the constructed case:
        # R0 -> highest model EP: m_cheap_ep (7.5), vice m_balanced (7.0)
        self.assertEqual(choose_captain_and_vice(xi_df, decision_df, "R0"), ("m_cheap_ep", "m_balanced"))
        # R1 -> highest last5_pred: m_hot_l5 (11.0), vice m_balanced (9.5)
        self.assertEqual(choose_captain_and_vice(xi_df, decision_df, "R1"), ("m_hot_l5", "m_balanced"))
        # R2 -> highest avg rank: m_balanced (EP rank 10, L5 rank 10 -> avg 10.0)
        cap_r2, vc_r2 = choose_captain_and_vice(xi_df, decision_df, "R2")
        self.assertEqual(cap_r2, "m_balanced")
        self.assertIn(vc_r2, xi_set - {cap_r2})
        # R3 -> top 20% price within position: qualifying in XI are d3(3.8), d4(3.0), m_balanced(7.0), m_prem2(5.8)
        self.assertEqual(choose_captain_and_vice(xi_df, decision_df, "R3"), ("m_balanced", "m_prem2"))

    def test_r2_tiebreak_uses_expected_points_total(self) -> None:
        # Construct exact avg-rank tie between player A (EP rank 2, L5 rank 1 -> avg 1.5, EP=10.0)
        # and player B (EP rank 1, L5 rank 2 -> avg 1.5, EP=4.0). Tie must break to A!
        df = pd.DataFrame(
            [
                {"player_key": "a", "position": "MID", "value": 80, "score": 10.0, "last5_pred": 2.0, "playable": True},
                {"player_key": "b", "position": "MID", "value": 80, "score": 4.0, "last5_pred": 9.0, "playable": True},
            ]
        )
        cap, vc = choose_captain_and_vice(df, df, captain_rule="R2")
        self.assertEqual((cap, vc), ("a", "b"))

    def test_r3_fallbacks_when_zero_or_one_qualifies(self) -> None:
        decision_df, xi_df = _make_sample_gw_and_xi()
        # Case A: 0 XI players qualify (set all XI prices to cheap 40 while pool keeps expensive players)
        cheap_xi = xi_df.copy()
        cheap_xi["value"] = 40
        cap_zero, vc_zero = choose_captain_and_vice(cheap_xi, decision_df, captain_rule="R3")
        cap_r0, vc_r0 = choose_captain_and_vice(cheap_xi, decision_df, captain_rule="R0")
        self.assertEqual((cap_zero, vc_zero), (cap_r0, vc_r0))

        # Case B: Exactly 1 XI player qualifies (only d4 has value=65 >= 54.0, all others set to 40)
        one_qual_xi = cheap_xi.copy()
        one_qual_xi.loc[one_qual_xi["player_key"] == "d4", "value"] = 65
        cap_one, vc_one = choose_captain_and_vice(one_qual_xi, decision_df, captain_rule="R3")
        self.assertEqual(cap_one, "d4")
        # Vice falls back to R0 top remaining XI player (m_cheap_ep)
        self.assertEqual(vc_one, "m_cheap_ep")
        self.assertNotEqual(cap_one, vc_one)

    def test_r0_reproduces_2025_26_model_agent_exactly(self) -> None:
        """Regression test: ModelAgent with captain_rule='R0' must reproduce 2025-26 total = 1940.0."""
        repo_root = Path(__file__).resolve().parents[1]
        dataset, _ = inspect_and_load_season(repo_root, season="2025-26", verbose=False)
        res_r0 = run_season_simulation(
            dataset,
            OptimizingAgent("ModelAgent", score_source="expected_points_total", captain_rule="R0"),
        )
        self.assertAlmostEqual(res_r0.summary_dict()["total_points"], 1940.0, places=6)

        # Also verify R1 produces identical squad, XI, and transfers in every GW
        res_r1 = run_season_simulation(
            dataset,
            OptimizingAgent("ModelAgent(R1)", score_source="expected_points_total", captain_rule="R1"),
        )
        for d0, d1 in zip(res_r0.decisions, res_r1.decisions):
            self.assertEqual(d0.squad_ids, d1.squad_ids)
            self.assertEqual(d0.xi_ids, d1.xi_ids)
            self.assertEqual(d0.transfers_in, d1.transfers_in)
            self.assertEqual(d0.transfers_out, d1.transfers_out)
            self.assertIn(d1.captain_id, set(d1.xi_ids))
            self.assertIn(d1.vice_captain_id, set(d1.xi_ids))
            self.assertNotEqual(d1.captain_id, d1.vice_captain_id)


if __name__ == "__main__":
    unittest.main()
