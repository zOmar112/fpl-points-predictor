"""Offline unit tests for live prediction pipeline (src/predict.py) with small mocks and zero network."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.features import build_features, get_feature_columns
from src.predict import (
    LIVE_SEASON,
    _availability_factor,
    _build_live_season_rows,
    find_next_gameweek,
    predict_next_gameweek_ml,
)


def _forbid_network(*args, **kwargs):
    raise AssertionError(f"Network call attempted during offline test: args={args}, kwargs={kwargs}")


def _write_mock_live_env(
    root: Path,
    *,
    p1_chance: int | None = 100,
    p1_status: str = "a",
    team1_dgw: bool = False,
) -> tuple[dict, list[dict]]:
    """Create a tiny self-contained historical CSV + cached 2026-27 FPL API JSON environment."""
    # 1. Tiny historical season CSV (2025-26, 4 players across 3 teams, 6 GWs) so ML models can fit cleanly.
    raw_dir = root / "data" / "raw" / "2025-26"
    raw_dir.mkdir(parents=True, exist_ok=True)
    hist_rows = []
    players_spec = [
        (1, "Alpha", "One", "Alpha", 1, "MID", "TeamA", 80),
        (2, "Beta", "Two", "Beta", 2, "FWD", "TeamB", 75),
        (3, "Gamma", "Three", "Gamma", 3, "DEF", "TeamC", 50),
        (4, "Delta", "Four", "Delta", 4, "GK", "TeamB", 45),
    ]
    for gw in range(1, 7):
        kickoff = f"2025-09-{gw:02d}T14:00:00Z"
        for pid, fn, sn, wn, team_id, pos, team_name, val in players_spec:
            # Mix 0, 30, and 90 minute appearances so all 3 minutes classes exist in training data.
            mins = 0 if (gw == 1 and pid == 3) else (30 if (gw == 2 and pid == 2) else 90)
            goals = 1 if (mins == 90 and pos in ("MID", "FWD") and gw % 2 == 0) else 0
            assists = 1 if (mins == 90 and pos == "MID" and gw % 3 == 0) else 0
            cs = 1 if (mins >= 60 and pos in ("GK", "DEF") and gw % 2 == 1) else 0
            dc = 12 if (mins == 90 and pos in ("DEF", "MID") and gw % 2 == 0) else 4
            pts = (2 if mins >= 60 else (1 if mins > 0 else 0)) + goals * 5 + assists * 3 + cs * 4
            hist_rows.append(
                {
                    "name": f"{fn} {sn}",
                    "position": pos,
                    "team": team_name,
                    "element": pid,
                    "fixture": gw * 10 + team_id,
                    "opponent_team": "TeamB" if team_name != "TeamB" else "TeamA",
                    "was_home": bool(gw % 2),
                    "kickoff_time": kickoff,
                    "GW": gw,
                    "round": gw,
                    "minutes": mins,
                    "starts": 1 if mins >= 60 else 0,
                    "goals_scored": goals,
                    "assists": assists,
                    "clean_sheets": cs,
                    "goals_conceded": 0 if cs else 1,
                    "defensive_contribution": dc,
                    "total_points": pts,
                    "value": val,
                }
            )
    pd.DataFrame(hist_rows).to_csv(raw_dir / "merged_gw.csv", index=False)

    # 2. Cached 2026-27 bootstrap_static, fixtures (GW1 finished, GW2 target, GW3 future), and event_1_live.json.
    cache_dir = root / "data" / "live_cache" / LIVE_SEASON
    cache_dir.mkdir(parents=True, exist_ok=True)

    bootstrap = {
        "teams": [
            {"id": 1, "name": "TeamA"},
            {"id": 2, "name": "TeamB"},
            {"id": 3, "name": "TeamC"},
            {"id": 4, "name": "TeamD"},
        ],
        "elements": [
            {
                "id": 1,
                "first_name": "Alpha",
                "second_name": "One",
                "web_name": "Alpha",
                "element_type": 3,  # MID
                "team": 1,
                "now_cost": 80,
                "status": p1_status,
                "chance_of_playing_next_round": p1_chance,
            },
            {
                "id": 2,
                "first_name": "Beta",
                "second_name": "Two",
                "web_name": "Beta",
                "element_type": 4,  # FWD
                "team": 2,
                "now_cost": 75,
                "status": "a",
                "chance_of_playing_next_round": 100,
            },
            {
                "id": 3,
                "first_name": "Gamma",
                "second_name": "Three",
                "web_name": "Gamma",
                "element_type": 2,  # DEF (TeamC -> BLANK in GW2!)
                "team": 3,
                "now_cost": 50,
                "status": "a",
                "chance_of_playing_next_round": 100,
            },
            {
                "id": 4,
                "first_name": "Delta",
                "second_name": "Four",
                "web_name": "Delta",
                "element_type": 1,  # GK
                "team": 2,
                "now_cost": 45,
                "status": "a",
                "chance_of_playing_next_round": 100,
            },
        ],
    }

    fixtures = [
        # GW 1: finished matches
        {"id": 101, "event": 1, "finished": True, "team_h": 1, "team_a": 2, "kickoff_time": "2026-08-15T14:00:00Z"},
        {"id": 102, "event": 1, "finished": True, "team_h": 3, "team_a": 4, "kickoff_time": "2026-08-15T14:00:00Z"},
        # GW 2: target unfinished gameweek (TeamA vs TeamB; TeamC has NO fixture!)
        {"id": 201, "event": 2, "finished": False, "team_h": 1, "team_a": 2, "kickoff_time": "2026-08-22T14:00:00Z"},
        # GW 3: future unfinished gameweek (must NOT be used for GW 2!)
        {"id": 301, "event": 3, "finished": False, "team_h": 1, "team_a": 3, "kickoff_time": "2026-08-29T14:00:00Z"},
    ]
    if team1_dgw:
        # Second GW 2 fixture for TeamA (vs TeamD) -> TeamA has a Double Gameweek in GW2!
        fixtures.append(
            {"id": 202, "event": 2, "finished": False, "team_h": 4, "team_a": 1, "kickoff_time": "2026-08-25T19:00:00Z"}
        )

    event_1_live = {
        "elements": [
            {
                "id": 1,
                "stats": {"minutes": 90, "total_points": 9, "goals_scored": 1, "assists": 0, "goals_conceded": 1, "starts": 1, "clean_sheets": 0, "defensive_contribution": 12},
                "explain": [{"fixture": 101}],
            },
            {
                "id": 2,
                "stats": {"minutes": 90, "total_points": 6, "goals_scored": 1, "assists": 0, "goals_conceded": 1, "starts": 1, "clean_sheets": 0, "defensive_contribution": 5},
                "explain": [{"fixture": 101}],
            },
            {
                "id": 3,
                "stats": {"minutes": 90, "total_points": 6, "goals_scored": 0, "assists": 0, "goals_conceded": 0, "starts": 1, "clean_sheets": 1, "defensive_contribution": 11},
                "explain": [{"fixture": 102}],
            },
            {
                "id": 4,
                "stats": {"minutes": 90, "total_points": 3, "goals_scored": 0, "assists": 0, "goals_conceded": 1, "starts": 1, "clean_sheets": 0, "defensive_contribution": 0},
                "explain": [{"fixture": 101}],
            },
        ]
    }

    (cache_dir / "bootstrap_static.json").write_text(json.dumps(bootstrap), encoding="utf-8")
    (cache_dir / "fixtures.json").write_text(json.dumps(fixtures), encoding="utf-8")
    (cache_dir / "event_1_live.json").write_text(json.dumps(event_1_live), encoding="utf-8")
    return bootstrap, fixtures


class TestLivePredictionHardening(unittest.TestCase):
    def test_target_gw_features_invariant_to_shuffling_target_outcomes(self) -> None:
        """Shuffling outcome columns of the target GW must not change any target-GW features."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap, fixtures = _write_mock_live_env(root)
            cache_dir = root / "data" / "live_cache" / LIVE_SEASON
            next_gw = find_next_gameweek(fixtures)
            self.assertEqual(next_gw, 2)

            with patch("requests.Session.get", side_effect=_forbid_network):
                import requests

                live_hist, _, upcoming_df = _build_live_season_rows(
                    bootstrap, fixtures, next_gw, cache_dir, requests.Session(), aliases={}
                )

            common_cols = [
                "season", "gameweek", "date", "player_key", "player_id", "player_name",
                "position", "team", "opponent", "was_home", "minutes", "total_points",
                "goals_scored", "assists", "goals_conceded", "starts",
            ]
            combined = pd.concat([live_hist[common_cols], upcoming_df[common_cols]], ignore_index=True)
            base_feat = build_features(combined)
            feat_cols = get_feature_columns(base_feat)

            # Mutate & shuffle all outcome columns ONLY on the target gameweek rows.
            perturbed = combined.copy()
            target_mask = perturbed["gameweek"] == next_gw
            rng = np.random.default_rng(7)
            for col in ("minutes", "total_points", "goals_scored", "assists", "goals_conceded", "starts"):
                vals = rng.integers(5, 95, size=int(target_mask.sum()))
                perturbed.loc[target_mask, col] = rng.permutation(vals)

            pert_feat = build_features(perturbed)
            pd.testing.assert_frame_equal(
                base_feat[base_feat["gameweek"] == next_gw][feat_cols].reset_index(drop=True),
                pert_feat[pert_feat["gameweek"] == next_gw][feat_cols].reset_index(drop=True),
            )

    def test_target_gw_uses_only_finished_matches_and_excludes_blank_teams(self) -> None:
        """Target GW uses strictly finished matches (< next_gw) and excludes teams with no fixture."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap, fixtures = _write_mock_live_env(root, team1_dgw=False)
            cache_dir = root / "data" / "live_cache" / LIVE_SEASON
            next_gw = find_next_gameweek(fixtures)
            self.assertEqual(next_gw, 2)

            # Notably event_2_live.json and event_3_live.json do NOT exist; any attempt to read/fetch
            # unfinished GW2 or GW3 outcomes will fail because network is forbidden!
            with patch("requests.Session.get", side_effect=_forbid_network):
                import requests

                live_hist, _, upcoming_df = _build_live_season_rows(
                    bootstrap, fixtures, next_gw, cache_dir, requests.Session(), aliases={}
                )
                gw_pred, preds_df = predict_next_gameweek_ml(root, top_n=0, force_refresh=False)

            self.assertEqual(gw_pred, 2)
            # Finished history strictly < next_gw
            self.assertTrue((live_hist["gameweek"] < next_gw).all())
            # Upcoming rows strictly == next_gw (GW3 future fixture excluded)
            self.assertEqual(sorted(upcoming_df["gameweek"].unique().tolist()), [2])
            # TeamC has no fixture in GW2 -> Gamma must be excluded from both upcoming_df and predictions
            self.assertNotIn("TeamC", set(upcoming_df["team"]))
            self.assertNotIn("Gamma", set(preds_df["web_name"]))
            self.assertSetEqual(set(preds_df["web_name"]), {"Alpha", "Beta", "Delta"})

    def test_double_gameweek_fixtures_are_summed(self) -> None:
        """A player with two fixtures in the target GW gets one aggregated row summing both fixtures."""
        with tempfile.TemporaryDirectory() as tmp_sgw, tempfile.TemporaryDirectory() as tmp_dgw:
            root_sgw = Path(tmp_sgw)
            root_dgw = Path(tmp_dgw)
            _write_mock_live_env(root_sgw, team1_dgw=False)
            bootstrap_dgw, fixtures_dgw = _write_mock_live_env(root_dgw, team1_dgw=True)

            with patch("requests.Session.get", side_effect=_forbid_network):
                import requests

                cache_dgw = root_dgw / "data" / "live_cache" / LIVE_SEASON
                _, _, upcoming_dgw = _build_live_season_rows(
                    bootstrap_dgw, fixtures_dgw, 2, cache_dgw, requests.Session(), aliases={}
                )
                _, preds_sgw = predict_next_gameweek_ml(root_sgw, top_n=0, force_refresh=False)
                _, preds_dgw = predict_next_gameweek_ml(root_dgw, top_n=0, force_refresh=False)

            # Alpha (TeamA) has 2 raw upcoming rows in DGW, aggregated to 1 prediction row with 2 fixtures
            self.assertEqual(int((upcoming_dgw["web_name"] == "Alpha").sum()), 2)
            alpha_dgw_rows = preds_dgw[preds_dgw["web_name"] == "Alpha"]
            self.assertEqual(len(alpha_dgw_rows), 1)
            alpha_dgw = alpha_dgw_rows.iloc[0]
            alpha_sgw = preds_sgw[preds_sgw["web_name"] == "Alpha"].iloc[0]

            # Both fixtures listed in label and summed expected minutes/points exceed single fixture
            self.assertEqual(len(str(alpha_dgw["fixtures"]).split(", ")), 2)
            self.assertGreater(float(alpha_dgw["expected_minutes"]), float(alpha_sgw["expected_minutes"]))
            self.assertGreater(float(alpha_dgw["expected_points"]), float(alpha_sgw["expected_points"]))
            self.assertAlmostEqual(
                float(alpha_dgw["expected_points"]),
                float(alpha_dgw["expected_points_core"]) + float(alpha_dgw["ep_other_points"]),
                places=9,
            )

    def test_availability_scaling_never_raises_expected_minutes(self) -> None:
        """Availability scaling stays in [0, 1] and never raises expected minutes above unscaled."""
        # Unit checks on _availability_factor across statuses & out-of-range chances
        cases = [
            {"chance_of_playing_next_round": 100, "status": "a"},
            {"chance_of_playing_next_round": 75, "status": "d"},
            {"chance_of_playing_next_round": 50, "status": "d"},
            {"chance_of_playing_next_round": 25, "status": "d"},
            {"chance_of_playing_next_round": 0, "status": "i"},
            {"chance_of_playing_next_round": 150, "status": "a"},
            {"chance_of_playing_next_round": -10, "status": "i"},
            {"chance_of_playing_next_round": None, "status": "a"},
            {"chance_of_playing_next_round": None, "status": "d"},
            {"chance_of_playing_next_round": None, "status": "i"},
            {"chance_of_playing_next_round": None, "status": "s"},
        ]
        for p in cases:
            f = _availability_factor(p)
            self.assertGreaterEqual(f, 0.0)
            self.assertLessEqual(f, 1.0)

        # End-to-end check: compare unscaled (100%, 'a') against scaled (75%, 50%, 0%, injured)
        with tempfile.TemporaryDirectory() as tmp_base:
            root_base = Path(tmp_base)
            _write_mock_live_env(root_base, p1_chance=100, p1_status="a")
            with patch("requests.Session.get", side_effect=_forbid_network):
                _, preds_full = predict_next_gameweek_ml(root_base, top_n=0, force_refresh=False)
            unscaled_min = float(preds_full[preds_full["web_name"] == "Alpha"]["expected_minutes"].iloc[0])
            self.assertGreater(unscaled_min, 0.0)

        for chance, status in [(75, "d"), (50, "d"), (0, "i"), (None, "i"), (None, "d")]:
            with tempfile.TemporaryDirectory() as tmp_case:
                root_case = Path(tmp_case)
                _write_mock_live_env(root_case, p1_chance=chance, p1_status=status)
                with patch("requests.Session.get", side_effect=_forbid_network):
                    _, preds_scaled = predict_next_gameweek_ml(root_case, top_n=0, force_refresh=False)
                scaled_min = float(preds_scaled[preds_scaled["web_name"] == "Alpha"]["expected_minutes"].iloc[0])
                self.assertGreaterEqual(scaled_min, 0.0)
                self.assertLessEqual(scaled_min, unscaled_min + 1e-12)
                if chance == 0 or status == "i":
                    self.assertAlmostEqual(scaled_min, 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
