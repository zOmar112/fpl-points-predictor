"""Offline mocked tests for Stage 9 prediction ledger (src/ledger.py) and site exporter (src/export_site_data.py)."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.export_site_data import (
    FORBIDDEN_EXPORT_KEYS,
    _assert_no_private_keys,
    export_site_data,
)
from src.ledger import (
    cmd_record,
    cmd_score,
    cmd_summary,
    compute_ledger_summary,
    ledger_csv_path,
    ledger_scored_csv_path,
)


def _forbid_network(*args, **kwargs):
    raise AssertionError(f"Network call attempted in offline test: args={args}, kwargs={kwargs}")


def _make_ledger_mock_api() -> tuple[dict, list[dict], pd.DataFrame]:
    """Create a 16-player mock API with 1 DGW team, 1 BGW team, and availability metadata."""
    teams = [
        {"id": 1, "name": "ClubA"},  # DGW in GW18
        {"id": 2, "name": "ClubB"},  # SGW in GW18
        {"id": 3, "name": "ClubC"},  # SGW in GW18
        {"id": 4, "name": "ClubD"},  # BGW (0 fixtures) in GW18
        {"id": 5, "name": "ClubE"},  # SGW in GW18
        {"id": 6, "name": "ClubF"},  # SGW in GW18
    ]
    elements = [
        # GK (2 playable, 1 blank)
        {"id": 101, "first_name": "Gk", "second_name": "One", "web_name": "GkOne", "element_type": 1, "team": 1, "now_cost": 50, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 102, "first_name": "Gk", "second_name": "Two", "web_name": "GkTwo", "element_type": 1, "team": 2, "now_cost": 45, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 103, "first_name": "Gk", "second_name": "Blank", "web_name": "GkBlank", "element_type": 1, "team": 4, "now_cost": 45, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        # DEF (5 playable)
        {"id": 201, "first_name": "Def", "second_name": "One", "web_name": "DefOne", "element_type": 2, "team": 1, "now_cost": 60, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 202, "first_name": "Def", "second_name": "Two", "web_name": "DefTwo", "element_type": 2, "team": 2, "now_cost": 55, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 203, "first_name": "Def", "second_name": "Three", "web_name": "DefThree", "element_type": 2, "team": 3, "now_cost": 50, "status": "d", "chance_of_playing_next_round": 75, "news": "Knock - 75% chance"},
        {"id": 204, "first_name": "Def", "second_name": "Four", "web_name": "DefFour", "element_type": 2, "team": 5, "now_cost": 48, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 205, "first_name": "Def", "second_name": "Five", "web_name": "DefFive", "element_type": 2, "team": 6, "now_cost": 45, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        # MID (5 playable + 1 blank + 1 low-xPts)
        {"id": 301, "first_name": "Mid", "second_name": "Star", "web_name": "MidStar", "element_type": 3, "team": 1, "now_cost": 105, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 302, "first_name": "Mid", "second_name": "Two", "web_name": "MidTwo", "element_type": 3, "team": 2, "now_cost": 80, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 303, "first_name": "Mid", "second_name": "Three", "web_name": "MidThree", "element_type": 3, "team": 3, "now_cost": 70, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 304, "first_name": "Mid", "second_name": "Four", "web_name": "MidFour", "element_type": 3, "team": 5, "now_cost": 65, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 305, "first_name": "Mid", "second_name": "Tiny", "web_name": "MidTiny", "element_type": 3, "team": 6, "now_cost": 45, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 306, "first_name": "Mid", "second_name": "Blank", "web_name": "MidBlank", "element_type": 3, "team": 4, "now_cost": 75, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        # FWD (3 playable)
        {"id": 401, "first_name": "Fwd", "second_name": "Ace", "web_name": "FwdAce", "element_type": 4, "team": 2, "now_cost": 115, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 402, "first_name": "Fwd", "second_name": "Two", "web_name": "FwdTwo", "element_type": 4, "team": 3, "now_cost": 85, "status": "a", "chance_of_playing_next_round": 100, "news": ""},
        {"id": 403, "first_name": "Fwd", "second_name": "Three", "web_name": "FwdThree", "element_type": 4, "team": 5, "now_cost": 70, "status": "i", "chance_of_playing_next_round": 0, "news": "Hamstring injury"},
    ]
    events = [
        {"id": 17, "finished": True, "is_next": False, "deadline_time": "2026-12-26T11:00:00Z", "average_entry_score": 49},
        {"id": 18, "finished": False, "is_next": True, "deadline_time": "2026-12-29T18:00:00Z", "average_entry_score": 0},
    ]
    # ClubA (1) plays twice (vs 2 and vs 6); ClubD (4) has NO fixture (blank!)
    fixtures = [
        {"id": 1801, "event": 18, "finished": False, "team_h": 1, "team_a": 2, "kickoff_time": "2026-12-29T19:30:00Z"},
        {"id": 1802, "event": 18, "finished": False, "team_h": 3, "team_a": 5, "kickoff_time": "2026-12-29T19:30:00Z"},
        {"id": 1803, "event": 18, "finished": False, "team_h": 6, "team_a": 1, "kickoff_time": "2026-12-31T19:30:00Z"},
    ]
    preds = pd.DataFrame(
        [
            {"player_key": "gk one", "expected_points_total": 6.2, "expected_minutes": 170.0, "last5_baseline": 5.0},
            {"player_key": "gk two", "expected_points_total": 3.8, "expected_minutes": 88.0, "last5_baseline": 3.4},
            {"player_key": "gk blank", "expected_points_total": 4.0, "expected_minutes": 90.0, "last5_baseline": 4.0},
            {"player_key": "def one", "expected_points_total": 6.8, "expected_minutes": 165.0, "last5_baseline": 5.2},
            {"player_key": "def two", "expected_points_total": 4.4, "expected_minutes": 85.0, "last5_baseline": 4.0},
            {"player_key": "def three", "expected_points_total": 3.5, "expected_minutes": 62.0, "last5_baseline": 3.2},
            {"player_key": "def four", "expected_points_total": 4.1, "expected_minutes": 86.0, "last5_baseline": 3.8},
            {"player_key": "def five", "expected_points_total": 3.9, "expected_minutes": 84.0, "last5_baseline": 3.0},
            {"player_key": "mid star", "expected_points_total": 9.4, "expected_minutes": 172.0, "last5_baseline": 8.0},
            {"player_key": "mid two", "expected_points_total": 5.9, "expected_minutes": 86.0, "last5_baseline": 6.1},
            {"player_key": "mid three", "expected_points_total": 5.1, "expected_minutes": 82.0, "last5_baseline": 4.8},
            {"player_key": "mid four", "expected_points_total": 4.6, "expected_minutes": 80.0, "last5_baseline": 4.2},
            {"player_key": "mid tiny", "expected_points_total": 0.2, "expected_minutes": 4.0, "last5_baseline": 0.0},
            {"player_key": "mid blank", "expected_points_total": 7.0, "expected_minutes": 90.0, "last5_baseline": 6.0},
            {"player_key": "fwd ace", "expected_points_total": 7.2, "expected_minutes": 88.0, "last5_baseline": 7.5},
            {"player_key": "fwd two", "expected_points_total": 5.5, "expected_minutes": 83.0, "last5_baseline": 5.0},
            {"player_key": "fwd three", "expected_points_total": 0.0, "expected_minutes": 0.0, "last5_baseline": 3.0},
        ]
    )
    return {"teams": teams, "elements": elements, "events": events}, fixtures, preds


class TestLedgerAndSiteExport(unittest.TestCase):
    def test_record_refuses_after_deadline_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            bootstrap, fixtures, preds = _make_ledger_mock_api()
            before_dl = datetime(2026, 12, 29, 17, 0, 0, tzinfo=timezone.utc)
            after_dl = datetime(2026, 12, 29, 18, 0, 1, tzinfo=timezone.utc)

            # 1. Refuses after deadline
            with self.assertRaises(RuntimeError):
                cmd_record(root, gw=18, bootstrap=bootstrap, fixtures=fixtures, precomputed_df=preds, now_utc=after_dl)

            # 2. Records cleanly before deadline with ALL players + availability & metadata columns
            with redirect_stdout(io.StringIO()):
                df = cmd_record(root, gw=18, bootstrap=bootstrap, fixtures=fixtures, precomputed_df=preds, now_utc=before_dl)

            self.assertTrue(ledger_csv_path(root, 18).is_file())
            self.assertEqual(len(df), len(bootstrap["elements"]))
            for col in (
                "element_id", "player", "team", "position", "price",
                "expected_points_total", "expected_minutes", "last5_baseline",
                "chance_of_playing", "news", "timestamp_utc", "training_cutoff_gw", "git_commit",
            ):
                self.assertIn(col, df.columns)
            self.assertEqual(int(df["training_cutoff_gw"].iloc[0]), 17)

            # Blank-GW players have n_fixtures == 0 and expected_points_total == 0
            blank_row = df[df["element_id"] == 306].iloc[0]
            self.assertEqual(int(blank_row["n_fixtures"]), 0)
            self.assertAlmostEqual(float(blank_row["expected_points_total"]), 0.0)

            # 3. Refuses to overwrite existing immutable ledger file
            with self.assertRaises(FileExistsError):
                cmd_record(root, gw=18, bootstrap=bootstrap, fixtures=fixtures, precomputed_df=preds, now_utc=before_dl)

    def test_score_joins_by_element_id_excludes_blank_and_sums_dgw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            bootstrap, fixtures, preds = _make_ledger_mock_api()
            before_dl = datetime(2026, 12, 29, 17, 0, 0, tzinfo=timezone.utc)

            with redirect_stdout(io.StringIO()):
                cmd_record(root, gw=18, bootstrap=bootstrap, fixtures=fixtures, precomputed_df=preds, now_utc=before_dl)

            # Refuses while GW18 is unfinished
            with self.assertRaises(RuntimeError):
                cmd_score(root, gw=18, bootstrap=bootstrap, live_event_data={"elements": []})

            # Mark GW18 finished; provide TWO live entries for DGW player 301 (MidStar: 8 + 7 = 15 pts, 90 + 85 = 175 min)
            # and also include entries for blank players 103 & 306 to verify they are excluded!
            bs_fin = json.loads(json.dumps(bootstrap))
            bs_fin["events"][1]["finished"] = True
            live_data = {
                "elements": [
                    {"id": 301, "stats": {"total_points": 8, "minutes": 90}},
                    {"id": 301, "stats": {"total_points": 7, "minutes": 85}},  # DGW 2nd match!
                    {"id": 401, "stats": {"total_points": 12, "minutes": 90}},
                    {"id": 103, "stats": {"total_points": 99, "minutes": 90}},  # Blank GW -> must be excluded!
                    {"id": 306, "stats": {"total_points": 99, "minutes": 90}},  # Blank GW -> must be excluded!
                ]
            }
            with redirect_stdout(io.StringIO()):
                scored = cmd_score(root, gw=18, bootstrap=bs_fin, live_event_data=live_data)

            self.assertTrue(ledger_scored_csv_path(root, 18).is_file())
            # Blank players 103 and 306 excluded
            self.assertNotIn(103, set(scored["element_id"]))
            self.assertNotIn(306, set(scored["element_id"]))
            # DGW player 301 summed across both rows
            row_301 = scored[scored["element_id"] == 301].iloc[0]
            self.assertAlmostEqual(float(row_301["actual_points"]), 15.0)
            self.assertEqual(int(row_301["actual_minutes"]), 175)
            # Single-fixture player 401 joined cleanly by element_id
            row_401 = scored[scored["element_id"] == 401].iloc[0]
            self.assertAlmostEqual(float(row_401["actual_points"]), 12.0)

    def test_summary_matches_hand_computed_metrics_and_ci_threshold(self) -> None:
        # Hand-computed single GW with 5 active rows + 1 inactive (0-min) row that must be ignored:
        # Active rows (element_id 1..5):
        #   actual   = [10, 6, 4, 2, 0]
        #   model    = [ 8, 6, 4, 2, 2]  -> errs = [-2, 0, 0, 0, +2], SE = [4,0,0,0,4], sum=8 -> RMSE = sqrt(8/5)=1.264911, MAE = 4/5 = 0.8
        #   baseline = [ 2, 4, 6, 8, 10] -> errs = [-8,-2,+2,+6,+10], SE = [64,4,4,36,100], sum=208 -> RMSE = sqrt(208/5)=6.449806, MAE = 28/5 = 5.6
        #   Spearman(actual, model): actual ranks=[5,4,3,2,1], model ranks=[5,4,3,1.5,1.5]
        #   Precision@10 (k=min(10,5)=5 -> all 5 rows): 2 of 5 scored >= 5 (10 and 6) -> 0.40
        #   Top-15 mean actual (k=5): mean([10,6,4,2,0]) = 4.40
        gw_df = pd.DataFrame(
            [
                {"element_id": 1, "expected_points_total": 8.0, "last5_baseline": 2.0, "actual_points": 10.0, "actual_minutes": 90},
                {"element_id": 2, "expected_points_total": 6.0, "last5_baseline": 4.0, "actual_points": 6.0, "actual_minutes": 90},
                {"element_id": 3, "expected_points_total": 4.0, "last5_baseline": 6.0, "actual_points": 4.0, "actual_minutes": 80},
                {"element_id": 4, "expected_points_total": 2.0, "last5_baseline": 8.0, "actual_points": 2.0, "actual_minutes": 60},
                {"element_id": 5, "expected_points_total": 2.0, "last5_baseline": 10.0, "actual_points": 0.0, "actual_minutes": 15},
                # Inactive row (minutes == 0): huge error, MUST be excluded from active metrics!
                {"element_id": 6, "expected_points_total": 99.0, "last5_baseline": 99.0, "actual_points": 0.0, "actual_minutes": 0},
            ]
        )

        # 1 GW: exact hand-computed metrics, NO bootstrap CI (< 8 GWs)
        s1 = compute_ledger_summary({18: gw_df})
        self.assertTrue(s1["has_data"])
        self.assertEqual(s1["n_gws"], 1)
        self.assertEqual(s1["n_active_rows"], 5)
        self.assertIsNone(s1["bootstrap_ci"])
        self.assertEqual(s1["status_message"], "not enough gameweeks yet")

        c1 = s1["cumulative"]
        self.assertAlmostEqual(c1["model_rmse"], math.sqrt(8.0 / 5.0), places=4)
        self.assertAlmostEqual(c1["baseline_rmse"], math.sqrt(208.0 / 5.0), places=4)
        self.assertAlmostEqual(c1["model_mae"], 0.8, places=4)
        self.assertAlmostEqual(c1["baseline_mae"], 5.6, places=4)
        self.assertAlmostEqual(c1["model_precision_at_10"], 0.4, places=4)
        self.assertAlmostEqual(c1["baseline_precision_at_10"], 0.4, places=4)
        self.assertAlmostEqual(c1["model_top15_mean_actual"], 4.4, places=4)
        self.assertAlmostEqual(c1["baseline_top15_mean_actual"], 4.4, places=4)
        self.assertGreater(c1["model_mean_gw_spearman"], 0.9)
        self.assertAlmostEqual(c1["baseline_mean_gw_spearman"], -1.0, places=4)

        # 7 GWs: still NO bootstrap CI
        s7 = compute_ledger_summary({gw: gw_df for gw in range(1, 8)})
        self.assertIsNone(s7["bootstrap_ci"])
        self.assertEqual(s7["status_message"], "not enough gameweeks yet")

        # 8 GWs: bootstrap CI IS populated!
        s8 = compute_ledger_summary({gw: gw_df for gw in range(1, 9)})
        self.assertIsNotNone(s8["bootstrap_ci"])
        self.assertEqual(s8["bootstrap_ci"]["n_gws"], 8)
        self.assertLess(s8["bootstrap_ci"]["rmse_diff_model_minus_baseline"], 0.0)
        self.assertLess(s8["bootstrap_ci"]["ci_95_high"], 0.0)

    def test_export_validates_schema_and_never_exports_entry_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            bootstrap, fixtures, preds = _make_ledger_mock_api()
            before_dl = datetime(2026, 12, 29, 17, 0, 0, tzinfo=timezone.utc)

            # 1. Export on empty repo (no ledger, no state) succeeds gracefully with valid keys
            written_empty = export_site_data(root)
            self.assertEqual(
                set(written_empty.keys()),
                {"next_gw.json", "top_picks.json", "accuracy.json", "playalong.json", "gw_results.json", "meta.json"},
            )
            ng_empty = json.loads(written_empty["next_gw.json"].read_text(encoding="utf-8"))
            self.assertFalse(ng_empty["has_data"])
            self.assertEqual(ng_empty["players"], [])
            gwr_empty = json.loads(written_empty["gw_results.json"].read_text(encoding="utf-8"))
            self.assertFalse(gwr_empty["has_data"])
            self.assertEqual(gwr_empty["settled_gws"], [])

            # 2. Record GW18 ledger and export populated JSONs
            with redirect_stdout(io.StringIO()):
                cmd_record(root, gw=18, bootstrap=bootstrap, fixtures=fixtures, precomputed_df=preds, now_utc=before_dl)
            written = export_site_data(root)

            next_gw = json.loads(written["next_gw.json"].read_text(encoding="utf-8"))
            top_picks = json.loads(written["top_picks.json"].read_text(encoding="utf-8"))
            accuracy = json.loads(written["accuracy.json"].read_text(encoding="utf-8"))
            playalong = json.loads(written["playalong.json"].read_text(encoding="utf-8"))
            meta = json.loads(written["meta.json"].read_text(encoding="utf-8"))

            # Required top-level keys
            for k in ("has_data", "target_gw", "deadline", "data_cutoff", "generated_at", "players"):
                self.assertIn(k, next_gw)
            for k in ("has_data", "top_by_position", "top_15_overall", "best_xi"):
                self.assertIn(k, top_picks)
            for k in ("live", "backtest_headline"):
                self.assertIn(k, accuracy)
            for k in ("has_data", "is_paper_team", "n_settled_gws", "per_gw", "latest_decision"):
                self.assertIn(k, playalong)
            for k in ("generated_at", "repo_commit", "data_cutoff", "target_gw"):
                self.assertIn(k, meta)

            # Only players with expected_points > 0.5 exported in next_gw.json (MidTiny=0.2 and blanks excluded)
            self.assertTrue(all(p["expected_points"] > 0.5 for p in next_gw["players"]))
            self.assertNotIn("MidTiny", {p["name"] for p in next_gw["players"]})
            # Best XI is valid 11 players and excludes injured FwdThree (status='i') and blank players
            xi = top_picks["best_xi"]
            self.assertIsNotNone(xi)
            self.assertEqual(len(xi["players"]), 11)
            xi_names = {p["name"] for p in xi["players"]}
            self.assertNotIn("FwdThree", xi_names)
            self.assertNotIn("MidBlank", xi_names)

            # Strict privacy assertion: zero forbidden entry_id/real-team keys in ANY exported JSON
            for fname, path in written.items():
                raw_text = path.read_text(encoding="utf-8")
                obj = json.loads(raw_text)
                _assert_no_private_keys(obj, path=fname)
                for bad in FORBIDDEN_EXPORT_KEYS:
                    self.assertNotIn(f'"{bad}"', raw_text.lower())

            # Privacy guard itself raises if a forbidden key is injected
            with self.assertRaises(AssertionError):
                _assert_no_private_keys({"nested": {"entry_id": 12345}})

    def test_export_fixture_enrichment_present_and_missing_safe(self) -> None:
        """Verify team_short/opponent_short/is_home/DGW fixture_list when cached, and clean omission when missing."""
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            bootstrap, fixtures, preds = _make_ledger_mock_api()
            # Add 3-letter short_names to mock bootstrap teams
            short_codes = {1: "CLA", 2: "CLB", 3: "CLC", 4: "CLD", 5: "CLE", 6: "CLF"}
            for t in bootstrap["teams"]:
                t["short_name"] = short_codes[t["id"]]

            before_dl = datetime(2026, 12, 29, 17, 0, 0, tzinfo=timezone.utc)
            with redirect_stdout(io.StringIO()):
                cmd_record(root, gw=18, bootstrap=bootstrap, fixtures=fixtures, precomputed_df=preds, now_utc=before_dl)

            # Create a mock play-along decision for GW18 (11 XI + 4 bench)
            dec_dir = root / "results" / "live_log"
            dec_dir.mkdir(parents=True, exist_ok=True)
            squad_entries = [
                {"player_key": "gk one", "web_name": "GkOne", "position": "GK", "team": "ClubA", "current_price_tenths": 50, "expected_points": 6.2},
                {"player_key": "gk two", "web_name": "GkTwo", "position": "GK", "team": "ClubB", "current_price_tenths": 45, "expected_points": 3.8},
                {"player_key": "def one", "web_name": "DefOne", "position": "DEF", "team": "ClubA", "current_price_tenths": 60, "expected_points": 6.8},
                {"player_key": "def two", "web_name": "DefTwo", "position": "DEF", "team": "ClubB", "current_price_tenths": 55, "expected_points": 4.4},
                {"player_key": "def three", "web_name": "DefThree", "position": "DEF", "team": "ClubC", "current_price_tenths": 50, "expected_points": 3.5},
                {"player_key": "def four", "web_name": "DefFour", "position": "DEF", "team": "ClubE", "current_price_tenths": 48, "expected_points": 4.1},
                {"player_key": "def five", "web_name": "DefFive", "position": "DEF", "team": "ClubF", "current_price_tenths": 45, "expected_points": 3.9},
                {"player_key": "mid star", "web_name": "MidStar", "position": "MID", "team": "ClubA", "current_price_tenths": 105, "expected_points": 9.4},
                {"player_key": "mid two", "web_name": "MidTwo", "position": "MID", "team": "ClubB", "current_price_tenths": 80, "expected_points": 5.9},
                {"player_key": "mid three", "web_name": "MidThree", "position": "MID", "team": "ClubC", "current_price_tenths": 70, "expected_points": 5.1},
                {"player_key": "mid four", "web_name": "MidFour", "position": "MID", "team": "ClubE", "current_price_tenths": 65, "expected_points": 4.6},
                {"player_key": "mid tiny", "web_name": "MidTiny", "position": "MID", "team": "ClubF", "current_price_tenths": 45, "expected_points": 0.2},
                {"player_key": "fwd ace", "web_name": "FwdAce", "position": "FWD", "team": "ClubB", "current_price_tenths": 115, "expected_points": 7.6},
                {"player_key": "fwd two", "web_name": "FwdTwo", "position": "FWD", "team": "ClubC", "current_price_tenths": 85, "expected_points": 5.3},
                {"player_key": "fwd three", "web_name": "FwdThree", "position": "FWD", "team": "ClubE", "current_price_tenths": 70, "expected_points": 0.0},
            ]
            decision_payload = {
                "gameweek": 18,
                "timestamp_utc": before_dl.isoformat(),
                "deadline_time_utc": "2026-12-29T18:00:00Z",
                "reason": "Hold",
                "hit_cost": 0,
                "expected_xi_points": 72.5,
                "captain": "mid star",
                "vice_captain": "fwd ace",
                "transfers_out": [],
                "transfers_in": [],
                "squad": squad_entries,
                "xi": ["gk one", "def one", "def two", "def four", "def five", "mid star", "mid two", "mid three", "mid four", "fwd ace", "fwd two"],
                "bench_gk": "gk two",
                "bench_outfield": ["def three", "mid tiny", "fwd three"],
            }
            (dec_dir / "decision_gw18.json").write_text(json.dumps(decision_payload), encoding="utf-8")

            # 1) Missing live_cache fixtures -> exporter succeeds and omits fixture enrichment fields cleanly
            written_no_cache = export_site_data(root)
            ng_nc = json.loads(written_no_cache["next_gw.json"].read_text(encoding="utf-8"))
            tp_nc = json.loads(written_no_cache["top_picks.json"].read_text(encoding="utf-8"))
            pa_nc = json.loads(written_no_cache["playalong.json"].read_text(encoding="utf-8"))
            for p in ng_nc["players"]:
                self.assertNotIn("team_short", p)
                self.assertNotIn("opponent_short", p)
                self.assertNotIn("is_home", p)
                self.assertNotIn("fixture_list", p)
            for p in tp_nc["best_xi"]["players"]:
                self.assertNotIn("team_short", p)
            for p in pa_nc["latest_decision"]["xi"] + pa_nc["latest_decision"]["bench"]:
                self.assertNotIn("team_short", p)
                self.assertNotIn("opponent_short", p)

            # 2) Populated live_cache fixtures -> exporter adds team_short, opponent_short, is_home, and DGW fixture_list
            cache_dir = root / "data" / "live_cache" / "2026-27"
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "bootstrap_static.json").write_text(json.dumps(bootstrap), encoding="utf-8")
            (cache_dir / "fixtures.json").write_text(json.dumps(fixtures), encoding="utf-8")

            written = export_site_data(root)
            ng = json.loads(written["next_gw.json"].read_text(encoding="utf-8"))
            tp = json.loads(written["top_picks.json"].read_text(encoding="utf-8"))
            pa = json.loads(written["playalong.json"].read_text(encoding="utf-8"))

            ng_by_name = {p["name"]: p for p in ng["players"]}
            # Single-GW away player: FwdAce (ClubB -> CLB, away at ClubA -> CLA)
            self.assertEqual(ng_by_name["FwdAce"]["team_short"], "CLB")
            self.assertEqual(ng_by_name["FwdAce"]["opponent_short"], "CLA")
            self.assertIs(ng_by_name["FwdAce"]["is_home"], False)
            self.assertNotIn("fixture_list", ng_by_name["FwdAce"])

            # Double-GW player: MidStar (ClubA -> CLA, H vs CLB then A vs CLF)
            self.assertEqual(ng_by_name["MidStar"]["team_short"], "CLA")
            self.assertEqual(
                ng_by_name["MidStar"]["fixture_list"],
                [
                    {"opponent_short": "CLB", "is_home": True},
                    {"opponent_short": "CLF", "is_home": False},
                ],
            )

            # Best XI players in top_picks.json carry the new fields
            xi_by_name = {p["name"]: p for p in tp["best_xi"]["players"]}
            self.assertEqual(xi_by_name["MidStar"]["team_short"], "CLA")
            self.assertEqual(len(xi_by_name["MidStar"]["fixture_list"]), 2)
            self.assertEqual(xi_by_name["FwdAce"]["team_short"], "CLB")
            self.assertEqual(xi_by_name["FwdAce"]["opponent_short"], "CLA")
            self.assertIs(xi_by_name["FwdAce"]["is_home"], False)

            # Play Along XI + bench players carry the new fields
            pa_xi = {p["name"]: p for p in pa["latest_decision"]["xi"]}
            pa_bench = {p["name"]: p for p in pa["latest_decision"]["bench"]}
            self.assertEqual(pa_xi["MidStar"]["team_short"], "CLA")
            self.assertEqual(len(pa_xi["MidStar"]["fixture_list"]), 2)
            self.assertEqual(pa_bench["GkTwo"]["team_short"], "CLB")
            self.assertEqual(pa_bench["GkTwo"]["opponent_short"], "CLA")
            self.assertIs(pa_bench["GkTwo"]["is_home"], False)
            self.assertEqual(pa_bench["DefThree"]["team_short"], "CLC")
            self.assertEqual(pa_bench["DefThree"]["opponent_short"], "CLE")
            self.assertIs(pa_bench["DefThree"]["is_home"], True)

            # Privacy guard still passes across all exported JSON files
            for fname, path in written.items():
                raw_text = path.read_text(encoding="utf-8")
                _assert_no_private_keys(json.loads(raw_text), path=fname)
                for bad in FORBIDDEN_EXPORT_KEYS:
                    self.assertNotIn(f'"{bad}"', raw_text.lower())

    def test_export_gw_results_captain_autosub_optional_fields_and_privacy(self) -> None:
        """Verify gw_results.json schema, captain 2x, autosub flags, missing optional fields, and privacy."""
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            log_dir = root / "results" / "live_log"
            log_dir.mkdir(parents=True, exist_ok=True)

            # Build a small scored ledger CSV (no per-event stat cols, no live_cache fixtures)
            scored_rows = [
                {"element_id": 101, "player_key": "gk one", "player": "GkOne", "team": "ClubA", "position": "GK", "price": 5.0, "expected_points_total": 4.2, "expected_minutes": 90.0, "actual_points": 6.0, "actual_minutes": 90},
                {"element_id": 102, "player_key": "gk two", "player": "GkTwo", "team": "ClubB", "position": "GK", "price": 4.5, "expected_points_total": 3.5, "expected_minutes": 90.0, "actual_points": 2.0, "actual_minutes": 90},
                {"element_id": 201, "player_key": "def one", "player": "DefOne", "team": "ClubA", "position": "DEF", "price": 6.0, "expected_points_total": 5.0, "expected_minutes": 88.0, "actual_points": 0.0, "actual_minutes": 0},  # starter DNP -> auto_sub_out
                {"element_id": 202, "player_key": "def two", "player": "DefTwo", "team": "ClubB", "position": "DEF", "price": 5.5, "expected_points_total": 4.4, "expected_minutes": 85.0, "actual_points": 2.0, "actual_minutes": 90},
                {"element_id": 203, "player_key": "def three", "player": "DefThree", "team": "ClubC", "position": "DEF", "price": 5.0, "expected_points_total": 4.1, "expected_minutes": 85.0, "actual_points": 6.0, "actual_minutes": 90},
                {"element_id": 204, "player_key": "def four", "player": "DefFour", "team": "ClubE", "position": "DEF", "price": 4.8, "expected_points_total": 3.9, "expected_minutes": 80.0, "actual_points": 8.0, "actual_minutes": 90},  # bench -> auto_sub_in
                {"element_id": 205, "player_key": "def five", "player": "DefFive", "team": "ClubF", "position": "DEF", "price": 4.5, "expected_points_total": 3.1, "expected_minutes": 75.0, "actual_points": 1.0, "actual_minutes": 60},
                {"element_id": 301, "player_key": "mid star", "player": "MidStar", "team": "ClubA", "position": "MID", "price": 10.5, "expected_points_total": 7.5, "expected_minutes": 90.0, "actual_points": 7.0, "actual_minutes": 90},  # captain -> 14 eff
                {"element_id": 302, "player_key": "mid two", "player": "MidTwo", "team": "ClubB", "position": "MID", "price": 8.0, "expected_points_total": 5.9, "expected_minutes": 86.0, "actual_points": 3.0, "actual_minutes": 80},
                {"element_id": 303, "player_key": "mid three", "player": "MidThree", "team": "ClubC", "position": "MID", "price": 7.0, "expected_points_total": 5.1, "expected_minutes": 82.0, "actual_points": 10.0, "actual_minutes": 90},
                {"element_id": 304, "player_key": "mid four", "player": "MidFour", "team": "ClubE", "position": "MID", "price": 6.5, "expected_points_total": 4.6, "expected_minutes": 80.0, "actual_points": 10.0, "actual_minutes": 70},  # tie with MidThree broken by minutes!
                {"element_id": 305, "player_key": "mid five", "player": "MidFive", "team": "ClubF", "position": "MID", "price": 5.0, "expected_points_total": 2.5, "expected_minutes": 60.0, "actual_points": 5.0, "actual_minutes": 90},
                {"element_id": 401, "player_key": "fwd ace", "player": "FwdAce", "team": "ClubB", "position": "FWD", "price": 11.5, "expected_points_total": 6.8, "expected_minutes": 88.0, "actual_points": 2.0, "actual_minutes": 90},
                {"element_id": 402, "player_key": "fwd two", "player": "FwdTwo", "team": "ClubC", "position": "FWD", "price": 8.5, "expected_points_total": 5.3, "expected_minutes": 84.0, "actual_points": 9.0, "actual_minutes": 85},
                {"element_id": 403, "player_key": "fwd three", "player": "FwdThree", "team": "ClubE", "position": "FWD", "price": 6.0, "expected_points_total": 3.0, "expected_minutes": 65.0, "actual_points": 1.0, "actual_minutes": 20},
            ]
            pd.DataFrame(scored_rows).to_csv(log_dir / "ledger_scored_gw18.csv", index=False)

            squad_dec = [
                {
                    "player_key": r["player_key"],
                    "element_id": r["element_id"],
                    "web_name": r["player"],
                    "position": r["position"],
                    "team": r["team"],
                    "current_price_tenths": int(round(r["price"] * 10)),
                    "expected_points": r["expected_points_total"],
                }
                for r in scored_rows
            ]
            orig_xi = [
                "gk one", "def one", "def two", "def three",
                "mid star", "mid two", "mid three", "mid four", "mid five",
                "fwd ace", "fwd two",
            ]
            final_xi = [
                "gk one", "def four", "def two", "def three",
                "mid star", "mid two", "mid three", "mid four", "mid five",
                "fwd ace", "fwd two",
            ]
            dec_payload = {
                "gameweek": 18,
                "timestamp_utc": "2026-12-29T13:00:00+00:00",
                "deadline_time_utc": "2026-12-29T18:00:00Z",
                "reason": "Hold",
                "hit_cost": 4,
                "expected_xi_points": 65.0,
                "captain": "mid star",
                "vice_captain": "fwd ace",
                "transfers_out": [],
                "transfers_in": [],
                "squad": squad_dec,
                "xi": orig_xi,
                "bench_gk": "gk two",
                "bench_outfield": ["def four", "def five", "fwd three"],
            }
            (log_dir / "decision_gw18.json").write_text(json.dumps(dec_payload), encoding="utf-8")

            settle_payload = {
                "gameweek": 18,
                "agent": "model",
                "gross_points": 78.0,
                "hit_points": 4,
                "net_points": 74.0,
                "captain_id": "mid star",
                "effective_captain": "mid star",
                "vice_captain_used": False,
                "captain_raw_points": 7.0,
                "captain_doubled_points": 14.0,
                "subs_in": ["def four"],
                "subs_out": ["def one"],
                "average_entry_score": 52.0,
                "final_xi": final_xi,
                "player_scores": [
                    {
                        "player_key": r["player_key"],
                        "element_id": r["element_id"],
                        "web_name": r["player"],
                        "position": r["position"],
                        "minutes": r["actual_minutes"],
                        "points": r["actual_points"],
                        "in_final_xi": r["player_key"] in set(final_xi),
                        "is_effective_captain": r["player_key"] == "mid star",
                    }
                    for r in scored_rows
                ],
            }
            (log_dir / "settle_gw18.json").write_text(json.dumps(settle_payload), encoding="utf-8")

            # Also write a minimal settle_last5_gw18.json WITHOUT decision_last5_gw18.json to verify fallback & omission
            settle_l5 = dict(settle_payload, agent="last5", hit_points=0, net_points=78.0)
            (log_dir / "settle_last5_gw18.json").write_text(json.dumps(settle_l5), encoding="utf-8")

            written = export_site_data(root)
            gwr = json.loads(written["gw_results.json"].read_text(encoding="utf-8"))

            self.assertTrue(gwr["has_data"])
            self.assertEqual(gwr["settled_gws"], [18])
            self.assertEqual(gwr["latest_gw"], 18)
            gw18 = gwr["gameweeks"]["18"]
            self.assertIn("paper_team", gw18)
            self.assertIn("top_actual", gw18)
            self.assertIn("top_predicted", gw18)

            model_team = gw18["paper_team"]["model"]
            self.assertEqual(model_team["totals"]["points_before_hits"], 78.0)
            self.assertEqual(model_team["totals"]["hits"], 4)
            self.assertEqual(model_team["totals"]["points_after_hits"], 74.0)
            self.assertEqual(model_team["totals"]["captain_points"], 14.0)
            self.assertEqual(len(model_team["players"]), 15)

            by_name = {p["name"]: p for p in model_team["players"]}
            # Captain doubled
            self.assertTrue(by_name["MidStar"]["is_captain"])
            self.assertEqual(by_name["MidStar"]["raw_points"], 7.0)
            self.assertEqual(by_name["MidStar"]["effective_points"], 14.0)
            self.assertEqual(by_name["MidStar"]["expected_points"], 7.5)
            # Vice-captain marked
            self.assertTrue(by_name["FwdAce"]["is_vice"])
            # Starter with 0 mins -> auto_sub_out, 0 effective points
            self.assertTrue(by_name["DefOne"]["auto_sub_out"])
            self.assertFalse(by_name["DefOne"]["auto_sub_in"])
            self.assertEqual(by_name["DefOne"]["role"], "XI")
            self.assertEqual(by_name["DefOne"]["minutes"], 0)
            self.assertEqual(by_name["DefOne"]["effective_points"], 0.0)
            # Bench player subbed in -> auto_sub_in, full effective points
            self.assertTrue(by_name["DefFour"]["auto_sub_in"])
            self.assertEqual(by_name["DefFour"]["role"], "bench")
            self.assertEqual(by_name["DefFour"]["effective_points"], 8.0)
            # Unused bench player -> 0 effective points
            self.assertEqual(by_name["GkTwo"]["role"], "bench")
            self.assertEqual(by_name["GkTwo"]["effective_points"], 0.0)
            # Missing optional fields omitted cleanly (no live_cache -> no team_short/opponent_short; no stat cols -> no stats)
            self.assertNotIn("team_short", by_name["MidStar"])
            self.assertNotIn("opponent_short", by_name["MidStar"])
            self.assertNotIn("stats", by_name["MidStar"])

            # Last5 without decision file did not fail, and omitted expected_points cleanly
            l5_by_name = {p["name"]: p for p in gw18["paper_team"]["last5"]["players"]}
            self.assertNotIn("expected_points", l5_by_name["MidStar"])

            # top_actual tie-break: MidThree (10 pts, 90 min) ahead of MidFour (10 pts, 70 min), with model_rank populated
            self.assertEqual(gw18["top_actual"][0]["name"], "MidThree")
            self.assertEqual(gw18["top_actual"][1]["name"], "MidFour")
            self.assertIn("model_rank", gw18["top_actual"][0])
            # top_predicted #1 is MidStar (7.5 xP)
            self.assertEqual(gw18["top_predicted"][0]["name"], "MidStar")
            self.assertEqual(gw18["top_predicted"][0]["model_rank"], 1)

            # Privacy guard across all exported JSONs
            for fname, path in written.items():
                raw_text = path.read_text(encoding="utf-8")
                _assert_no_private_keys(json.loads(raw_text), path=fname)
                for bad in FORBIDDEN_EXPORT_KEYS:
                    self.assertNotIn(f'"{bad}"', raw_text.lower())


if __name__ == "__main__":
    unittest.main()
