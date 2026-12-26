"""Stage 10b unit tests for live model persistence and cache invalidation (synthetic, no network)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import ledger
from src.event_models import _compute_actual_core_and_other_points
from src.features import build_features, get_feature_columns
from src.minutes_model import assign_minutes_class
from src.predict import (
    LIVE_SEASON,
    MODEL_ARTIFACT_FILENAMES,
    MODEL_META_FILENAME,
    _safe_cache_path,
    fit_or_load_live_models,
    get_model_cache_dir,
    score_with_live_models,
)


def _make_synthetic_dataset(seed: int = 101) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build a small deterministic synthetic training + upcoming dataframe (no disk/network)."""
    rng = np.random.default_rng(seed)
    positions = ["GK", "DEF", "MID", "FWD"]
    teams = ["Arsenal", "Chelsea", "Liverpool", "Man City"]

    hist_rows: list[dict] = []
    target_rows: list[dict] = []
    upcoming_rows: list[dict] = []

    players: list[tuple[str, str, str]] = []
    for p_idx in range(16):
        pos = positions[p_idx % 4]
        team = teams[p_idx % 4]
        players.append((f"player_{p_idx}", pos, team))

    # 12 historical GWs in 2025-26 so every position has > 20 played rows and DC rows exist.
    for gw in range(1, 13):
        kickoff = pd.Timestamp("2025-08-16T14:00:00Z") + pd.Timedelta(days=7 * (gw - 1))
        for p_idx, (pkey, pos, team) in enumerate(players):
            opp = teams[(p_idx + gw) % 4]
            was_home = (p_idx + gw) % 2 == 0
            r = rng.random()
            if r < 0.12:
                mins = 0
            elif r < 0.28:
                mins = int(rng.integers(10, 55))
            else:
                mins = int(rng.integers(65, 91))
            goals = int(rng.poisson(0.25 if pos in ("MID", "FWD") else 0.05)) if mins > 0 else 0
            assists = int(rng.poisson(0.20 if pos in ("MID", "FWD") else 0.06)) if mins > 0 else 0
            cs = int(rng.random() < 0.35) if mins >= 60 else 0
            gc = 0 if cs else (int(rng.integers(1, 3)) if mins > 0 else 0)
            dc = float(rng.integers(4, 16)) if mins >= 60 else 0.0
            pts = float((2 if mins >= 60 else (1 if mins > 0 else 0)) + goals * 5 + assists * 3 + cs * 4)

            hist_rows.append(
                {
                    "season": "2025-26",
                    "gameweek": gw,
                    "date": kickoff,
                    "player_key": pkey,
                    "player_id": pkey,
                    "player_name": pkey,
                    "position": pos,
                    "team": team,
                    "opponent": opp,
                    "was_home": was_home,
                    "minutes": mins,
                    "total_points": pts,
                    "goals_scored": float(goals),
                    "assists": float(assists),
                    "goals_conceded": float(gc),
                    "starts": 1.0 if mins >= 60 else 0.0,
                }
            )
            target_rows.append(
                {
                    "season": "2025-26",
                    "gameweek": gw,
                    "date": kickoff,
                    "player_key": pkey,
                    "minutes": float(mins),
                    "goals_scored": float(goals),
                    "assists": float(assists),
                    "clean_sheets": float(cs),
                    "defensive_contribution": dc,
                }
            )

    # Upcoming GW 1 in 2026-27
    up_kickoff = pd.Timestamp("2026-08-15T14:00:00Z")
    for p_idx, (pkey, pos, team) in enumerate(players):
        upcoming_rows.append(
            {
                "season": LIVE_SEASON,
                "gameweek": 1,
                "date": up_kickoff,
                "player_key": pkey,
                "player_id": pkey,
                "player_name": pkey,
                "position": pos,
                "team": team,
                "opponent": teams[(p_idx + 1) % 4],
                "was_home": p_idx % 2 == 0,
                "minutes": 0,
                "total_points": 0.0,
                "goals_scored": 0.0,
                "assists": 0.0,
                "goals_conceded": 0.0,
                "starts": 0.0,
            }
        )

    combined = pd.concat([pd.DataFrame(hist_rows), pd.DataFrame(upcoming_rows)], ignore_index=True)
    feat_all = build_features(combined)
    feature_cols = get_feature_columns(feat_all)

    is_upcoming = (feat_all["season"] == LIVE_SEASON) & (feat_all["gameweek"] == 1)
    train_feat = feat_all[~is_upcoming].merge(
        pd.DataFrame(target_rows),
        on=["season", "gameweek", "date", "player_key"],
        how="inner",
    )
    train_feat = _compute_actual_core_and_other_points(train_feat)
    train_feat["minutes_class"] = assign_minutes_class(train_feat["minutes"])

    pred_feat = feat_all[is_upcoming].copy().reset_index(drop=True)
    pred_feat["availability"] = 1.0
    return train_feat, pred_feat, feature_cols


class TestModelCache(unittest.TestCase):
    """Verify exact numerical identity, cache invalidation, --no-cache, corruption recovery, and ledger meta."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train_feat, cls.pred_feat, cls.feature_cols = _make_synthetic_dataset(seed=101)

    def test_cached_predictions_match_fresh_within_1e9(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Fresh training without cache
            buf_fresh = io.StringIO()
            with contextlib.redirect_stdout(buf_fresh):
                fresh_bundle, _ = fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=False
                )
            fresh_scored = score_with_live_models(self.pred_feat, fresh_bundle)

            # Cold cached run (trains & writes cache)
            buf_cold = io.StringIO()
            with contextlib.redirect_stdout(buf_cold):
                cold_bundle, cold_meta = fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=True
                )
            self.assertIn("retrained models (cutoff GW 12)", buf_cold.getvalue())
            cold_scored = score_with_live_models(self.pred_feat, cold_bundle)

            # Warm cached run (loads from models/live/)
            buf_warm = io.StringIO()
            with contextlib.redirect_stdout(buf_warm):
                warm_bundle, warm_meta = fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=True
                )
            self.assertIn("loaded cached models (cutoff GW 12)", buf_warm.getvalue())
            self.assertEqual(cold_meta["trained_at"], warm_meta["trained_at"])
            warm_scored = score_with_live_models(self.pred_feat, warm_bundle)

            for col in (
                "expected_minutes",
                "expected_points_core",
                "ep_other_points",
                "expected_points_total",
            ):
                np.testing.assert_allclose(
                    fresh_scored[col].to_numpy(dtype=float),
                    warm_scored[col].to_numpy(dtype=float),
                    atol=1e-9,
                    rtol=0.0,
                )
                np.testing.assert_allclose(
                    cold_scored[col].to_numpy(dtype=float),
                    warm_scored[col].to_numpy(dtype=float),
                    atol=1e-9,
                    rtol=0.0,
                )

    def test_cache_invalidation_on_cutoff_features_sklearn_and_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = get_model_cache_dir(root)
            meta_path = cache_dir / MODEL_META_FILENAME

            # Populate cache at cutoff GW 12
            with contextlib.redirect_stdout(io.StringIO()):
                fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=True
                )

            # 1) Cutoff GW changes -> retrain
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=13, use_cache=True
                )
            self.assertIn("retrained models (cutoff GW 13)", buf.getvalue())

            # 2) Feature column list changes -> retrain
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols[:-1], cutoff_gw=13, use_cache=True
                )
            self.assertIn("retrained models (cutoff GW 13)", buf.getvalue())

            # Re-prime with full feature_cols at cutoff GW 13
            with contextlib.redirect_stdout(io.StringIO()):
                fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=13, use_cache=True
                )

            # 3) sklearn_version mismatch in meta.json -> retrain
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["sklearn_version"] = "0.0.0-mismatch"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                _, refreshed_meta = fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=13, use_cache=True
                )
            self.assertIn("retrained models (cutoff GW 13)", buf.getvalue())
            self.assertNotEqual(refreshed_meta["sklearn_version"], "0.0.0-mismatch")

            # 4) Training data changes -> retrain
            modified_train = self.train_feat.copy()
            modified_train.loc[modified_train.index[0], "total_points"] += 7.0
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fit_or_load_live_models(
                    root, modified_train, self.feature_cols, cutoff_gw=13, use_cache=True
                )
            self.assertIn("retrained models (cutoff GW 13)", buf.getvalue())

    def test_no_cache_never_writes_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = get_model_cache_dir(root)

            with contextlib.redirect_stdout(io.StringIO()):
                fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=False
                )

            self.assertFalse(cache_dir.exists())

    def test_corrupted_or_missing_cache_triggers_clean_retrain_and_safe_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = get_model_cache_dir(root)

            # Prime valid cache
            with contextlib.redirect_stdout(io.StringIO()):
                fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=True
                )

            # Corrupt a joblib file
            (cache_dir / MODEL_ARTIFACT_FILENAMES[0]).write_bytes(b"NOT_A_VALID_JOBLIB_PAYLOAD")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                bundle, _ = fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=True
                )
            self.assertIn("retrained models (cutoff GW 12)", buf.getvalue())
            self.assertIn("minutes", bundle)

            # Corrupt meta.json
            (cache_dir / MODEL_META_FILENAME).write_text("{corrupt json", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=True
                )
            self.assertIn("retrained models (cutoff GW 12)", buf.getvalue())

            # Delete one model artifact file
            (cache_dir / MODEL_ARTIFACT_FILENAMES[1]).unlink()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fit_or_load_live_models(
                    root, self.train_feat, self.feature_cols, cutoff_gw=12, use_cache=True
                )
            self.assertIn("retrained models (cutoff GW 12)", buf.getvalue())

            # Security check: reject URLs or path traversal
            with self.assertRaises(ValueError):
                _safe_cache_path(cache_dir, "https://example.com/model.joblib")
            with self.assertRaises(ValueError):
                _safe_cache_path(cache_dir, "../outside.joblib")

    def test_ledger_record_writes_model_metadata_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap = {
                "teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}],
                "events": [
                    {"id": 1, "deadline_time": "2026-08-15T10:00:00Z", "finished": True},
                    {"id": 2, "deadline_time": "2026-08-22T10:00:00Z", "finished": False},
                ],
                "elements": [
                    {
                        "id": 10,
                        "first_name": "Bukayo",
                        "second_name": "Saka",
                        "web_name": "Saka",
                        "team": 1,
                        "element_type": 3,
                        "now_cost": 100,
                        "status": "a",
                        "chance_of_playing_next_round": 100,
                        "news": "",
                    }
                ],
            }
            fixtures = [
                {
                    "id": 100,
                    "event": 2,
                    "team_h": 1,
                    "team_a": 2,
                    "finished": False,
                    "kickoff_time": "2026-08-22T14:00:00Z",
                }
            ]
            precomputed = pd.DataFrame(
                [
                    {
                        "player_key": "bukayo saka",
                        "expected_points_total": 6.25,
                        "expected_minutes": 85.0,
                        "last5_baseline": 5.4,
                    }
                ]
            )
            fake_meta = {
                "training_cutoff_gw": 1,
                "trained_at": "2026-08-21T12:00:00+00:00",
                "training_data_hash": "abc123datahash",
                "feature_columns_hash": "def456feathash",
            }
            df = ledger.cmd_record(
                root,
                gw=2,
                bootstrap=bootstrap,
                fixtures=fixtures,
                precomputed_df=precomputed,
                now_utc=datetime(2026, 8, 21, 12, 0, tzinfo=timezone.utc),
                training_cutoff_gw=1,
                model_meta=fake_meta,
            )
            self.assertEqual(int(df.loc[0, "model_cutoff_gw"]), 1)
            self.assertEqual(str(df.loc[0, "model_trained_at"]), "2026-08-21T12:00:00+00:00")
            self.assertEqual(str(df.loc[0, "model_data_hash"]), "abc123datahash")
            self.assertEqual(str(df.loc[0, "model_feature_hash"]), "def456feathash")


if __name__ == "__main__":
    unittest.main()
