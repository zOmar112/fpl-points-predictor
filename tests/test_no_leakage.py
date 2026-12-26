"""Tests proving baseline features never leak same-match or future data."""

from __future__ import annotations

import unittest

import pandas as pd

from src.baseline import compute_baseline_predictions
from src.features import FEATURE_COLUMNS, RAW_MATCH_STAT_COLUMNS, build_features, get_feature_columns
from src.load_history import SAME_GAMEWEEK_LEAKAGE_COLUMNS, load_history, load_player_aliases, make_player_key


class TestNoSameMatchLeakage(unittest.TestCase):
    def _make_sample_history(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "season": ["2023-24"] * 5,
                "gameweek": [1, 2, 3, 4, 5],
                "date": pd.to_datetime(
                    [
                        "2023-08-12T14:00:00Z",
                        "2023-08-19T14:00:00Z",
                        "2023-08-26T14:00:00Z",
                        "2023-09-02T14:00:00Z",
                        "2023-09-16T14:00:00Z",
                    ]
                ),
                "player_id": ["salah"] * 5,
                "player_name": ["Mohamed Salah"] * 5,
                "position": ["MID"] * 5,
                "team": ["Liverpool"] * 5,
                "opponent": ["Chelsea", "Bournemouth", "Newcastle", "Aston Villa", "Wolves"],
                "was_home": [False, True, False, True, False],
                "minutes": [77, 86, 90, 90, 90],
                "total_points": [5.0, 5.0, 5.0, 8.0, 10.0],
            }
        )

    def test_row_never_uses_own_match_or_future_points(self) -> None:
        base_df = self._make_sample_history()
        base_preds = compute_baseline_predictions(base_df)

        # First match has no prior history -> NaN.
        self.assertTrue(pd.isna(base_preds.loc[0, "baseline_pred"]))

        # Perturb match 3 (index 2, GW3) and all later matches drastically.
        perturbed_df = base_df.copy()
        perturbed_df.loc[2:, "total_points"] = [999.0, 999.0, 999.0]
        perturbed_preds = compute_baseline_predictions(perturbed_df)

        # Predictions for rows 0, 1, and 2 (the perturbed GW3 row itself) must be identical.
        pd.testing.assert_series_equal(
            base_preds.loc[:2, "baseline_pred"],
            perturbed_preds.loc[:2, "baseline_pred"],
        )

        # Only subsequent match (index 3, GW4) should reflect the perturbed GW3 points.
        self.assertNotEqual(
            base_preds.loc[3, "baseline_pred"],
            perturbed_preds.loc[3, "baseline_pred"],
        )

    def test_unsorted_input_still_prevents_leakage(self) -> None:
        base_df = self._make_sample_history()
        shuffled_df = base_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

        preds_ordered = compute_baseline_predictions(base_df).reset_index(drop=True)
        preds_shuffled = compute_baseline_predictions(shuffled_df).reset_index(drop=True)

        pd.testing.assert_frame_equal(preds_ordered, preds_shuffled)


class TestFeaturesNoLeakage(unittest.TestCase):
    def _make_two_team_history(self) -> pd.DataFrame:
        dates = pd.to_datetime(
            [
                "2023-08-12T14:00:00Z",
                "2023-08-19T14:00:00Z",
                "2023-08-26T14:00:00Z",
                "2023-09-02T14:00:00Z",
            ]
        )
        salah = pd.DataFrame(
            {
                "season": ["2023-24"] * 4,
                "gameweek": [1, 2, 3, 4],
                "date": dates,
                "player_id": ["salah"] * 4,
                "player_name": ["Mohamed Salah"] * 4,
                "position": ["MID"] * 4,
                "team": ["Liverpool"] * 4,
                "opponent": ["Chelsea", "Arsenal", "Chelsea", "Arsenal"],
                "was_home": [False, True, True, False],
                "minutes": [77, 86, 90, 90],
                "starts": [1.0, 1.0, 1.0, 1.0],
                "goals_scored": [0.0, 1.0, 1.0, 2.0],
                "assists": [1.0, 0.0, 1.0, 0.0],
                "goals_conceded": [1.0, 1.0, 0.0, 2.0],
                "shots": [3.0, 5.0, 4.0, 6.0],
                "total_points": [5.0, 8.0, 10.0, 15.0],
            }
        )
        saka = pd.DataFrame(
            {
                "season": ["2023-24"] * 4,
                "gameweek": [1, 2, 3, 4],
                "date": dates,
                "player_id": ["saka"] * 4,
                "player_name": ["Bukayo Saka"] * 4,
                "position": ["MID"] * 4,
                "team": ["Arsenal"] * 4,
                "opponent": ["Forest", "Liverpool", "Fulham", "Liverpool"],
                "was_home": [True, False, True, True],
                "minutes": [90, 90, 90, 90],
                "starts": [1.0, 1.0, 1.0, 1.0],
                "goals_scored": [1.0, 0.0, 1.0, 1.0],
                "assists": [0.0, 1.0, 0.0, 1.0],
                "goals_conceded": [1.0, 2.0, 2.0, 1.0],
                "shots": [4.0, 2.0, 3.0, 5.0],
                "total_points": [8.0, 5.0, 7.0, 10.0],
            }
        )
        return pd.concat([salah, saka], ignore_index=True)

    def test_changing_own_match_stats_does_not_change_row_features(self) -> None:
        base_df = self._make_two_team_history()
        base_feat = build_features(base_df)

        # Raw same-match stats must not exist in feature output.
        self.assertTrue(RAW_MATCH_STAT_COLUMNS.isdisjoint(base_feat.columns))

        # Perturb Salah's GW3 (and GW4) and Saka's GW3 stats in the same fixture.
        perturbed_df = base_df.copy()
        gw3_plus = perturbed_df["gameweek"] >= 3
        for col in ["minutes", "starts", "goals_scored", "assists", "goals_conceded", "shots", "total_points"]:
            perturbed_df.loc[gw3_plus, col] = 99.0

        perturbed_feat = build_features(perturbed_df)

        feature_cols = [
            c for c in base_feat.columns
            if c not in {"season", "gameweek", "date", "player_id", "player_name", "position", "team", "opponent", "total_points"}
        ]

        # All rows up to and including GW3 must have identical feature values.
        base_up_to_gw3 = base_feat[base_feat["gameweek"] <= 3][feature_cols].reset_index(drop=True)
        pert_up_to_gw3 = perturbed_feat[perturbed_feat["gameweek"] <= 3][feature_cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(base_up_to_gw3, pert_up_to_gw3)

        # GW4 features must change because GW3 is now in the past for GW4.
        base_gw4 = base_feat[base_feat["gameweek"] == 4][feature_cols].reset_index(drop=True)
        pert_gw4 = perturbed_feat[perturbed_feat["gameweek"] == 4][feature_cols].reset_index(drop=True)
        self.assertFalse(base_gw4.equals(pert_gw4))

    def test_shuffled_input_produces_identical_features(self) -> None:
        base_df = self._make_two_team_history()
        shuffled_df = base_df.sample(frac=1.0, random_state=7).reset_index(drop=True)

        feat_ordered = build_features(base_df).reset_index(drop=True)
        feat_shuffled = build_features(shuffled_df).reset_index(drop=True)
        pd.testing.assert_frame_equal(feat_ordered, feat_shuffled)

    def test_all_same_gameweek_leakage_columns_stripped_and_isolated(self) -> None:
        base_df = self._make_two_team_history()
        # Populate every column in SAME_GAMEWEEK_LEAKAGE_COLUMNS.
        for col in SAME_GAMEWEEK_LEAKAGE_COLUMNS:
            if col not in base_df.columns:
                base_df[col] = 1.0

        base_feat = build_features(base_df)

        # None of the 34 non-target same-gameweek columns may remain in feature output.
        non_target_leak_cols = SAME_GAMEWEEK_LEAKAGE_COLUMNS - {"total_points"}
        self.assertTrue(non_target_leak_cols.isdisjoint(base_feat.columns))

        # Perturb all 35 same-gameweek columns from GW3 onward.
        perturbed_df = base_df.copy()
        gw3_plus = perturbed_df["gameweek"] >= 3
        for col in SAME_GAMEWEEK_LEAKAGE_COLUMNS:
            perturbed_df.loc[gw3_plus, col] = 777.0

        perturbed_feat = build_features(perturbed_df)
        feature_cols = [
            c for c in base_feat.columns
            if c not in {"season", "gameweek", "date", "player_id", "player_key", "player_name", "position", "team", "opponent", "total_points"}
        ]
        pd.testing.assert_frame_equal(
            base_feat[base_feat["gameweek"] <= 3][feature_cols].reset_index(drop=True),
            perturbed_feat[perturbed_feat["gameweek"] <= 3][feature_cols].reset_index(drop=True),
        )

    def test_rolling_features_follow_kickoff_time_not_gameweek_number(self) -> None:
        # Simulate missing GW 7 and a rescheduled GW 6 played AFTER GW 8.
        df = pd.DataFrame(
            {
                "season": ["2022-23"] * 3,
                "gameweek": [6, 8, 9],
                "date": pd.to_datetime(
                    [
                        "2022-10-10T19:00:00Z",  # GW 6 rescheduled AFTER GW 8
                        "2022-10-01T14:00:00Z",  # GW 8 played first
                        "2022-10-15T14:00:00Z",  # GW 9 played last
                    ]
                ),
                "player_key": ["salah|MID"] * 3,
                "player_id": ["salah|MID"] * 3,
                "player_name": ["Mohamed Salah"] * 3,
                "position": ["MID"] * 3,
                "team": ["Liverpool"] * 3,
                "opponent": ["Chelsea", "Brighton", "Arsenal"],
                "was_home": [False, True, True],
                "minutes": [90, 90, 90],
                "total_points": [12.0, 2.0, 8.0],
            }
        )
        feat = build_features(df)
        # First match chronologically is GW 8 (2022-10-01) -> no prior points.
        self.assertEqual(feat.loc[0, "gameweek"], 8)
        self.assertTrue(pd.isna(feat.loc[0, "points_roll_1"]))
        # Second match chronologically is GW 6 (2022-10-10) -> sees GW 8's 2.0 points.
        self.assertEqual(feat.loc[1, "gameweek"], 6)
        self.assertEqual(feat.loc[1, "points_roll_1"], 2.0)

    def test_player_key_normalization_and_aliases(self) -> None:
        aliases = load_player_aliases()
        self.assertEqual(make_player_key("José_Sá_123", aliases=aliases), "jose sa")
        self.assertEqual(make_player_key("Ferdi Kadıoğlu", aliases=aliases), "ferdi kadioglu")
        self.assertEqual(
            make_player_key("Mitoma Kaoru", aliases=aliases),
            make_player_key("Kaoru Mitoma", aliases=aliases),
        )

    def test_no_feature_column_is_string(self) -> None:
        base_df = self._make_two_team_history()
        feat = build_features(base_df)
        used_cols = get_feature_columns(feat)
        self.assertGreater(len(used_cols), 0)
        for col in used_cols:
            self.assertIn(col, FEATURE_COLUMNS)
            self.assertFalse(
                pd.api.types.is_string_dtype(feat[col]) or pd.api.types.is_object_dtype(feat[col]),
                f"Feature column '{col}' must not be a string/object dtype (got {feat[col].dtype})",
            )
        self.assertIn("position_code", used_cols)
        self.assertNotIn("position", FEATURE_COLUMNS)

    def test_no_am_rows_remain_after_loading(self) -> None:
        history = load_history()
        self.assertEqual(int((history["position"] == "AM").sum()), 0)


if __name__ == "__main__":
    unittest.main()
