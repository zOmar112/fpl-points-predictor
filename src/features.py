"""Build strictly pre-deadline rolling and fixture features per player-match."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow running directly as `python src/features.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.load_history import SAME_GAMEWEEK_LEAKAGE_COLUMNS, load_history

ROLL_WINDOWS = (1, 3, 5, 10)
OPPONENT_ROLL_WINDOW = 5

POSITION_TO_CODE = {
    "GK": 0,
    "DEF": 1,
    "MID": 2,
    "FWD": 3,
}

# Mapping from raw match stat column -> output rolling feature prefix.
PLAYER_ROLL_STATS = [
    ("minutes", "minutes"),
    ("starts", "starts"),
    ("total_points", "points"),
    ("goals_scored", "goals"),
    ("assists", "assists"),
    ("shots", "shots"),
]

# Explicit whitelist of allowed model feature columns (all numeric; no raw strings).
FEATURE_COLUMNS: list[str] = [
    "minutes_roll_1",
    "minutes_roll_3",
    "minutes_roll_5",
    "minutes_roll_10",
    "starts_roll_1",
    "starts_roll_3",
    "starts_roll_5",
    "starts_roll_10",
    "points_roll_1",
    "points_roll_3",
    "points_roll_5",
    "points_roll_10",
    "goals_roll_1",
    "goals_roll_3",
    "goals_roll_5",
    "goals_roll_10",
    "assists_roll_1",
    "assists_roll_3",
    "assists_roll_5",
    "assists_roll_10",
    "opp_goals_scored_roll_5",
    "opp_goals_conceded_roll_5",
    "was_home",
    "days_rest",
    "matches_played_count",
    "position_code",
]

# Same-gameweek match stat columns that must NEVER remain as features
# (total_points is kept strictly as the supervised target).
RAW_MATCH_STAT_COLUMNS = (SAME_GAMEWEEK_LEAKAGE_COLUMNS - {"total_points"}) | {"shots"}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the whitelisted FEATURE_COLUMNS present in df."""
    return [c for c in FEATURE_COLUMNS if c in df.columns]


def _build_opponent_rolling_features(
    df: pd.DataFrame, window: int = OPPONENT_ROLL_WINDOW
) -> pd.DataFrame:
    """Compute each team's shifted rolling goals scored/conceded, keyed for opponent join."""
    agg_spec: dict[str, tuple[str, str]] = {}
    if "goals_scored" in df.columns:
        agg_spec["team_goals_scored"] = ("goals_scored", "sum")
    if "goals_conceded" in df.columns:
        # In FPL player rows, each player who played the full match records team goals conceded.
        agg_spec["team_goals_conceded"] = ("goals_conceded", "max")

    if not agg_spec:
        return pd.DataFrame(columns=["season", "gameweek", "date", "opponent"])

    team_matches = (
        df.groupby(["season", "gameweek", "date", "team"], as_index=False)
        .agg(**agg_spec)
        .sort_values(["team", "date"], kind="mergesort")
    )

    if "team_goals_scored" in team_matches.columns:
        team_matches[f"opp_goals_scored_roll_{window}"] = (
            team_matches.groupby("team", sort=False)["team_goals_scored"]
            .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).mean())
        )
    if "team_goals_conceded" in team_matches.columns:
        team_matches[f"opp_goals_conceded_roll_{window}"] = (
            team_matches.groupby("team", sort=False)["team_goals_conceded"]
            .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).mean())
        )

    keep_cols = ["season", "gameweek", "date", "team"] + [
        c for c in team_matches.columns if c.startswith("opp_goals_")
    ]
    return team_matches[keep_cols].rename(columns={"team": "opponent"})


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build leak-free pre-deadline features sorted strictly by kickoff_time (date)."""
    key_col = "player_key" if "player_key" in df.columns else "player_id"
    ordered = df.sort_values(
        [key_col, "date"], kind="mergesort"
    ).reset_index(drop=True)

    player_groups = ordered.groupby(key_col, sort=False)

    # Number of prior matches played by this player (0 for debut).
    ordered["matches_played_count"] = player_groups.cumcount()

    # Days of rest since the player's previous match.
    prev_date = player_groups["date"].shift(1)
    ordered["days_rest"] = (ordered["date"] - prev_date).dt.total_seconds() / 86400.0

    # Per-player rolling averages over past 1, 3, 5, and 10 matches (shifted by 1).
    for raw_col, prefix in PLAYER_ROLL_STATS:
        if raw_col not in ordered.columns:
            continue
        shifted = player_groups[raw_col].shift(1)
        for w in ROLL_WINDOWS:
            ordered[f"{prefix}_roll_{w}"] = (
                shifted.groupby(ordered[key_col], sort=False)
                .rolling(window=w, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

    # Opponent rolling goals scored and conceded (shifted by 1 before joining).
    opp_features = _build_opponent_rolling_features(ordered)
    if len(opp_features.columns) > 4:
        ordered = ordered.merge(
            opp_features,
            on=["season", "gameweek", "date", "opponent"],
            how="left",
        )

    # Encode position as numeric code and was_home as int (0/1).
    ordered["position_code"] = (
        ordered["position"].astype(str).str.upper().map(POSITION_TO_CODE).fillna(-1).astype(int)
    )
    ordered["was_home"] = ordered["was_home"].astype(int)

    # Drop same-gameweek raw match stats so only pre-deadline features + target remain.
    drop_cols = [c for c in RAW_MATCH_STAT_COLUMNS if c in ordered.columns]
    return ordered.drop(columns=drop_cols)


def main() -> int:
    output_path = Path(__file__).resolve().parents[1] / "data" / "features.parquet"
    try:
        history = load_history()
        features = build_features(history)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    print(f"Saved {len(features):,} rows and {len(features.columns)} columns to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
