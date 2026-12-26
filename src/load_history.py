"""Load historical FPL gameweek data from vaastav/Fantasy-Premier-League CSVs."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

ELEMENT_TYPE_TO_POSITION = {
    1: "GK",
    2: "DEF",
    3: "MID",
    4: "FWD",
}

# Columns allowed for the match being predicted (pre-deadline schedule/identity).
ALLOWED_MATCH_COLUMNS = {
    "position",
    "team",
    "opponent_team",
    "was_home",
    "kickoff_time",
}

# Same-gameweek columns that must NEVER be used as features for that match
# (only allowed inside shift(1) lagged rolling features).
SAME_GAMEWEEK_LEAKAGE_COLUMNS = {
    "xP",
    "minutes",
    "starts",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "saves",
    "bonus",
    "bps",
    "influence",
    "creativity",
    "threat",
    "ict_index",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
    "yellow_cards",
    "red_cards",
    "own_goals",
    "penalties_missed",
    "penalties_saved",
    "tackles",
    "recoveries",
    "clearances_blocks_interceptions",
    "defensive_contribution",
    "total_points",
    "team_a_score",
    "team_h_score",
    "selected",
    "transfers_in",
    "transfers_out",
    "transfers_balance",
    "value",
}

OUTPUT_COLUMNS = [
    "season",
    "gameweek",
    "date",
    "player_key",
    "player_id",
    "player_name",
    "position",
    "team",
    "opponent",
    "was_home",
    "minutes",
    "total_points",
]

# Optional historical match stat columns used only inside shift(1) rolling features.
OPTIONAL_STAT_COLUMNS = [
    "goals_scored",
    "assists",
    "goals_conceded",
    "starts",
    "shots",
]


_TRANSLIT_MAP = str.maketrans(
    {
        "ı": "i",
        "İ": "I",
        "ø": "o",
        "Ø": "O",
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "ß": "ss",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "ð": "d",
        "Ð": "D",
        "þ": "th",
        "Þ": "TH",
    }
)


def normalize_player_name(name: str) -> str:
    """Normalize a player's name across vaastav seasons (ASCII, lowercase, single spaces)."""
    cleaned = re.sub(r"_\d+$", "", str(name).strip())
    cleaned = cleaned.replace("_", " ").translate(_TRANSLIT_MAP)
    cleaned = unicodedata.normalize("NFKD", cleaned).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def load_player_aliases(aliases_path: Path | None = None) -> dict[str, str]:
    """Load reviewed player name aliases from data/player_aliases.csv."""
    if aliases_path is None:
        aliases_path = Path(__file__).resolve().parents[1] / "data" / "player_aliases.csv"
    if not aliases_path.is_file():
        return {}
    df = pd.read_csv(aliases_path)
    return {
        normalize_player_name(a): normalize_player_name(c)
        for a, c in zip(df["alias"], df["canonical"])
    }


def make_player_key(name: str, aliases: dict[str, str] | None = None) -> str:
    """Create a cross-season player_key from normalized name (with reviewed aliases)."""
    norm = normalize_player_name(name)
    if aliases:
        return aliases.get(norm, norm)
    return norm


def _find_merged_gw_path(season_dir: Path) -> Path | None:
    """Locate merged_gw.csv inside a vaastav season directory."""
    candidates = [
        season_dir / "gws" / "merged_gw.csv",
        season_dir / "merged_gw.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_team_lookup(season_dir: Path) -> dict[int, str]:
    """Load optional teams.csv to map opponent_team IDs to team names."""
    teams_path = season_dir / "teams.csv"
    if not teams_path.is_file():
        return {}
    teams_df = pd.read_csv(teams_path)
    if "id" in teams_df.columns and "name" in teams_df.columns:
        return dict(zip(teams_df["id"], teams_df["name"]))
    return {}


def _load_position_lookup(season_dir: Path) -> dict[int, str]:
    """Load optional players_raw.csv to resolve position when absent in merged_gw."""
    players_path = season_dir / "players_raw.csv"
    if not players_path.is_file():
        return {}
    players_df = pd.read_csv(players_path)
    if "id" in players_df.columns and "element_type" in players_df.columns:
        return {
            int(pid): ELEMENT_TYPE_TO_POSITION[int(etype)]
            for pid, etype in zip(players_df["id"], players_df["element_type"])
            if int(etype) in ELEMENT_TYPE_TO_POSITION
        }
    return {}


def _load_single_season(
    season_dir: Path,
    aliases: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load and normalize one season's merged_gw.csv into the standard schema."""
    gw_path = _find_merged_gw_path(season_dir)
    if gw_path is None:
        raise FileNotFoundError(
            f"Could not find gws/merged_gw.csv or merged_gw.csv in {season_dir}"
        )

    raw = pd.read_csv(gw_path, low_memory=False)
    season_name = season_dir.name

    gw_col = "GW" if "GW" in raw.columns else ("round" if "round" in raw.columns else None)
    if gw_col is None:
        raise ValueError(f"Missing 'GW' or 'round' column in {gw_path}")

    required = ["name", "kickoff_time", "opponent_team", "was_home", "minutes", "total_points"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {gw_path}")

    if "position" in raw.columns:
        positions = raw["position"].astype(str).str.upper().replace({"GKP": "GK"})
    elif "element" in raw.columns:
        pos_lookup = _load_position_lookup(season_dir)
        if not pos_lookup:
            raise ValueError(f"Missing 'position' column and players_raw.csv in {season_dir}")
        positions = raw["element"].map(pos_lookup)
    else:
        raise ValueError(f"Cannot determine player position in {gw_path}")

    teams = raw["team"].astype(str) if "team" in raw.columns else pd.Series("UNKNOWN", index=raw.index)

    team_lookup = _load_team_lookup(season_dir)
    if team_lookup and pd.api.types.is_numeric_dtype(raw["opponent_team"]):
        opponents = raw["opponent_team"].map(team_lookup).fillna(raw["opponent_team"].astype(str))
    else:
        opponents = raw["opponent_team"].astype(str)

    player_keys = [make_player_key(name, aliases=aliases) for name in raw["name"]]

    clean = pd.DataFrame(
        {
            "season": season_name,
            "gameweek": pd.to_numeric(raw[gw_col], errors="raise").astype(int),
            "date": pd.to_datetime(raw["kickoff_time"], utc=True, errors="raise"),
            "player_key": player_keys,
            "player_id": player_keys,
            "player_name": raw["name"].astype(str),
            "position": positions,
            "team": teams,
            "opponent": opponents,
            "was_home": raw["was_home"].astype(bool),
            "minutes": pd.to_numeric(raw["minutes"], errors="raise").astype(int),
            "total_points": pd.to_numeric(raw["total_points"], errors="raise").astype(float),
        }
    )

    if "element" in raw.columns:
        clean["_element"] = raw["element"]

    for col in OPTIONAL_STAT_COLUMNS:
        if col in raw.columns:
            clean[col] = pd.to_numeric(raw[col], errors="coerce").fillna(0.0)

    # Drop non-player Assistant Manager ('AM') rows (2024-25 chip entries).
    am_mask = clean["position"] == "AM"
    n_am = int(am_mask.sum())
    print(f"[{season_name}] Dropped {n_am} AM (Assistant Manager) rows.")
    if n_am > 0:
        clean = clean.loc[~am_mask].reset_index(drop=True)

    return clean


def _disambiguate_same_season_collisions(df: pd.DataFrame) -> pd.DataFrame:
    """If two different elements share a player_key in the same season, append team."""
    if "_element" not in df.columns:
        return df

    counts = df.groupby(["season", "player_key"])["_element"].nunique()
    colliding_keys = set(counts[counts > 1].index.get_level_values("player_key"))
    if colliding_keys:
        mask = df["player_key"].isin(colliding_keys)
        df.loc[mask, "player_key"] = (
            df.loc[mask, "player_key"] + "|" + df.loc[mask, "team"].str.strip().str.lower()
        )
        df.loc[mask, "player_id"] = df.loc[mask, "player_key"]

    return df.drop(columns=["_element"])


def load_history(raw_dir: Path | None = None, aliases_path: Path | None = None) -> pd.DataFrame:
    """Load all season CSVs from data/raw/ sorted by player_key and kickoff_time."""
    if raw_dir is None:
        raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_dir}. "
            "Place vaastav season folders (e.g. data/raw/2023-24/merged_gw.csv) there."
        )

    season_dirs = sorted(
        d for d in raw_dir.iterdir()
        if d.is_dir() and _find_merged_gw_path(d) is not None
    )
    if not season_dirs:
        raise FileNotFoundError(
            f"No vaastav season folders with merged_gw.csv found in {raw_dir}. "
            "Expected layout: data/raw/<season>/merged_gw.csv"
        )

    aliases = load_player_aliases(aliases_path)
    frames = [_load_single_season(season_dir, aliases=aliases) for season_dir in season_dirs]
    combined = pd.concat(frames, ignore_index=True)
    combined = _disambiguate_same_season_collisions(combined)

    # Sort deterministically by player_key and kickoff_time (date), not gameweek number.
    combined = combined.sort_values(
        ["player_key", "date"], kind="mergesort"
    ).reset_index(drop=True)
    return combined


def run_data_audit(raw_dir: Path | None = None) -> None:
    """Print Stage 3c data audit: player_key matching, missing GWs, and 2025-26 def_contrib."""
    if raw_dir is None:
        raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"

    season_dirs = sorted(
        d for d in raw_dir.iterdir()
        if d.is_dir() and _find_merged_gw_path(d) is not None
    )
    if not season_dirs:
        raise FileNotFoundError(f"No season folders found in {raw_dir}")

    aliases = load_player_aliases()
    raw_frames = []
    for sdir in season_dirs:
        gw_path = _find_merged_gw_path(sdir)
        raw = pd.read_csv(gw_path, low_memory=False)
        raw["season"] = sdir.name
        raw["pos_norm"] = raw["position"].astype(str).str.upper().replace({"GKP": "GK"})
        raw["player_key"] = [make_player_key(n, aliases=aliases) for n in raw["name"]]
        if "element" in raw.columns:
            raw["_element"] = raw["element"]
        raw_frames.append(raw)

    all_raw = pd.concat(raw_frames, ignore_index=True)
    all_raw = _disambiguate_same_season_collisions(all_raw)

    print("=== Stage 3c Data Audit Report ===")
    print(f"Seasons loaded: {sorted(all_raw['season'].unique())}")
    print(f"Same-gameweek leakage columns guarded: {len(SAME_GAMEWEEK_LEAKAGE_COLUMNS)}")

    if "element" in all_raw.columns:
        ambig = all_raw.groupby(["season", "player_key"])["element"].nunique()
        ambig_pairs = ambig[ambig > 1]
        print(f"\nAmbiguous (season, player_key) pairs (>1 element ID): {len(ambig_pairs)}")
        for (season, key), count in ambig_pairs.items():
            print(f"  - {season}: {key} ({count} element IDs)")

    print("\nCross-season player_key continuity:")
    seen_keys: set[str] = set()
    for season in sorted(all_raw["season"].unique()):
        s_df = all_raw[all_raw["season"] == season]
        s_keys = set(s_df["player_key"])
        gws = sorted(s_df["GW"].dropna().unique().tolist()) if "GW" in s_df.columns else []
        missing_gws = sorted(set(range(1, 39)) - set(gws)) if gws else []
        if not seen_keys:
            print(
                f"  - {season}: {len(s_keys)} keys (first season), "
                f"{len(s_df):,} rows, missing GWs={missing_gws}"
            )
        else:
            matched = len(s_keys & seen_keys)
            unmatched = len(s_keys - seen_keys)
            print(
                f"  - {season}: {len(s_keys)} keys (matched={matched}, unmatched={unmatched}), "
                f"{len(s_df):,} rows, missing GWs={missing_gws}"
            )
        seen_keys |= s_keys

    df25 = all_raw[all_raw["season"] == "2025-26"]
    if not df25.empty and "defensive_contribution" in df25.columns:
        print("\n2025-26 defensive_contribution formula & threshold audit:")
        checks = [
            ("DEF", ["tackles", "clearances_blocks_interceptions"], 10),
            ("MID", ["tackles", "clearances_blocks_interceptions", "recoveries"], 12),
            ("FWD", ["tackles", "clearances_blocks_interceptions", "recoveries"], 12),
        ]
        for pos, cols, thr in checks:
            sub = df25[df25["pos_norm"] == pos]
            calc = sub[cols].sum(axis=1)
            exact_rate = (sub["defensive_contribution"] == calc).mean()
            max_diff = (sub["defensive_contribution"] - calc).abs().max()
            all_thr_rate = (sub["defensive_contribution"] >= thr).mean()
            played_thr_rate = (sub.loc[sub["minutes"] > 0, "defensive_contribution"] >= thr).mean()
            print(
                f"  - {pos} (n={len(sub):,}): exact_match={exact_rate:.2%}, "
                f"max_abs_diff={max_diff:.1f}, threshold>={thr}: "
                f"{all_thr_rate:.2%} all rows / {played_thr_rate:.2%} played (minutes>0)"
            )


if __name__ == "__main__":
    run_data_audit()
