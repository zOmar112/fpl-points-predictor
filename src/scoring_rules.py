"""FPL 2026/27 scoring rules configuration (verified against official FPL rules page).

All FPL scoring constants live strictly in this module. Never hardcode point
values elsewhere in the codebase.
"""

from __future__ import annotations

SEASON_RULES_VERSION = "2026/27"

# Appearance points: 1 point for 1-59 minutes (up to 60), 2 points for 60+ minutes.
APPEARANCE_THRESHOLD_MINUTES = 60
APPEARANCE_UP_TO_60_POINTS = 1
APPEARANCE_OVER_60_POINTS = 2

# Goal points by position.
GOAL_POINTS: dict[str, int] = {
    "GK": 10,
    "DEF": 6,
    "MID": 5,
    "FWD": 4,
}

# Assist points (all positions).
ASSIST_POINTS = 3

# Clean sheet points by position.
CLEAN_SHEET_POINTS: dict[str, int] = {
    "GK": 4,
    "DEF": 4,
    "MID": 1,
    "FWD": 0,
}

# Saves: +1 per 3 saves.
SAVES_PER_POINT = 3
SAVE_POINTS = 1

# Penalty save: +5.
PENALTY_SAVED_POINTS = 5

# Goals conceded: -1 for every 2 goals conceded (GK and DEF only).
GOALS_CONCEDED_STEP = 2
GOALS_CONCEDED_POINTS: dict[str, int] = {
    "GK": -1,
    "DEF": -1,
    "MID": 0,
    "FWD": 0,
}

# Disciplinary, missed penalty, and own goal.
PENALTY_MISSED_POINTS = -2
YELLOW_CARD_POINTS = -1
RED_CARD_POINTS = -3
OWN_GOAL_POINTS = -2

# Bonus points (top 3 BPS per match).
BONUS_POINTS_SCALE: tuple[int, int, int] = (3, 2, 1)

# Defensive contribution: exists ONLY from season 2025-26 onward (never applied earlier).
# +2 points at 10 actions for DEF and 12 actions for MID/FWD, maximum 2 per match.
# Goalkeepers (GK) are excluded (confirm with user).
DEFENSIVE_CONTRIBUTION_START_SEASON = "2025-26"
DEFENSIVE_CONTRIBUTION_POINTS = 2
DEFENSIVE_CONTRIBUTION_MAX_POINTS = 2
DEFENSIVE_CONTRIBUTION_THRESHOLDS: dict[str, int] = {
    "DEF": 10,
    "MID": 12,
    "FWD": 12,
}
DEFENSIVE_CONTRIBUTION_ACTION_COLS: dict[str, list[str]] = {
    "DEF": ["tackles", "clearances_blocks_interceptions"],
    "MID": ["tackles", "clearances_blocks_interceptions", "recoveries"],
    "FWD": ["tackles", "clearances_blocks_interceptions", "recoveries"],
}
