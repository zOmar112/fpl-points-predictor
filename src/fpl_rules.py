"""FPL game rules, constants, selling-price accounting, validation, and autosubs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Mapping, Sequence

# Budget and squad composition constants (prices stored in integer tenths of £m)
INITIAL_BUDGET_TENTHS: int = 1000  # £100.0m
INITIAL_BUDGET_MILLIONS: float = 100.0
SQUAD_SIZE: int = 15
XI_SIZE: int = 11
BENCH_SIZE: int = 4
BENCH_GK_SIZE: int = 1
BENCH_OUTFIELD_SIZE: int = 3
MAX_PER_CLUB: int = 3

POSITION_ORDER: tuple[str, ...] = ("GK", "DEF", "MID", "FWD")
OUTFIELD_POSITIONS: tuple[str, ...] = ("DEF", "MID", "FWD")

SQUAD_POSITIONS: dict[str, int] = {
    "GK": 2,
    "DEF": 5,
    "MID": 5,
    "FWD": 3,
}

XI_MIN_POSITIONS: dict[str, int] = {
    "GK": 1,
    "DEF": 3,
    "MID": 2,
    "FWD": 1,
}

XI_MAX_POSITIONS: dict[str, int] = {
    "GK": 1,
    "DEF": 5,
    "MID": 5,
    "FWD": 3,
}

# All valid 10-player outfield formations (DEF, MID, FWD)
VALID_OUTFIELD_FORMATIONS: tuple[tuple[int, int, int], ...] = tuple(
    (d, m, f)
    for d in range(XI_MIN_POSITIONS["DEF"], XI_MAX_POSITIONS["DEF"] + 1)
    for m in range(XI_MIN_POSITIONS["MID"], XI_MAX_POSITIONS["MID"] + 1)
    for f in range(XI_MIN_POSITIONS["FWD"], XI_MAX_POSITIONS["FWD"] + 1)
    if d + m + f == XI_SIZE - 1
)

# Transfers and hits
FREE_TRANSFERS_PER_GW: int = 1
GW2_INITIAL_FREE_TRANSFERS: int = 1
MAX_FREE_TRANSFERS: int = 5
HIT_COST: int = 4
MAX_TRANSFERS_PER_GW: int = 3

# Optimizer constants
BENCH_OBJECTIVE_WEIGHT: float = 0.1
FREE_TRANSFER_MIN_GAIN: float = 1.0
PAID_TRANSFER_MIN_GAIN: float = 4.5

# Reporting constants
CAPTAIN_SUCCESS_RAW_THRESHOLD: float = 6.0


@dataclass(frozen=True)
class GameweekScoreResult:
    """Outcome of revealing actual minutes and points for a locked lineup."""

    final_xi: tuple[str, ...]
    subs_in: tuple[str, ...]
    subs_out: tuple[str, ...]
    effective_captain: str | None
    vice_captain_used: bool
    xi_base_points: float
    captain_bonus_points: float
    captain_raw_points: float
    gross_points: float
    hit_points: int
    net_points: float


def selling_price_tenths(purchase_price_tenths: int, current_price_tenths: int) -> int:
    """Compute FPL selling price in tenths of £m.

    Rule:
    - If price rose: purchase_price + floor((current_price - purchase_price) / 2)
      (in tenths of £m, i.e. floored to 0.1m).
    - If price fell or stayed the same: current_price.
    """
    purchase = int(purchase_price_tenths)
    current = int(current_price_tenths)
    if current > purchase:
        return purchase + (current - purchase) // 2
    return current


def selling_price_millions(purchase_price_m: float, current_price_m: float) -> float:
    """Convenience wrapper around `selling_price_tenths` operating in £m."""
    p_tenths = int(round(purchase_price_m * 10))
    c_tenths = int(round(current_price_m * 10))
    return selling_price_tenths(p_tenths, c_tenths) / 10.0


def compute_transfer_hit(n_transfers: int, free_transfers: int) -> int:
    """Return hit points deducted (non-negative multiple of HIT_COST)."""
    if n_transfers < 0:
        raise ValueError(f"n_transfers must be >= 0, got {n_transfers}")
    if free_transfers < 0:
        raise ValueError(f"free_transfers must be >= 0, got {free_transfers}")
    paid_transfers = max(0, int(n_transfers) - int(free_transfers))
    return paid_transfers * HIT_COST


def next_free_transfers(free_transfers: int, n_transfers: int) -> int:
    """Compute free transfers available at the next GW deadline (rolled over, max 5)."""
    if n_transfers < 0 or free_transfers < 0:
        raise ValueError("free_transfers and n_transfers must be non-negative")
    remaining = max(0, int(free_transfers) - int(n_transfers))
    return min(MAX_FREE_TRANSFERS, remaining + FREE_TRANSFERS_PER_GW)


def required_transfer_gain(n_transfers: int, free_transfers: int) -> float:
    """Minimum raw expected-points gain over 0 transfers required to execute a plan.

    Each free transfer requires > FREE_TRANSFER_MIN_GAIN (1.0 xPts);
    each paid transfer requires > PAID_TRANSFER_MIN_GAIN (4.5 xPts, i.e. 4.0 hit + 0.5 margin).
    """
    if n_transfers <= 0:
        return 0.0
    n_free_used = min(int(n_transfers), int(free_transfers))
    n_paid = max(0, int(n_transfers) - int(free_transfers))
    return n_free_used * FREE_TRANSFER_MIN_GAIN + n_paid * PAID_TRANSFER_MIN_GAIN


def is_valid_xi_formation(positions: Sequence[str]) -> bool:
    """Return True iff the given 11 player positions form a legal FPL starting XI."""
    if len(positions) != XI_SIZE:
        return False
    counts = Counter(positions)
    for pos in POSITION_ORDER:
        c = counts.get(pos, 0)
        if c < XI_MIN_POSITIONS[pos] or c > XI_MAX_POSITIONS[pos]:
            return False
    return sum(counts[p] for p in POSITION_ORDER) == XI_SIZE


def validate_squad(
    squad_ids: Sequence[str],
    positions_by_id: Mapping[str, str],
    teams_by_id: Mapping[str, str],
    bank_tenths: int,
    purchase_prices_tenths: Mapping[str, int] | None = None,
    check_club_limit: bool = True,
    max_initial_budget_tenths: int | None = None,
) -> None:
    """Validate 15-player squad size, positions, club limit, and non-negative bank."""
    if len(squad_ids) != SQUAD_SIZE:
        raise ValueError(f"Squad must have {SQUAD_SIZE} players, got {len(squad_ids)}")
    if len(set(squad_ids)) != SQUAD_SIZE:
        raise ValueError("Squad contains duplicate players")

    pos_counts = Counter(positions_by_id[p] for p in squad_ids)
    for pos, required in SQUAD_POSITIONS.items():
        actual = pos_counts.get(pos, 0)
        if actual != required:
            raise ValueError(f"Squad position {pos} requires {required}, got {actual}")

    if check_club_limit:
        club_counts = Counter(teams_by_id[p] for p in squad_ids)
        violations = {c: n for c, n in club_counts.items() if n > MAX_PER_CLUB}
        if violations:
            raise ValueError(f"Squad exceeds max {MAX_PER_CLUB} per club: {violations}")

    if bank_tenths < 0:
        raise ValueError(f"Negative bank balance: {bank_tenths / 10.0:.1f}m")

    if purchase_prices_tenths is not None and max_initial_budget_tenths is not None:
        total_purchase = sum(int(purchase_prices_tenths[p]) for p in squad_ids)
        if total_purchase + bank_tenths > max_initial_budget_tenths:
            raise ValueError(
                f"Initial squad cost + bank ({(total_purchase + bank_tenths) / 10.0:.1f}m) "
                f"exceeds budget ({max_initial_budget_tenths / 10.0:.1f}m)"
            )


def validate_lineup(
    squad_ids: Iterable[str],
    xi_ids: Sequence[str],
    bench_gk_id: str,
    bench_outfield_ids: Sequence[str],
    captain_id: str,
    vice_captain_id: str,
    positions_by_id: Mapping[str, str],
) -> None:
    """Validate starting XI, bench ordering, formation, and captain/vice-captain."""
    squad_set = set(squad_ids)
    xi_set = set(xi_ids)
    bench_out_set = set(bench_outfield_ids)

    if len(xi_ids) != XI_SIZE or len(xi_set) != XI_SIZE:
        raise ValueError(f"Starting XI must have {XI_SIZE} unique players, got {len(xi_ids)}")
    if len(bench_outfield_ids) != BENCH_OUTFIELD_SIZE or len(bench_out_set) != BENCH_OUTFIELD_SIZE:
        raise ValueError(
            f"Bench outfield must have {BENCH_OUTFIELD_SIZE} unique players, got {len(bench_outfield_ids)}"
        )
    if positions_by_id[bench_gk_id] != "GK":
        raise ValueError(f"Bench GK must have position GK, got {positions_by_id[bench_gk_id]}")
    if any(positions_by_id[p] == "GK" for p in bench_outfield_ids):
        raise ValueError("Outfield bench cannot contain a GK")

    combined = xi_set | {bench_gk_id} | bench_out_set
    if len(combined) != SQUAD_SIZE or combined != squad_set:
        raise ValueError("XI + bench must form an exact partition of the 15-player squad")

    if not is_valid_xi_formation([positions_by_id[p] for p in xi_ids]):
        raise ValueError(
            f"Invalid XI formation: {Counter(positions_by_id[p] for p in xi_ids)}"
        )

    if captain_id not in xi_set:
        raise ValueError(f"Captain {captain_id} is not in the starting XI")
    if vice_captain_id not in xi_set:
        raise ValueError(f"Vice-captain {vice_captain_id} is not in the starting XI")
    if captain_id == vice_captain_id:
        raise ValueError("Captain and vice-captain must be distinct players")


def apply_autosubs(
    xi_ids: Sequence[str],
    bench_gk_id: str,
    bench_outfield_ids: Sequence[str],
    positions_by_id: Mapping[str, str],
    actual_minutes: Mapping[str, int],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Apply official FPL autosub rules in strict bench order.

    Rules:
    - Bench GK replaces starting GK iff starting GK played 0 min and bench GK played > 0 min.
    - Non-playing outfield starters (0 min) are replaced by playing bench outfielders (> 0 min)
      in strict bench priority order [b1, b2, b3], skipping any bench player whose inclusion
      would violate valid XI formation constraints (min 3 DEF, min 2 MID, min 1 FWD).
    """
    gk_starters = [p for p in xi_ids if positions_by_id[p] == "GK"]
    if len(gk_starters) != 1:
        raise ValueError(f"Expected 1 starting GK, got {len(gk_starters)}")
    starting_gk = gk_starters[0]
    outfield_starters = [p for p in xi_ids if positions_by_id[p] != "GK"]

    subs_in: list[str] = []
    subs_out: list[str] = []

    # 1. Goalkeeper substitution
    final_gk = starting_gk
    if actual_minutes.get(starting_gk, 0) == 0 and actual_minutes.get(bench_gk_id, 0) > 0:
        final_gk = bench_gk_id
        subs_in.append(bench_gk_id)
        subs_out.append(starting_gk)

    # 2. Outfield substitutions in strict lexicographic priority order of bench_outfield_ids
    playing_out = [p for p in outfield_starters if actual_minutes.get(p, 0) > 0]
    non_playing_out = [p for p in outfield_starters if actual_minutes.get(p, 0) == 0]
    bench_list = list(bench_outfield_ids)

    if not non_playing_out:
        return (final_gk, *outfield_starters), tuple(subs_in), tuple(subs_out)

    # Enumerate subsets of bench_outfield in strict lexicographic priority:
    # (1,1,1) > (1,1,0) > (1,0,1) > (1,0,0) > (0,1,1) > (0,1,0) > (0,0,1) > (0,0,0)
    n_bench = len(bench_list)
    n_non_play = len(non_playing_out)

    best_outfield: list[str] | None = None
    best_in: list[str] = []
    best_out: list[str] = []

    for mask in range((1 << n_bench) - 1, -1, -1):
        chosen_bench = [bench_list[i] for i in range(n_bench) if (mask >> (n_bench - 1 - i)) & 1]
        if len(chosen_bench) > n_non_play:
            continue
        if any(actual_minutes.get(b, 0) <= 0 for b in chosen_bench):
            continue

        # Must drop exactly len(chosen_bench) non-playing outfield starters.
        k_drop = len(chosen_bench)
        found_drop: tuple[str, ...] | None = None
        for dropped in combinations(non_playing_out, k_drop):
            dropped_set = set(dropped)
            kept_non_play = [p for p in non_playing_out if p not in dropped_set]
            candidate_xi = [final_gk, *playing_out, *kept_non_play, *chosen_bench]
            if is_valid_xi_formation([positions_by_id[p] for p in candidate_xi]):
                found_drop = dropped
                break

        if found_drop is not None:
            dropped_set = set(found_drop)
            kept_non_play = [p for p in non_playing_out if p not in dropped_set]
            best_outfield = [*playing_out, *kept_non_play, *chosen_bench]
            best_in = chosen_bench
            best_out = list(found_drop)
            break

    if best_outfield is None:
        # Should never happen if initial XI formation is valid (mask=0 always valid)
        best_outfield = list(outfield_starters)

    subs_in.extend(best_in)
    subs_out.extend(best_out)
    final_xi = (final_gk, *best_outfield)
    return final_xi, tuple(subs_in), tuple(subs_out)


def score_gameweek(
    xi_ids: Sequence[str],
    bench_gk_id: str,
    bench_outfield_ids: Sequence[str],
    captain_id: str,
    vice_captain_id: str,
    positions_by_id: Mapping[str, str],
    actual_minutes: Mapping[str, int],
    actual_points: Mapping[str, float],
    hit_points: int = 0,
) -> GameweekScoreResult:
    """Apply autosubs and captain/vice-captain doubling, returning full GW scoring breakdown."""
    final_xi, subs_in, subs_out = apply_autosubs(
        xi_ids=xi_ids,
        bench_gk_id=bench_gk_id,
        bench_outfield_ids=bench_outfield_ids,
        positions_by_id=positions_by_id,
        actual_minutes=actual_minutes,
    )

    xi_base = float(sum(float(actual_points.get(p, 0.0)) for p in final_xi))

    # Captaincy resolution: if captain plays 0 minutes, vice-captain gets x2.
    effective_captain: str | None
    vice_used = False
    if actual_minutes.get(captain_id, 0) > 0:
        effective_captain = captain_id
    elif actual_minutes.get(vice_captain_id, 0) > 0:
        effective_captain = vice_captain_id
        vice_used = True
    else:
        effective_captain = None

    cap_raw = float(actual_points.get(effective_captain, 0.0)) if effective_captain else 0.0
    cap_bonus = cap_raw  # Second copy of captain's points (total captain contribution = 2 * cap_raw)
    gross = xi_base + cap_bonus
    net = gross - float(hit_points)

    return GameweekScoreResult(
        final_xi=final_xi,
        subs_in=subs_in,
        subs_out=subs_out,
        effective_captain=effective_captain,
        vice_captain_used=vice_used,
        xi_base_points=xi_base,
        captain_bonus_points=cap_bonus,
        captain_raw_points=cap_raw,
        gross_points=gross,
        hit_points=int(hit_points),
        net_points=net,
    )
