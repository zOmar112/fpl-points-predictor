# Stage 7a: 2025-26 Full-Season FPL Simulation

Walk-forward backtest over GW1–GW38 of `2025-26` (29,338 player-GW rows, 841 players) using `scipy.optimize.milp` under standard FPL squad, formation, autosub, selling-price, and transfer/hit rules (no chips).

## Headline Summary

`ModelAgent` finished ahead of `Last5Agent` by **+129.0 points** (1940.0 vs 1811.0; mean +3.39 pts/GW, bootstrap 95% CI `[-2.66, +8.55]` pts/GW).

The 95% bootstrap confidence interval **includes 0**, so this single-season difference is not statistically distinguishable from noise.

## Season Results Table

Notes:
- `captain points total (2x)` = sum of doubled points contributed by the effective captain (or vice-captain when captain played 0 minutes).
- `final squad value` reports selling value + bank (`mkt` = market value + bank) at GW38.

| agent | total points (after hits) | hits taken (count / pts) | avg points per GW | best / worst GW | captain points total (2x) | final squad value |
| --- | --- | --- | --- | --- | --- | --- |
| ModelAgent | 1940.0 | 7 (-28 pts) | 51.05 | 87 (GW15) / 27 (GW22) | 376 | £97.6m (mkt £98.3m) |
| Last5Agent | 1811.0 | 23 (-92 pts) | 47.66 | 81 (GW33) / 19 (GW34) | 402 | £99.0m (mkt £99.6m) |
| NoTransfersAgent | 1510.0 | 0 (-0 pts) | 39.74 | 65 (GW38) / 14 (GW17) | 380 | £97.6m (mkt £98.6m) |
| OracleAgent | 3892.0 | 74 (-296 pts) | 102.42 | 152 (GW1) / 70 (GW30) | 1318 | £105.6m (mkt £106.1m) |
| RandomValidAgent (200 seeds) | 721.3 [5th: 369.8, 95th: 1080.1] | 0 (0 pts) | 18.98 [9.73, 28.43] | 42.5 / 5.3 (mean) | 144.7 | £97.9m (mkt £98.1m) |

## Cumulative Net Points Chart

![Cumulative Net Points](simulation_cumulative.png)

Per-GW breakdown saved to [`results/simulation_by_gw.csv`](simulation_by_gw.csv).

## Transfers & Captaincy Activity

| agent | total transfers (GW2–38) | avg transfers / GW | hits count | hit points | captain success rate (raw >= 6 pts) |
| --- | --- | --- | --- | --- | --- |
| ModelAgent | 44 | 1.19 | 7 | -28 | 36.8% (14/38) |
| Last5Agent | 60 | 1.62 | 23 | -92 | 39.5% (15/38) |
| NoTransfersAgent | 0 | 0.00 | 0 | -0 | 34.2% (13/38) |
| OracleAgent | 111 | 3.00 | 74 | -296 | 100.0% (38/38) |
| RandomValidAgent (200 seeds mean) | 0 | 0.00 | 0 | 0 | 11.5% |

- **ModelAgent transfers distribution (GW2–38):** 0 transfers in 0 GWs, 1 in 32, 2 in 3, 3 in 2.
- **Last5Agent transfers distribution (GW2–38):** 0 transfers in 0 GWs, 1 in 22, 2 in 7, 3 in 8.

## Paired Comparison: ModelAgent vs Last5Agent (Per GW)

Bootstrap over 38 paired gameweeks (`n_bootstrap=1000`, `seed=42`, matching `src/evaluate.py`).

| metric | point estimate | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| Mean net points diff / GW (Model - Last5) | +3.395 | -2.658 | +8.553 |
| Total season points diff (Model - Last5) | +129.0 | -101.0 | +325.0 |

GW head-to-head record: ModelAgent won **20**, Last5Agent won **16**, tied **2**.

## Optimizer Thresholds & Rules Used

- Initial budget: £100.0m | Squad: 15 (2 GK, 5 DEF, 5 MID, 3 FWD, max 3 per club).
- GW1 objective: `sum(XI expected points) + 0.1 * sum(bench expected points)`.
- GW2–38 transfer candidates: 0, 1, 2, or 3 transfers (1-GW horizon, captain counted twice). Free transfers roll over up to 5; each extra transfer costs -4 points.
- Gain thresholds over 0-transfer plan: `FREE_TRANSFER_MIN_GAIN = 1.0` per free transfer used and `PAID_TRANSFER_MIN_GAIN = 4.5` per paid transfer (`n_free_used * 1.0 + n_paid * 4.5` raw expected-points gain required).

## Caveats & Assumptions

- **ASSUMPTION A1 (Deadline Prices):** The `value` column in `data/raw/2025-26/merged_gw.csv` (tenths of £m) is treated as each player's buying/selling reference price at that GW's deadline, because `data/expected_points.parquet` does not store `value`, `team`, or actual `minutes` (joined 1-to-1 via `(gameweek, player_key)` using the exact same collision disambiguation as `src/load_history.py`).
- **ASSUMPTION A2 (Blank-GW Carry-Forward & Unavoidable Blanks):** In Blank Gameweeks (`GW31`: 4 blank teams, `GW34`: 6 blank teams), owned players with no row receive `expected=0`, `actual=0`, `minutes=0`, are excluded from the XI whenever a valid 11-player playable formation exists, and carry forward their last known prior-GW `value` and `team` (strictly no future lookahead). If a no-transfer squad cannot form a valid 11-man playable XI (e.g. both GKs blank), the minimum necessary blank player(s) occupy the forced slot(s) with 0 points/minutes.
- **ASSUMPTION A3 (Mid-Season Club Transfers):** 27 players changed clubs mid-season in 2025-26. For transferring agents, if an owned player transfers into a club where the manager already holds 3 players, a mandatory transfer (`k >= 1`) restores `club <= 3`. For no-transfer baselines (`NoTransfersAgent`, `RandomValidAgent`), keeping the existing GW1 squad is allowed as in real FPL.
- **ASSUMPTION A4 (Last5Agent Missing History):** Players with no prior 5-match history (NaN `points_roll_5` in `features.parquet`, 271 rows in 2025-26) receive `0.0` under `Last5Agent` (matching `sum` aggregation in `src/evaluate.py`).
- **ASSUMPTION A5 (Upstream Raw Data Artifact):** `data/raw/2025-26/merged_gw.csv` contains duplicate upstream rows for Junior Kroupi (GW1–9) and Ben Gannon-Doak (GW1), which were already summed into `data/expected_points.parquet`. No existing model/data files were modified.
- **Single Season = Very Noisy:** 38 gameweeks is a tiny sample in high-variance football; wide bootstrap CIs reflect real uncertainty.
- **No Chips:** Wildcard, Free Hit, Bench Boost, and Triple Captain are omitted.
- **1-GW Myopic Horizon:** Transfers only optimize the immediately upcoming GW and do not plan ahead for fixture swings, DGWs, or BGWs.
- **Dataset Prices vs Live FPL:** 2025-26 prices come from the historical dataset rather than live deadline snapshots.
- **Not Proof Against Real Managers:** These backtest results compare internal predictors under simplified rules and do **NOT** prove the agent beats real human FPL managers.
