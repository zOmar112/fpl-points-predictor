# Stage 7a-2: Multi-Season FPL Simulation (2022-23 to 2025-26)

Walk-forward backtest across `4` seasons (`151` total gameweeks; `OracleAgent` skipped, `RandomValidAgent` run with `50` seeds per season) using the identical `scipy.optimize.milp` engine and FPL rules (no chips).

## Headline Summary

- **Seasons won (`ModelAgent` vs `Last5Agent`):** `ModelAgent` beat `Last5Agent` in **3 / 4** seasons.
- **Pooled net points (`ModelAgent - Last5Agent`, 151 GWs):** mean **+0.424 pts/GW** (total **+64.0 pts** across 4 seasons), 95% bootstrap CI `[-2.510, +3.477]` pts/GW (`[-379.1, +525.0]` total). The 95% bootstrap CI (`[-2.510, +3.477]` pts/GW) **includes 0**, so the pooled net-points difference is not statistically distinguishable from zero.
- **Pooled captain points only (`ModelAgent - Last5Agent`, 2x doubled, 151 GWs):** mean **-3.205 pts/GW** (total **-484.0 pts**), 95% bootstrap CI `[-5.298, -1.112]` pts/GW. The 95% bootstrap CI (`[-5.298, -1.112]` captain pts/GW) excludes 0.

## Per-Season Results (Total Points, Transfers, Hits, Captain Success)

| season | GWs | agent | total points (after hits) | transfers | hits (count / pts) | captain success (raw >= 6) |
| --- | --- | --- | --- | --- | --- | --- |
| 2022-23 | 37 | ModelAgent | 2111.0 | 56 | 20 (-80 pts) | 43.2% (16/37) |
| 2022-23 | 37 | Last5Agent | 2103.0 | 68 | 32 (-128 pts) | 54.1% (20/37) |
| 2022-23 | 37 | NoTransfersAgent | 1814.0 | 0 | 0 (-0 pts) | 62.2% (23/37) |
| 2022-23 | 37 | RandomValidAgent (50 seeds) | 811.0 [530.0, 1063.3] | 0 | 0 (0 pts) | 14.7% |
| 2023-24 | 38 | ModelAgent | 1938.0 | 49 | 12 (-48 pts) | 28.9% (11/38) |
| 2023-24 | 38 | Last5Agent | 2146.0 | 56 | 19 (-76 pts) | 42.1% (16/38) |
| 2023-24 | 38 | NoTransfersAgent | 1741.0 | 0 | 0 (-0 pts) | 47.4% (18/38) |
| 2023-24 | 38 | RandomValidAgent (50 seeds) | 769.1 [410.4, 1057.6] | 0 | 0 (0 pts) | 13.3% |
| 2024-25 | 38 | ModelAgent | 2210.0 | 47 | 10 (-40 pts) | 52.6% (20/38) |
| 2024-25 | 38 | Last5Agent | 2075.0 | 57 | 20 (-80 pts) | 63.2% (24/38) |
| 2024-25 | 38 | NoTransfersAgent | 1688.0 | 0 | 0 (-0 pts) | 39.5% (15/38) |
| 2024-25 | 38 | RandomValidAgent (50 seeds) | 803.9 [490.1, 1094.7] | 0 | 0 (0 pts) | 13.6% |
| 2025-26 | 38 | ModelAgent | 1940.0 | 44 | 7 (-28 pts) | 36.8% (14/38) |
| 2025-26 | 38 | Last5Agent | 1811.0 | 60 | 23 (-92 pts) | 39.5% (15/38) |
| 2025-26 | 38 | NoTransfersAgent | 1510.0 | 0 | 0 (-0 pts) | 34.2% (13/38) |
| 2025-26 | 38 | RandomValidAgent (50 seeds) | 738.1 [450.9, 1124.5] | 0 | 0 (0 pts) | 11.3% |

## ModelAgent vs Last5Agent by Season

| season | GWs | ModelAgent | Last5Agent | season diff | mean diff / GW | 95% CI / GW |
| --- | --- | --- | --- | --- | --- | --- |
| 2022-23 | 37 | 2111.0 | 2103.0 | +8.0 | +0.22 | [-5.35, +6.16] |
| 2023-24 | 38 | 1938.0 | 2146.0 | -208.0 | -5.47 | [-11.06, +0.32] |
| 2024-25 | 38 | 2210.0 | 2075.0 | +135.0 | +3.55 | [-3.11, +9.29] |
| 2025-26 | 38 | 1940.0 | 1811.0 | +129.0 | +3.39 | [-2.66, +8.55] |

## Pooled Paired Comparison: ModelAgent vs Last5Agent (151 Gameweeks)

Bootstrap resampling gameweeks with replacement (`n_bootstrap=1000`, `seed=42`, same style as `src/evaluate.py`).

| metric | point estimate | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| Mean net points diff / GW (Model - Last5) | +0.424 | -2.510 | +3.477 |
| Total net points diff (151 GWs) | +64.0 | -379.1 | +525.0 |

Pooled GW head-to-head: ModelAgent won **76**, Last5Agent won **69**, tied **6**.

## Captain Points Only (Per Season & Pooled)

Captain points are reported doubled (`2x` effective captain raw points, using vice-captain when captain played 0 minutes).

| season | GWs | agent | captain points total (2x) | avg captain pts / GW | captain success (raw >= 6) |
| --- | --- | --- | --- | --- | --- |
| 2022-23 | 37 | ModelAgent | 472 | 12.76 | 43.2% (16/37) |
| 2022-23 | 37 | Last5Agent | 570 | 15.41 | 54.1% (20/37) |
| 2022-23 | 37 | NoTransfersAgent | 500 | 13.51 | 62.2% (23/37) |
| 2022-23 | 37 | RandomValidAgent (50 seeds) | 157.0 [96.9, 214.0] | 4.24 | 14.7% |
| 2023-24 | 38 | ModelAgent | 288 | 7.58 | 28.9% (11/38) |
| 2023-24 | 38 | Last5Agent | 502 | 13.21 | 42.1% (16/38) |
| 2023-24 | 38 | NoTransfersAgent | 504 | 13.26 | 47.4% (18/38) |
| 2023-24 | 38 | RandomValidAgent (50 seeds) | 157.9 [64.3, 238.0] | 4.15 | 13.3% |
| 2024-25 | 38 | ModelAgent | 530 | 13.95 | 52.6% (20/38) |
| 2024-25 | 38 | Last5Agent | 676 | 17.79 | 63.2% (24/38) |
| 2024-25 | 38 | NoTransfersAgent | 454 | 11.95 | 39.5% (15/38) |
| 2024-25 | 38 | RandomValidAgent (50 seeds) | 159.9 [98.8, 240.4] | 4.21 | 13.6% |
| 2025-26 | 38 | ModelAgent | 376 | 9.89 | 36.8% (14/38) |
| 2025-26 | 38 | Last5Agent | 402 | 10.58 | 39.5% (15/38) |
| 2025-26 | 38 | NoTransfersAgent | 380 | 10.00 | 34.2% (13/38) |
| 2025-26 | 38 | RandomValidAgent (50 seeds) | 147.6 [83.8, 223.5] | 3.89 | 11.3% |

| captain metric (Model - Last5) | point estimate | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| Mean captain points diff / GW (2x) | -3.205 | -5.298 | -1.112 |
| Total captain points diff (151 GWs, 2x) | -484.0 | -800.1 | -168.0 |

Pooled captain GW head-to-head: ModelAgent won **54**, Last5Agent won **67**, tied **30**.

## Season-Specific Data Issues & Differences

All four seasons achieved 100% 1-to-1 row alignment between `data/expected_points.parquet` and `data/raw/<season>/merged_gw.csv` (exact `total_points` match = 1.0000). Differences handled identically by the simulation loader:

- **`2022-23`:** 24,957 rows, 778 players, 37 GWs; missing GWs: [7]; blank GWs (missing teams): {8: 6, 12: 2, 25: 4, 28: 6, 32: 4}; DGW player-GWs: 1548; AM rows dropped: 0; duplicate same-fixture rows: 0; non-BGW gap players: 0; mid-season club changes: 27; Last5 NaN→0 rows: 344.
- **`2023-24`:** 28,742 rows, 869 players, 38 GWs; missing GWs: none; blank GWs (missing teams): {2: 2, 17: 2, 18: 2, 26: 4, 29: 12, 34: 1}; DGW player-GWs: 983; AM rows dropped: 0; duplicate same-fixture rows: 0; non-BGW gap players: 4; mid-season club changes: 23; Last5 NaN→0 rows: 298.
- **`2024-25`:** 26,919 rows, 784 players, 38 GWs; missing GWs: none; blank GWs (missing teams): {15: 2, 29: 4, 34: 4}; DGW player-GWs: 364; AM rows dropped: 322; duplicate same-fixture rows: 0; non-BGW gap players: 0; mid-season club changes: 29; Last5 NaN→0 rows: 215.
- **`2025-26`:** 29,338 rows, 841 players, 38 GWs; missing GWs: none; blank GWs (missing teams): {31: 4, 34: 6}; DGW player-GWs: 419; AM rows dropped: 0; duplicate same-fixture rows: 10; non-BGW gap players: 0; mid-season club changes: 27; Last5 NaN→0 rows: 271.

Key cross-season differences:
- **`2022-23` missing GW7:** All GW7 fixtures were postponed (Queen Elizabeth II mourning), leaving 37 playable gameweeks (151 total across 4 seasons, matching `src/evaluate.py`). The simulator iterates existing gameweeks, granting 1 FT rollover per played GW (no phantom GW7 FT).
- **`2023-24` heavy BGW29 & 4 non-BGW gap players:** 12 teams blanked in GW29 (only 8 teams played), and 4 players had isolated missing non-BGW rows; both are handled cleanly by the blank-GW carry-forward rule (A2).
- **`2024-25` AM rows:** 322 Assistant Manager non-player rows were dropped from raw `merged_gw.csv` (matching `src/load_history.py`); other seasons had 0 AM rows.
- **`2025-26` upstream duplicate rows:** 10 duplicate same-fixture rows (Junior Kroupi GW1–9, Ben Gannon-Doak GW1) existed in raw `merged_gw.csv` and were already summed in `expected_points.parquet`; earlier seasons had 0 duplicate same-fixture rows.

## Caveats

- **No Chips:** Wildcard, Free Hit, Bench Boost, and Triple Captain are excluded.
- **1-GW Myopic Horizon:** Transfers optimize only the immediately upcoming gameweek and do not plan ahead for fixture swings, DGWs, or BGWs.
- **ASSUMPTION A1 (Prices):** The dataset's `value` column per GW is treated as the deadline price, with selling price = `purchase + floor((current - purchase)/2)` on rises and `current` on falls; prices are taken from historical CSVs, not live FPL snapshots.
- **Backtest Only:** These results compare internal predictors under simplified rules and do **NOT** prove the agent beats real human FPL managers.
- **Limited Sample:** Even pooled across 4 seasons (`151` GWs), football scoring variance is large; only claims supported by the bootstrap CIs above should be made.
