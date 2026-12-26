# Stage 7a-3: Captain Diagnosis & Rule Selection

Diagnosis of why `ModelAgent` trailed `Last5Agent` on captain points across `2022-23`–`2025-26` (`151` GWs), followed by a pre-registered 4-rule comparison (`R0`, `R1`, `R2`, `R3`) with strict chronological selection (`2022-23` + `2023-24`) and holdout evaluation (`2024-25` + `2025-26`). Squad selection, transfers, and starting XI are kept 100% identical across all 4 rules.

---

## Part 1: Diagnosis (`ModelAgent` vs `Last5Agent`, All 4 Seasons, 151 GWs)

### 1.1 Captain Position Distribution, Price, Expected vs Actual Points, Minutes & XI Rank

Metrics below evaluate the **chosen captain** at deadline (plus `mean eff raw` with vice-captain fallback when the chosen captain played 0 minutes). `XI rank` ranks the 11 chosen starters by actual points (`1` = highest scorer in XI, `11` = lowest).

| metric | ModelAgent (R0) | Last5Agent |
| --- | --- | --- |
| Gameweeks | 151 | 151 |
| Position: GK | 12 (7.9%) | 1 (0.7%) |
| Position: DEF | 3 (2.0%) | 23 (15.2%) |
| Position: MID | 44 (29.1%) | 78 (51.7%) |
| Position: FWD | 92 (60.9%) | 49 (32.5%) |
| Mean captain price (£m) | £7.81m | £9.25m |
| Mean model expected points (`expected_points_total`) | 7.241 | 5.170 |
| Mean chosen captain actual raw points | 5.305 | 6.377 |
| Mean effective captain raw points (after VC fallback) | 5.517 | 7.119 |
| Captain played 0 minutes | 8/151 (5.3%) | 12/151 (7.9%) |
| Captain played < 60 minutes (includes 0 min) | 18/151 (11.9%) | 20/151 (13.2%) |
| Captain played 1–59 minutes | 10/151 (6.6%) | 8/151 (5.3%) |
| Mean rank of captain among XI by actual points (1=best, 11=worst) | 5.22 (median 5.0) | 4.80 (median 4.5) |
| Captain was #1 actual scorer in XI | 14.6% | 24.5% |
| Captain was in top 3 actual scorers in XI | 30.5% | 40.4% |

### 1.2 Model Captain Bias (`expected_points_total - actual_raw_points`) by Position

| position | n | mean price (£m) | mean expected (model) | mean actual raw | mean bias (expected - actual) |
| --- | --- | --- | --- | --- | --- |
| GK | 12 | £4.83m | 6.547 | 2.750 | +3.797 |
| DEF | 3 | £5.37m | 9.002 | 5.333 | +3.668 |
| MID | 44 | £8.08m | 7.674 | 7.341 | +0.333 |
| FWD | 92 | £8.16m | 7.067 | 4.663 | +2.404 |
| ALL | 151 | £7.81m | 7.241 | 5.305 | +1.936 |

### 1.3 Agreement & Disagreement (`ModelAgent` vs `Last5Agent`)

- **Cross-agent captain agreement (`ModelAgent` captain == `Last5Agent` captain):** **17 / 151** GWs (**11.3%**); disagreed in **134** GWs (**88.7%**).
- **When `ModelAgent` and `Last5Agent` chose different captains (`n = 134` GWs):**
  - `ModelAgent` chosen captain mean actual raw points: **4.963** (effective raw w/ VC: **5.194**; 2x: **10.39**).
  - `Last5Agent` chosen captain mean actual raw points: **6.172** (effective raw w/ VC: **6.993**; 2x: **13.99**).
- **Same-XI check (`R0` vs `R1` inside `ModelAgent`'s identical XI):** agreed in **39 / 151** GWs (**25.8%**); disagreed in **112** GWs (**74.2%**).
  - On those **112** disagreeing GWs (same XI): `R0` (model top pick) mean actual raw = **4.527** vs `R1` (Last5 top pick in XI) mean actual raw = **5.402**.

---

## Part 2: Candidate Captain Rules (Fixed in Advance)

- **`R0`:** Current rule: highest `expected_points_total` within XI
- **`R1`:** Highest `points_roll_5` (last-5 average) within XI
- **`R2`:** Highest average of `expected_points_total` rank and `points_roll_5` rank within XI (ties by `expected_points_total`)
- **`R3`:** Highest `expected_points_total` among XI players in top 20% price of their position that GW (fallback to R0)
- Vice-captain = second best under the same rule (fallback to `R0` if `R3` has fewer than 2 qualifying XI players).
- Squad, transfers, and starting XI are identical across `R0`, `R1`, `R2`, and `R3`.

---

## Part 3: Selection Protocol (`2022-23` + `2023-24`) & Holdout Evaluation (`2024-25` + `2025-26`)

### Headline Result

Selection seasons (`2022-23` + `2023-24`) chose **`R1`**. On the holdout seasons (`2024-25` + `2025-26`, 76 GWs), `R1` changed captain points (2x) by **`+0.132` pts/GW** (95% CI `[-2.211, +2.526]`) and ModelAgent total points by **`+5.0` pts** (`+0.066` pts/GW, 95% CI `[-1.106, +1.263]`). Because the 95% holdout bootstrap CI **includes 0** (or is negative), we do **NOT** claim statistically significant improvement on holdout.

### 3.1 Selection Split (`2022-23` + `2023-24`, 75 GWs — USED FOR RULE SELECTION)

| rule | GWs | mean captain pts / GW (2x) | mean captain raw / GW | total captain pts (2x) | captain success (raw >= 6) | ModelAgent total net pts |
| --- | --- | --- | --- | --- | --- | --- |
| R0 | 75 | 10.133 | 5.067 | 760 | 36.0% | 4049.0 |
| R1 **(SELECTED)** | 75 | 12.827 | 6.413 | 962 | 42.7% | 4150.0 |
| R2 | 75 | 12.560 | 6.280 | 942 | 44.0% | 4140.0 |
| R3 | 75 | 10.827 | 5.413 | 812 | 41.3% | 4075.0 |

### 3.2 Holdout Evaluation (`2024-25` + `2025-26`, 76 GWs — NOT USED FOR SELECTION)

Paired bootstrap over the `76` holdout gameweeks (`n_bootstrap=1000`, `seed=42`). Note: because XI and transfers are identical across rules, the net total-points change equals the effective captain bonus change (`1x` raw captain diff = half of `2x` captain pts diff).

| rule vs R0 (holdout 76 GWs) | captain 2x diff / GW | captain 2x 95% CI / GW | ModelAgent total pts diff (holdout) | net pts diff / GW | net pts 95% CI / GW |
| --- | --- | --- | --- | --- | --- |
| R1 **(SELECTED)** - R0 | +0.132 | [-2.211, +2.526] | +5.0 | +0.066 | [-1.106, +1.263] |
| R2 - R0 | +0.316 | [-1.659, +2.395] | +12.0 | +0.158 | [-0.829, +1.198] |
| R3 - R0 | -0.526 | [-2.080, +0.763] | -20.0 | -0.263 | [-1.040, +0.382] |

**Holdout total-points effect for selected rule (`R1` vs `R0`):**
- `2024-25` (HOLDOUT): `R1` = **2228.0** vs `R0` = **2210.0** (diff **`+18.0` pts**)
- `2025-26` (HOLDOUT): `R1` = **1927.0** vs `R0` = **1940.0** (diff **`-13.0` pts**)
- Combined holdout (`2024-25` + `2025-26`): `R1` = **4155.0** vs `R0` = **4150.0** (diff **`+5.0` pts**)

### 3.3 Full Transparency Table: All 4 Rules Across All 4 Seasons

Selection seasons (`2022-23`, `2023-24`) are marked `SELECTION`; holdout seasons (`2024-25`, `2025-26`) are marked `HOLDOUT`. The rule selected on the selection split (`R1`) is highlighted in bold.

| season (split) | rule | GWs | captain pts (2x) | avg captain pts / GW (2x) | captain success (raw >= 6) | ModelAgent total net pts |
| --- | --- | --- | --- | --- | --- | --- |
| 2022-23 (SELECTION) | R0 | 37 | 472 | 12.76 | 43.2% (16/37) | 2111.0 |
| 2022-23 (SELECTION) |  **R1** | 37 | 534 | 14.43 | 45.9% (17/37) | 2142.0 |
| 2022-23 (SELECTION) | R2 | 37 | 534 | 14.43 | 48.6% (18/37) | 2142.0 |
| 2022-23 (SELECTION) | R3 | 37 | 508 | 13.73 | 51.4% (19/37) | 2129.0 |
| 2023-24 (SELECTION) | R0 | 38 | 288 | 7.58 | 28.9% (11/38) | 1938.0 |
| 2023-24 (SELECTION) |  **R1** | 38 | 428 | 11.26 | 39.5% (15/38) | 2008.0 |
| 2023-24 (SELECTION) | R2 | 38 | 408 | 10.74 | 39.5% (15/38) | 1998.0 |
| 2023-24 (SELECTION) | R3 | 38 | 304 | 8.00 | 31.6% (12/38) | 1946.0 |
| 2024-25 (HOLDOUT) | R0 | 38 | 530 | 13.95 | 52.6% (20/38) | 2210.0 |
| 2024-25 (HOLDOUT) |  **R1** | 38 | 566 | 14.89 | 50.0% (19/38) | 2228.0 |
| 2024-25 (HOLDOUT) | R2 | 38 | 562 | 14.79 | 52.6% (20/38) | 2226.0 |
| 2024-25 (HOLDOUT) | R3 | 38 | 482 | 12.68 | 42.1% (16/38) | 2186.0 |
| 2025-26 (HOLDOUT) | R0 | 38 | 376 | 9.89 | 36.8% (14/38) | 1940.0 |
| 2025-26 (HOLDOUT) |  **R1** | 38 | 350 | 9.21 | 26.3% (10/38) | 1927.0 |
| 2025-26 (HOLDOUT) | R2 | 38 | 368 | 9.68 | 26.3% (10/38) | 1936.0 |
| 2025-26 (HOLDOUT) | R3 | 38 | 384 | 10.11 | 34.2% (13/38) | 1944.0 |

## Caveats

- Only 2 holdout seasons (`76` GWs) are available; captaincy has extreme right-tail variance, so confidence intervals are wide.
- Same simulation caveats apply (no chips, 1-GW transfer horizon, price assumption A1, dataset prices rather than live snapshots, backtest only).
