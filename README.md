# fpl-points-predictor

A time-aware machine learning pipeline that predicts each Fantasy Premier League (FPL) player's expected points per fixture using only data available before the gameweek deadline.

## Key Findings

All figures below are taken directly from [`results/results.md`](results/results.md), [`results/minutes_results.md`](results/minutes_results.md), [`results/simulation_multiseason.md`](results/simulation_multiseason.md), and [`results/captain_analysis.md`](results/captain_analysis.md).

1. **Lower point-prediction error than the last-5 baseline:** Across `2022-23`–`2025-26` active rows (`n = 60,247`, `151` GWs), `FullPipeline` reaches RMSE `2.6503` (MAE `1.7667`) vs `Last5Baseline` RMSE `2.8255` (MAE `1.8801`), a gameweek block-bootstrap difference of **`-0.1752`** (95% CI `[-0.1915, -0.1574]`; all rows `n = 108,828`: `-0.1291`, 95% CI `[-0.1409, -0.1161]`).
2. **Minutes modeling drives most of the accuracy gain:** Replacing the 3-class `HistGBM` minutes model (`ALL_TEST` log loss `0.4837`, expected-minutes RMSE `22.4443` vs `Last5ClassShare` `0.6331` / `26.6017`) with `minutes_roll_5` (`NoMinutesModel`) raises active-rows RMSE from `2.6503` to `2.7570` (`FullPipeline - NoMinutesModel` = **`-0.1067`**, 95% CI `[-0.1155, -0.0983]`).
3. **Full-season simulation shows no statistically distinguishable net-points edge over `Last5Agent`:** Across 4 seasons (`151` GWs, no chips, 1-GW horizon), `ModelAgent` beat `Last5Agent` in `3 / 4` seasons (`+64.0` total net points), with a pooled mean difference of **`+0.424` pts/GW** and 95% bootstrap CI **`[-2.510, +3.477]`** pts/GW (includes `0`).
4. **Captaincy is a significant weakness, and post-hoc XI captain rules did not fix it on holdout:** `ModelAgent` trailed `Last5Agent` on doubled captain points in all `4 / 4` seasons (pooled **`-3.205` pts/GW**, `-484.0` total, 95% CI **`[-5.298, -1.112]`**). Diagnosis points to over-prediction at the top of the distribution (mean chosen-captain bias `+1.936` raw pts: `GK` `+3.797`, `FWD` `+2.404`, `MID` `+0.333`) and cheaper captains/squads (mean captain price `£7.81m` vs `Last5Agent`'s `£9.25m`). Among 4 pre-registered captain rules (`R0`–`R3`), `R1` won the `2022-23`/`2023-24` selection split, but on the `2024-25`/`2025-26` holdout (`76` GWs) it changed captain points by `+0.132` pts/GW (95% CI `[-2.211, +2.526]`) and total net points by `+5.0` (`+0.066` pts/GW, 95% CI `[-1.106, +1.263]`), showing no statistically significant improvement.
5. **Fewer transfer hits:** Because expected-points predictions fluctuate less than raw 5-match averages, `ModelAgent` took fewer paid hits in every season (`20, 12, 10, 7` hits costing `-80, -48, -40, -28` pts across `2022-23`–`2025-26`) than `Last5Agent` (`32, 19, 20, 23` hits costing `-128, -76, -80, -92` pts), offsetting part of its captaincy deficit.

## Problem

Predicting FPL points per fixture is noisy and prone to data leakage: post-match columns (`minutes`, `goals_scored`, `bps`, `ict_index`, `xP`, post-match `value`) are only known after kickoff, and random splits leak future form into past predictions. This repository enforces strict chronological ordering by `kickoff_time` with `shift(1)` rolling windows and expanding-window evaluation by season against a last-5 points average baseline.

## Data

- **Historical multi-season gameweek data (`data/raw/`):** `vaastav/Fantasy-Premier-League` `merged_gw.csv` files loaded via `src/load_history.py`, with reviewed name aliases (`data/player_aliases.csv`), same-season multi-element collision disambiguation by team, and Assistant Manager (`AM`) non-player rows dropped.
- **Live pre-deadline snapshots (`data/snapshots/`):** Daily cached snapshots from the official FPL API (`bootstrap-static` and `fixtures`) retaining pre-deadline fields (`news`, `news_added`, `chance_of_playing_next_round`, `now_cost`, `selected_by_percent`, `status`, `form`) via `src/snapshot.py`.

## Method

1. **Baseline (`src/baseline.py`):** Predicts each player's points as the mean of their last 5 matches (`points_roll_5`, shifted by one).
2. **Pre-deadline features (`src/features.py`):** Explicit numeric `FEATURE_COLUMNS` whitelist built strictly in `kickoff_time` order (`shift(1)` rolling windows over past matches, opponent rolling goals scored and conceded, `was_home`, `days_rest`, `matches_played_count`, and encoded `position_code`).
3. **Minutes model (`src/minutes_model.py`):** Expanding-window `HistGradientBoostingClassifier` across 3 classes (`0`, `1-59`, `60+` minutes) producing class probabilities and `expected_minutes`.
4. **Event models & scoring (`src/event_models.py`, `src/scoring_rules.py`):** Per-position `HistGradientBoosting` models for goals per 90, assists per 90, clean sheet probability, `other_points` per 90 (bonus, goals conceded, saves, cards, own goals, penalties), and 2025-26 defensive contribution (`DirectClassifier`), converted via `src/scoring_rules.py` into `expected_points_total` and summed across double-gameweek fixtures without summing probabilities.
5. **Evaluation (`src/evaluate.py`):** Compares `Last5Baseline`, `FullPipeline` (`expected_points_total`), and `NoMinutesModel` (`minutes_roll_5`) on identical player-gameweek rows across test seasons `2022-23`, `2023-24`, `2024-25`, and `2025-26` (`151` gameweeks).

## Results

All numbers below are copied directly from [results/results.md](results/results.md).

### 1. Main Evaluation: Active Rows (`minutes_roll_5 > 0`, `n = 60,247`)

| predictor | n | rmse | mae |
| --- | --- | --- | --- |
| Last5Baseline | 60247 | 2.8255 | 1.8801 |
| FullPipeline | 60247 | 2.6503 | 1.7667 |
| NoMinutesModel | 60247 | 2.7570 | 1.9210 |

- Gameweek block bootstrap (`151` blocks, `1000` resamples), `FullPipeline - Last5Baseline` RMSE difference: `-0.1752` (95% CI: `[-0.1915, -0.1574]`).
- Secondary `all_rows` sample (`n = 108,828`): `FullPipeline` RMSE `1.9995` / MAE `1.0415` vs `Last5Baseline` RMSE `2.1286` / MAE `1.0693` (RMSE difference `-0.1291`, 95% CI `[-0.1409, -0.1161]`).

### 2. Minutes Model Contribution (`NoMinutesModel` Ablation, Active Rows)

Replacing the minutes model with `minutes_roll_5` (`NoMinutesModel`) yields RMSE `2.7570` and MAE `1.9210` (worse MAE than `Last5Baseline`'s `1.8801`):

| comparison | rmse_diff | ci_95_low | ci_95_high | n_blocks | n_bootstrap |
| --- | --- | --- | --- | --- | --- |
| FullPipeline - Last5Baseline | -0.1752 | -0.1915 | -0.1574 | 151 | 1000 |
| NoMinutesModel - Last5Baseline | -0.0685 | -0.0835 | -0.0516 | 151 | 1000 |
| FullPipeline - NoMinutesModel | -0.1067 | -0.1155 | -0.0983 | 151 | 1000 |

### 3. Ranking Metrics, Captain Regret, and `5+` Bucket (Active Rows)

| predictor | gameweeks | mean_gw_spearman_60plus | precision_at_10 | captain_regret_per_gw |
| --- | --- | --- | --- | --- |
| Last5Baseline | 151 | 0.1800 | 0.1252 | 11.1854 |
| FullPipeline | 151 | 0.2056 | 0.1318 | 12.2384 |
| NoMinutesModel | 151 | 0.1775 | 0.1311 | 11.8477 |

`5+` actual points bucket (`n = 9487`, active rows):
- `Last5Baseline`: RMSE `5.6336`, MAE `4.7700`
- `FullPipeline`: RMSE `5.6642`, MAE `4.8689`
- `NoMinutesModel`: RMSE `5.6127`, MAE `4.7742`

Gameweek block bootstrap (`FullPipeline - Last5Baseline`, active rows):

| metric | diff_full_minus_baseline | ci_95_low | ci_95_high | n_blocks | n_bootstrap |
| --- | --- | --- | --- | --- | --- |
| mean_gw_spearman_60plus | 0.0256 | 0.0090 | 0.0413 | 151 | 1000 |
| precision_at_10 | 0.0066 | -0.0093 | 0.0212 | 151 | 1000 |
| captain_regret_per_gw | 1.0530 | 0.0129 | 2.0861 | 151 | 1000 |
| bucket_5plus_rmse | 0.0306 | -0.0152 | 0.0750 | 151 | 1000 |

### 4. Bias by Position (Active Rows)

| predictor | position | n | mean_pred | mean_actual | bias |
| --- | --- | --- | --- | --- | --- |
| Last5Baseline | GK | 3832 | 2.7147 | 2.5736 | 0.1412 |
| Last5Baseline | DEF | 21081 | 1.9147 | 1.8541 | 0.0606 |
| Last5Baseline | MID | 28119 | 2.1559 | 2.0991 | 0.0568 |
| Last5Baseline | FWD | 7215 | 2.3981 | 2.3281 | 0.0700 |
| FullPipeline | GK | 3832 | 2.5768 | 2.5736 | 0.0032 |
| FullPipeline | DEF | 21081 | 1.8134 | 1.8541 | -0.0408 |
| FullPipeline | MID | 28119 | 2.1801 | 2.0991 | 0.0810 |
| FullPipeline | FWD | 7215 | 2.4946 | 2.3281 | 0.1666 |
| NoMinutesModel | GK | 3832 | 2.8207 | 2.5736 | 0.2471 |
| NoMinutesModel | DEF | 21081 | 2.0124 | 1.8541 | 0.1583 |
| NoMinutesModel | MID | 28119 | 2.3711 | 2.0991 | 0.2720 |
| NoMinutesModel | FWD | 7215 | 2.6558 | 2.3281 | 0.3277 |

### Where `FullPipeline` Does Not Beat `Last5Baseline`

- **Captain regret per gameweek:** `FullPipeline` is worse (`12.2384` vs `11.1854`, difference `+1.0530`, 95% CI `[0.0129, 2.0861]`).
- **`5+` actual points bucket:** `FullPipeline` has higher RMSE (`5.6642` vs `5.6336`, difference `+0.0306`, 95% CI `[-0.0152, 0.0750]`) and higher MAE (`4.8689` vs `4.7700`).
- **Precision@10:** Point estimate is slightly higher (`0.1318` vs `0.1252`), but the 95% CI (`[-0.0093, 0.0212]`) includes zero.
- **Position bias on `MID` and `FWD`:** `FullPipeline` has larger positive bias than `Last5Baseline` on `MID` (`0.0810` vs `0.0568`) and `FWD` (`0.1666` vs `0.0700`).

## Simulation

Walk-forward full-season FPL backtests across `2022-23` through `2025-26` (`151` gameweeks; `2022-23` has 37 GWs due to postponed GW7) using `src/simulate.py` and `src/fpl_rules.py` (`scipy.optimize.milp`, 1-GW transfer horizon, 0–3 transfers per GW, no chips). Full details are in [results/simulation_multiseason.md](results/simulation_multiseason.md) and the single-season `2025-26` breakdown (including `OracleAgent` and cumulative chart) is in [results/simulation.md](results/simulation.md).

### Per-Season Backtest Results (`2022-23` to `2025-26`)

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

- **Pooled net points (`ModelAgent - Last5Agent`, `151` GWs, `1000` bootstrap resamples):** `ModelAgent` finished ahead in `3 / 4` seasons (`+64.0` total pts), with mean difference **`+0.424` pts/GW** and 95% CI **`[-2.510, +3.477]`** pts/GW. Because the 95% CI includes `0`, overall season score is **not** statistically distinguishable from `Last5Agent`.
- **Pooled captain points only (`2x` doubled, `151` GWs):** `ModelAgent` trailed `Last5Agent` in all `4 / 4` seasons (`-484.0` total captain pts, mean **`-3.205` pts/GW**, 95% CI **`[-5.298, -1.112]`**), consistent with the worse `captain_regret_per_gw` observed in offline evaluation.

### Simulation Caveats

- **No chips:** Wildcard, Free Hit, Bench Boost, and Triple Captain are omitted.
- **1-GW horizon:** Transfers optimize only the immediately upcoming gameweek and do not plan ahead for fixture swings, DGWs, or BGWs.
- **Price assumption (A1):** The dataset's `value` column for each GW is treated as the deadline price (taken from historical CSVs, not live snapshots), with selling price floored to half of any price rise (`0.1m` increments).
- **Backtest only:** Results compare internal predictors under simplified rules and do **not** prove the agent beats real human FPL managers.

## Play along (forward test)

`src/play_live.py` runs a virtual FPL paper team (plus two identical-rule shadow teams: `last5` and `notransfers`) for the remainder of `2026-27`, logging every decision **before** the gameweek deadline and settling strictly **after** the gameweek finishes (`events[N].finished == true`).

### Weekly Loop
1. **Initialize once (before starting GW deadline):**
   ```bash
   python src/play_live.py init --agent model --refresh
   python src/play_live.py init --agent last5
   python src/play_live.py init --agent notransfers
   ```
   Saves initial 15-man squads to git-tracked `live_state/state.json`, `live_state/shadow_last5.json`, and `live_state/shadow_notransfers.json`.
2. **Decide (strictly BEFORE the GW deadline):**
   ```bash
   python src/play_live.py decide --agent model --refresh
   python src/play_live.py decide --agent last5
   python src/play_live.py decide --agent notransfers
   ```
   Refuses if the API `deadline_time` has passed or if a decision file already exists. Writes append-only, immutable logs to `results/live_log/decision_gw<N>.json` (and shadow equivalents) and does **not** modify `live_state/*.json`. Commit the decision JSON files to git before the deadline for a verifiable forward-test timestamp.
3. **Settle (strictly AFTER the GW finishes):**
   ```bash
   python src/play_live.py settle <N> --agent model
   python src/play_live.py settle <N> --agent last5
   python src/play_live.py settle <N> --agent notransfers
   ```
   Fetches actual points/minutes from `/api/event/<N>/live/`, replays the exact logged decision (autosubs, captain/vice fallback, hits, DGW sums, BGWs), updates `live_state/*.json`, and writes `results/live_log/settle_gw<N>.json`.
4. **Status (and optional comparison against a public FPL entry ID):**
   ```bash
   python src/play_live.py status
   python src/play_live.py status --entry-id <FPL_TEAM_ID>
   ```
   Prints per-GW and cumulative points vs. both shadow teams and the FPL average (`events[].average_entry_score`), adds a bootstrap 95% CI vs. `Last5` shadow once at least 8 GWs are settled, and can also be viewed in the **Play Along** tab of `streamlit run src/app.py`.

### Rules & Caveats
- **Identical rules to backtest:** £100.0m starting budget, 2/5/5/3 squad, max 3 per club, 1-GW transfer horizon (0–3 transfers, 1.0 xPts free threshold, 4.5 xPts paid threshold, max 5 banked FTs, half-profit selling price rounded down to £0.1m), captain rule `R0`, formation-preserving autosubs, and unavailable players (`status` in `i/s/u` or `chance_of_playing == 0`) excluded from the XI.
- **Honesty caveats:** This is a **paper team** not linked to any real FPL account, with **no chips** and a **short sample** (`Few gameweeks = mostly noise`).

## Live dashboard

A zero-build static dashboard (`docs/index.html`, `docs/style.css`, `docs/app.js`, Chart.js) publishes the pre-deadline prediction ledger (`src/ledger.py`), live forward accuracy, and play-along paper-team results via GitHub Pages.

- **GitHub Pages URL:** `https://zOmar112.github.io/fpl-points-predictor/`
- **Enable GitHub Pages:** in your repository go to **Settings > Pages > Build and deployment > Source: Deploy from a branch > Branch: `main` > Folder: `/docs` > Save** (`docs/.nojekyll` is included).
- **Weekly update workflow:** follow the exact pre-deadline and post-GW command order in [scripts/weekly.md](scripts/weekly.md) (`ledger.py record` → `play_live.py decide` → `export_site_data.py` → commit/push before deadline; `play_live.py settle` → `ledger.py score` → `ledger.py summary` → `export_site_data.py` → commit/push after GW).
- **Privacy:** `src/export_site_data.py` never exports any real FPL `entry_id` or real-team points into `docs/data/`.

## Automation

The weekly forward-test routine is automated via [`src/auto_weekly.py`](src/auto_weekly.py) and [`.github/workflows/weekly.yml`](.github/workflows/weekly.yml) using only the default `GITHUB_TOKEN` (no extra secrets required).

- **How it works:** GitHub Actions runs `python src/auto_weekly.py` every 2 hours (`cron: "17 */2 * * *"`) and on manual `workflow_dispatch`, caching pip dependencies, `data/raw/`, `data/live_cache/`, and `models/live/`:
  - **Pre-deadline (`5 min < T <= 6 hours` and `results/live_log/ledger_gw<N>.csv` missing):** records the GW `N` ledger (`--refresh`), initializes any missing `live_state/*.json` files (`model`, `last5`, `notransfers`), locks immutable pre-deadline decisions for any agent without a GW `N` decision file, and exports `docs/data/`.
  - **Post-gameweek (for every finished GW `G` with an unsettled decision or unscored ledger):** runs `play_live.py settle`, `ledger.py score`, `ledger.py summary`, and `export_site_data.py`.
  - **Otherwise:** prints a status line and exits `0` with no changes. Existing log files are never overwritten or deleted; if any step fails, execution stops immediately with a non-zero exit code. Commits and pushes run only when files under `docs/data/`, `live_state/`, or `results/live_log/` changed (`auto: weekly update GW <N>`).
- **Enable GitHub Actions write permissions:** go to **Settings > Actions > General > Workflow permissions**, select **Read and write permissions**, and click **Save**.
- **Trigger a manual run:** go to the **Actions** tab, select **Weekly FPL Automation**, and click **Run workflow**.
- **Test locally with `--dry-run`:**
  ```bash
  python src/auto_weekly.py --dry-run
  python src/auto_weekly.py --dry-run --now 2026-12-29T13:00:00Z
  ```
- **Warning:** GitHub Actions `schedule` (`cron`) triggers can be delayed under load (sometimes 15–60+ minutes), and **the first run must be checked manually** to confirm the FPL API accepts requests from GitHub runners, workflow permissions succeed, and outputs commit before the deadline.
- **Fallback if the FPL API blocks GitHub runners:** run the manual weekly commands in [scripts/weekly.md](scripts/weekly.md) locally, or schedule `python src/auto_weekly.py` every 2 hours on your own machine with **Windows Task Scheduler** (followed by `git add docs/data live_state results/live_log && git commit && git push`).

## Limitations and Future Work

### Limitations
- **Historical scope:** Only four test seasons (`2022-23`, `2023-24`, `2024-25`, `2025-26`) are evaluated, and historical data ends at `2025-26`.
- **Single-season defensive contribution training:** Defensive contribution (`DirectClassifier`) is trained on a single season (`2025-26`) because the required action columns do not exist in earlier seasons.
- **Weak `1-59` minutes class & top-end positive bias:** The `1-59` minutes class has low recall (`0.2489` overall), and the pipeline over-predicts `MID` (`bias = 0.0810`), `FWD` (`bias = 0.1666`), and especially top-ranked captain picks (`+1.936` raw pts mean bias; worse `captain_regret_per_gw` than `Last5Baseline`).
- **Simulation simplifications:** Single-gameweek transfer horizon (myopic), no chips (Wildcard, Free Hit, Bench Boost, Triple Captain), and price/selling-price assumptions (Assumption A1: historical dataset `value` treated as GW deadline price rather than live deadline snapshots).
- **Experimental live serving (`src/predict.py`, `src/api.py`, `src/app.py`):** Live next-GW prediction is wired to the full causal ML pipeline (combining `2021-22`–`2025-26` CSVs with cached `2026-27` FPL API gameweeks and scaling probabilities by pre-deadline availability), and served via FastAPI (`src/api.py`) and Streamlit (`src/app.py`). Fitted live models are cached locally in `models/live/` (gitignored, recreated automatically whenever the latest finished GW, feature list, training data hash, or scikit-learn version changes; override with `--retrain` or `--no-cache`), while target-GW features are rebuilt fresh on every run. However, this stack is **experimental**: `LIVE_SEASON` is hardcoded to `"2026-27"`, availability is applied multiplicatively rather than learned from historical snapshots, and the `/squad` endpoint and Streamlit pitch XI use greedy selection (not the £100m MILP optimizer). Live predictions have not been backtested; availability scaling and double-gameweek splitting are untested approximations.
- **Backtest only:** Offline metrics and backtest simulations compare internal predictors under simplified rules and do **not** show that the agent beats real human FPL managers.

### Future Work
- **Calibration of top predictions:** Apply isotonic regression (or position-specific tail calibration) on expanding-window out-of-fold predictions to reduce winner's-curse over-prediction at the top of the distribution.
- **Captain-aware squad optimization & multi-GW horizon:** Jointly optimize squads for captain upside (e.g., modeling upper-tail scoring variance alongside expected points) and extend transfer planning beyond a 1-GW horizon to account for fixture swings, DGWs, and BGWs.
- **Productionizing live inference:** Wire `src/api.py` and `src/app.py` to the MILP optimizer, and train directly on pre-deadline injury/news fields once enough daily snapshots accumulate.

## How to Reproduce

Install dependencies first:
```bash
pip install -r requirements.txt
```

1. **Download historical data (`2021-22`–`2025-26` `merged_gw.csv` from `vaastav/Fantasy-Premier-League`, skips existing files):**
   ```bash
   python src/download_data.py
   ```
2. **Run the full offline pipeline in order:**
   ```bash
   python src/load_history.py          # Data audit & schema verification (~5s)
   python src/baseline.py              # Last-5 rolling baseline evaluation (~5s)
   python src/features.py              # Build data/features.parquet (~10s)
   python src/minutes_model.py         # Train minutes model -> data/minutes_predictions.parquet, results/minutes_results.md (~30-60s)
   python src/event_models.py          # Train event models -> data/expected_points.parquet, results/dc_calibration.md, results/other_points.md (~1-2 min)
   python src/evaluate.py              # Evaluate predictors -> results/results.md (~10s)
   python src/simulate.py --season all # 4-season simulation (50 random seeds/season) -> results/simulation_multiseason.md (~6-7 min; single season 2025-26 with 200 seeds & Oracle: ~4 min)
   python src/captain_analysis.py      # Captain diagnosis & R0-R3 selection/holdout -> results/captain_analysis.md (~11-12 min)
   ```
3. **Run the full test suite (48 tests):**
   ```bash
   python -m unittest discover -s tests -v
   ```
4. **Optional — experimental live CLI, API, and Streamlit dashboard:**
   ```bash
   python src/snapshot.py                      # Save a daily pre-deadline FPL API snapshot
   python -m src.predict --top 20              # Experimental live next-GW ML predictions (uses data/live_cache/ and models/live/ cache; --retrain / --no-cache available)
   python -m uvicorn src.api:app --port 8000   # Experimental FastAPI server (/health, /predictions, /squad, /evaluation)
   streamlit run src/app.py                    # Experimental Streamlit dashboard (pitch XI, top picks, evaluation)
   ```
