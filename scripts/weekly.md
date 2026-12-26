# Weekly Forward-Test & Dashboard Routine

Run these exact commands each gameweek so every prediction and paper-team decision is committed to git **before** the deadline and scored strictly **after** the gameweek finishes.

## One-Time Setup (Before Starting Gameweek `N` Deadline)

```bash
python src/play_live.py init --agent model --refresh
python src/play_live.py init --agent last5
python src/play_live.py init --agent notransfers
```

## 1. Pre-Deadline (Before GW `N` Deadline)

```bash
# 1) Record immutable prediction ledger for all players (refuses after deadline or if file exists)
python src/ledger.py record --gw <N> --refresh

# 2) Lock immutable pre-deadline paper-team decisions for model + both shadows
python src/play_live.py decide --agent model --gw <N>
python src/play_live.py decide --agent last5 --gw <N>
python src/play_live.py decide --agent notransfers --gw <N>

# 3) Export static JSON files for GitHub Pages (docs/data/)
python src/export_site_data.py

# 4) Commit and push BEFORE the deadline so timestamps are verifiable in git history
git add live_state/ results/live_log/ docs/data/
git commit -m "GW<N>: pre-deadline ledger, decisions, and site data"
git push
```

## 2. Post-Gameweek (After `events[N].finished == true`)

```bash
# 1) Settle paper team and both shadows against official API live results
python src/play_live.py settle <N> --agent model
python src/play_live.py settle <N> --agent last5
python src/play_live.py settle <N> --agent notransfers

# 2) Score the GW N ledger and recompute cumulative forward accuracy summary
python src/ledger.py score --gw <N>
python src/ledger.py summary

# 3) Re-export static JSON files for GitHub Pages
python src/export_site_data.py

# 4) Print status (optionally compare with your public FPL entry ID locally; never exported)
python src/play_live.py status

# 5) Commit and push updated state, scored ledger, and site data
git add live_state/ results/live_log/ docs/data/
git commit -m "GW<N>: settle paper teams, score ledger, update dashboard"
git push
```

## 3. GitHub Actions Model Cache Helper (Stage 10)

Fitted live models are stored locally in `models/live/` (gitignored and recreated automatically). In a scheduled GitHub Actions workflow, cache `models/live/` keyed on the latest finished gameweek and `hashFiles('requirements.txt')` so runs within the same gameweek skip retraining:

```yaml
- name: Detect latest finished gameweek
  id: gw
  run: |
    LATEST_GW=$(python -c "import json, urllib.request; d=json.loads(urllib.request.urlopen('https://fantasy.premierleague.com/api/bootstrap-static/').read()); print(max((e['id'] for e in d['events'] if e.get('finished')), default=0))")
    echo "latest_finished_gw=${LATEST_GW}" >> "$GITHUB_OUTPUT"

- name: Cache trained live models
  uses: actions/cache@v4
  with:
    path: models/live
    key: live-models-gw${{ steps.gw.outputs.latest_finished_gw }}-${{ hashFiles('requirements.txt') }}
```

`src/predict.py` still validates `training_cutoff_gw`, `feature_columns_hash`, `sklearn_version`, and `training_data_hash` on load and cleanly retrains if anything changed (or if cache files are missing/corrupted).

## 4. Automation (GitHub Actions + Local Fallback)

The repository includes an automated orchestrator (`src/auto_weekly.py`) and workflow (`.github/workflows/weekly.yml`) that runs every 2 hours (`cron: "17 */2 * * *"`) and on manual dispatch, requiring no secret beyond the default `GITHUB_TOKEN`.

### How It Works
- Queries the FPL API `events` metadata (`is_next`, `deadline_time`, `finished`) and inspects existing files under `live_state/` and `results/live_log/`.
- **Pre-deadline (`5 min < T <= 6 hours` and `results/live_log/ledger_gw<N>.csv` missing):** runs `ledger.py record --gw N --refresh`, initializes any missing `live_state/*.json` files, runs `play_live.py decide` for `model`, `last5`, and `notransfers` (skipping any agent with an existing decision), and runs `export_site_data.py`.
- **Post-GW (every finished GW `G` with an unsettled decision or unscored ledger):** runs `play_live.py settle`, `ledger.py score`, `ledger.py summary`, and `export_site_data.py`.
- **Idempotent & fail-fast:** never overwrites or deletes existing log files; stops immediately on failure leaving already written files intact; commits and pushes only if `docs/data/`, `live_state/`, or `results/live_log/` changed (`auto: weekly update GW <N>`).

### Setup & Manual Controls
1. **Enable Actions permissions:** in GitHub go to **Settings > Actions > General > Workflow permissions**, choose **Read and write permissions**, and save.
2. **Trigger manually:** open the **Actions** tab, choose **Weekly FPL Automation**, and click **Run workflow**.
3. **Preview locally (no writes):**
   ```bash
   python src/auto_weekly.py --dry-run
   # Optionally simulate a specific UTC timestamp:
   python src/auto_weekly.py --dry-run --now 2026-12-29T13:00:00Z
   ```

> **Warning:** GitHub Actions `cron` schedules are best-effort and can be delayed under load. Always check the **first run manually** to verify runner connectivity to the FPL API, write permissions, and timely pre-deadline commits.

### Fallback (If the FPL API Blocks GitHub Runners)
- Run Sections 1 and 2 of this file manually from your local machine, **or**
- Schedule a recurring local job via **Windows Task Scheduler** (every 2 hours) running `python src/auto_weekly.py` from the repo root, then committing and pushing changes under `docs/data`, `live_state`, and `results/live_log`.
