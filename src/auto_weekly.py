"""Stage 10: Automated weekly orchestrator for pre-deadline logging and post-GW settlement.

Decides what actions to run from the FPL API events metadata (`deadline_time`, `finished`,
`is_next`) and existing repository log/state files. Never overwrites or deletes any existing
log file; stops immediately on the first failed step with a non-zero exit code.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import requests

# Allow running directly as `python src/auto_weekly.py` from the repo root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ledger import ledger_csv_path, ledger_scored_csv_path
from src.play_live import (
    AGENT_CHOICES,
    decision_log_path,
    parse_utc_timestamp,
    settle_log_path,
    state_path_for_agent,
)
from src.predict import BOOTSTRAP_URL, LIVE_SEASON, REQUEST_DELAY_SECONDS, USER_AGENT

PRE_DEADLINE_MAX = timedelta(hours=6)
PRE_DEADLINE_MIN = timedelta(minutes=5)


@dataclass(frozen=True)
class PlannedAction:
    """One atomic CLI step planned by the weekly orchestrator."""

    step_type: str
    description: str
    argv: tuple[str, ...]
    gw: int | None = None
    target_file: Path | None = None
    allow_overwrite: bool = False


@dataclass(frozen=True)
class WeeklyPlan:
    """Complete plan computed for a given UTC timestamp and bootstrap events snapshot."""

    now_utc: datetime
    next_gw: int | None
    next_deadline_utc: datetime | None
    time_to_deadline: timedelta | None
    primary_gw: int | None
    actions: tuple[PlannedAction, ...]
    summary: str


def fetch_bootstrap_events(
    root: Path,
    *,
    offline: bool = False,
) -> dict[str, Any]:
    """Fetch bootstrap-static JSON from the FPL API (or read local cache if `--offline`)."""
    cache_path = root / "data" / "live_cache" / LIVE_SEASON / "bootstrap_static.json"
    if offline:
        if not cache_path.is_file():
            raise FileNotFoundError(f"Offline mode requested but cache file not found: {cache_path}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    try:
        time.sleep(REQUEST_DELAY_SECONDS)
        resp = session.get(BOOTSTRAP_URL, timeout=25)
        resp.raise_for_status()
        return resp.json()
    finally:
        session.close()


def find_next_event(bootstrap: Mapping[str, Any]) -> dict[str, Any] | None:
    """Identify the next gameweek event from FPL API bootstrap `events`."""
    events = list(bootstrap.get("events", []))
    if not events:
        return None

    next_flagged = sorted(
        (ev for ev in events if ev.get("is_next") and ev.get("deadline_time")),
        key=lambda ev: int(ev["id"]),
    )
    if next_flagged:
        return dict(next_flagged[0])

    unfinished = sorted(
        (ev for ev in events if not ev.get("finished", False) and ev.get("deadline_time")),
        key=lambda ev: int(ev["id"]),
    )
    if unfinished:
        return dict(unfinished[0])

    return None


def _format_timedelta(delta: timedelta) -> str:
    total_sec = int(delta.total_seconds())
    sign = "-" if total_sec < 0 else ""
    abs_sec = abs(total_sec)
    hours, rem = divmod(abs_sec, 3600)
    minutes = rem // 60
    return f"{sign}{hours}h {minutes:02d}m"


def plan_weekly_actions(
    root: Path,
    bootstrap: Mapping[str, Any],
    now_utc: datetime | None = None,
) -> WeeklyPlan:
    """Compute the ordered list of actions to run based on API events and existing files."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    next_ev = find_next_event(bootstrap)
    next_gw = int(next_ev["id"]) if next_ev is not None else None
    next_deadline = (
        parse_utc_timestamp(str(next_ev["deadline_time"]))
        if next_ev is not None and next_ev.get("deadline_time")
        else None
    )
    time_to_deadline = (next_deadline - now) if next_deadline is not None else None

    actions: list[PlannedAction] = []
    acted_gws: list[int] = []

    # ------------------------------------------------------------------
    # 1. Pre-deadline window: 5 min < T <= 6 hours AND (ledger OR any decision missing)
    # ------------------------------------------------------------------
    if (
        next_gw is not None
        and time_to_deadline is not None
        and PRE_DEADLINE_MIN < time_to_deadline <= PRE_DEADLINE_MAX
    ):
        next_ledger = ledger_csv_path(root, next_gw)
        ledger_missing = not next_ledger.is_file()
        missing_decisions = [
            agent for agent in AGENT_CHOICES if not decision_log_path(root, next_gw, agent).is_file()
        ]
        if ledger_missing or missing_decisions:
            acted_gws.append(next_gw)
            if ledger_missing:
                actions.append(
                    PlannedAction(
                        step_type="ledger_record",
                        description=f"Record pre-deadline prediction ledger for GW {next_gw}",
                        argv=("src/ledger.py", "record", "--gw", str(next_gw), "--refresh"),
                        gw=next_gw,
                        target_file=next_ledger,
                        allow_overwrite=False,
                    )
                )
            for agent in AGENT_CHOICES:
                st_path = state_path_for_agent(root, agent)
                if not st_path.is_file():
                    actions.append(
                        PlannedAction(
                            step_type="play_live_init",
                            description=f"Initialize live state for agent '{agent}' (GW {next_gw})",
                            argv=("src/play_live.py", "init", "--agent", agent, "--gw", str(next_gw)),
                            gw=next_gw,
                            target_file=st_path,
                            allow_overwrite=False,
                        )
                    )
            for agent in missing_decisions:
                dec_path = decision_log_path(root, next_gw, agent)
                actions.append(
                    PlannedAction(
                        step_type="play_live_decide",
                        description=f"Lock pre-deadline decision for agent '{agent}' (GW {next_gw})",
                        argv=("src/play_live.py", "decide", "--agent", agent, "--gw", str(next_gw)),
                        gw=next_gw,
                        target_file=dec_path,
                        allow_overwrite=False,
                    )
                )
            actions.append(
                PlannedAction(
                    step_type="export_site_data",
                    description=f"Export static site data after GW {next_gw} pre-deadline lock",
                    argv=("src/export_site_data.py",),
                    gw=next_gw,
                    target_file=None,
                    allow_overwrite=True,
                )
            )

    # ------------------------------------------------------------------
    # 2. Post-GW settlement & ledger scoring for every finished GW G
    # ------------------------------------------------------------------
    finished_events = sorted(
        (ev for ev in bootstrap.get("events", []) if bool(ev.get("finished", False))),
        key=lambda ev: int(ev["id"]),
    )
    post_gw_actions: list[PlannedAction] = []
    scored_any_ledger = False
    post_gws: list[int] = []

    for ev in finished_events:
        gw = int(ev["id"])
        gw_had_action = False

        for agent in AGENT_CHOICES:
            dec_path = decision_log_path(root, gw, agent)
            set_path = settle_log_path(root, gw, agent)
            if dec_path.is_file() and not set_path.is_file():
                post_gw_actions.append(
                    PlannedAction(
                        step_type="play_live_settle",
                        description=f"Settle finished GW {gw} for agent '{agent}'",
                        argv=("src/play_live.py", "settle", str(gw), "--agent", agent),
                        gw=gw,
                        target_file=set_path,
                        allow_overwrite=False,
                    )
                )
                gw_had_action = True

        led_path = ledger_csv_path(root, gw)
        scored_path = ledger_scored_csv_path(root, gw)
        if led_path.is_file() and not scored_path.is_file():
            post_gw_actions.append(
                PlannedAction(
                    step_type="ledger_score",
                    description=f"Score finished GW {gw} prediction ledger",
                    argv=("src/ledger.py", "score", "--gw", str(gw)),
                    gw=gw,
                    target_file=scored_path,
                    allow_overwrite=False,
                )
            )
            scored_any_ledger = True
            gw_had_action = True

        if gw_had_action:
            post_gws.append(gw)

    if post_gw_actions:
        actions.extend(post_gw_actions)
        acted_gws.extend(post_gws)
        if scored_any_ledger:
            actions.append(
                PlannedAction(
                    step_type="ledger_summary",
                    description="Recompute forward-accuracy ledger summary",
                    argv=("src/ledger.py", "summary"),
                    gw=max(post_gws),
                    target_file=None,
                    allow_overwrite=True,
                )
            )
        actions.append(
            PlannedAction(
                step_type="export_site_data",
                description=f"Export static site data after settling/scoring GW(s) {post_gws}",
                argv=("src/export_site_data.py",),
                gw=max(post_gws),
                target_file=None,
                allow_overwrite=True,
            )
        )

    primary_gw = max(acted_gws) if acted_gws else next_gw

    if actions:
        summary = (
            f"Planned {len(actions)} action(s) at {now.isoformat()} "
            f"(next GW={next_gw}, time_to_deadline={_format_timedelta(time_to_deadline) if time_to_deadline is not None else 'n/a'})."
        )
    else:
        dl_desc = (
            f"GW {next_gw} deadline in {_format_timedelta(time_to_deadline)}"
            if next_gw is not None and time_to_deadline is not None
            else "no upcoming GW deadline"
        )
        summary = f"No action needed at {now.isoformat()} ({dl_desc}; no pending settles or ledger scores)."

    return WeeklyPlan(
        now_utc=now,
        next_gw=next_gw,
        next_deadline_utc=next_deadline,
        time_to_deadline=time_to_deadline,
        primary_gw=primary_gw,
        actions=tuple(actions),
        summary=summary,
    )


def _default_subprocess_runner(root: Path, action: PlannedAction) -> int:
    """Execute one planned CLI step as a subprocess from `root`."""
    cmd = [sys.executable, *action.argv]
    proc = subprocess.run(cmd, cwd=str(root), check=False)
    return int(proc.returncode)


def execute_plan(
    root: Path,
    plan: WeeklyPlan,
    *,
    dry_run: bool = False,
    runner: Callable[[PlannedAction], int] | None = None,
) -> int:
    """Run (or print in `--dry-run` mode) every planned step safely.

    - Never overwrites or deletes any existing immutable log/state file.
    - Stops immediately on the first failing step, prints the error to stderr,
      leaves already written files untouched, and returns non-zero.
    """
    print(plan.summary)
    if not plan.actions:
        return 0

    if dry_run:
        print("DRY RUN — planned commands (none executed):")
        for idx, action in enumerate(plan.actions, start=1):
            cmd_str = " ".join(["python", *action.argv])
            print(f"  {idx}. [{action.step_type}] {action.description}")
            print(f"     $ {cmd_str}")
        return 0

    exec_fn = runner if runner is not None else (lambda act: _default_subprocess_runner(root, act))

    for idx, action in enumerate(plan.actions, start=1):
        # Runtime immutability guard: never overwrite an existing immutable target file.
        if not action.allow_overwrite and action.target_file is not None and action.target_file.is_file():
            print(
                f"Skipping step {idx}/{len(plan.actions)} [{action.step_type}]: "
                f"target already exists and is immutable ({action.target_file})."
            )
            continue

        cmd_str = " ".join(["python", *action.argv])
        print(f"Running step {idx}/{len(plan.actions)} [{action.step_type}]: {action.description}")
        print(f"  $ {cmd_str}")
        try:
            rc = int(exec_fn(action))
        except Exception as exc:  # noqa: BLE001
            print(
                f"ERROR: Step {idx}/{len(plan.actions)} [{action.step_type}] raised {type(exc).__name__}: {exc}. "
                "Stopping immediately; already written files left untouched.",
                file=sys.stderr,
            )
            return 1

        if rc != 0:
            print(
                f"ERROR: Step {idx}/{len(plan.actions)} [{action.step_type}] exited with code {rc}. "
                "Stopping immediately; already written files left untouched.",
                file=sys.stderr,
            )
            return rc

    return 0


def _write_github_output(plan: WeeklyPlan) -> None:
    """If running under GitHub Actions, expose `gw` and `actions_count` via GITHUB_OUTPUT."""
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if not gh_out:
        return
    try:
        with Path(gh_out).open("a", encoding="utf-8") as fh:
            fh.write(f"gw={plan.primary_gw if plan.primary_gw is not None else 'unknown'}\n")
            fh.write(f"actions_count={len(plan.actions)}\n")
    except OSError:
        pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated weekly orchestrator for FPL ledger, play-along paper team, and site export."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions without executing them or modifying files.",
    )
    parser.add_argument(
        "--now",
        type=str,
        default=None,
        help="Override current UTC time (ISO-8601, e.g. 2026-12-29T13:00:00Z) for testing.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Read local cached bootstrap_static.json instead of querying the live FPL API.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]

    try:
        now_utc = parse_utc_timestamp(args.now) if args.now else datetime.now(timezone.utc)
        bootstrap = fetch_bootstrap_events(root, offline=args.offline)
    except (FileNotFoundError, ValueError, requests.RequestException) as exc:
        print(f"ERROR: Failed to initialize auto_weekly: {exc}", file=sys.stderr)
        return 1

    plan = plan_weekly_actions(root, bootstrap, now_utc=now_utc)
    if not args.dry_run:
        _write_github_output(plan)
    return execute_plan(root, plan, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
