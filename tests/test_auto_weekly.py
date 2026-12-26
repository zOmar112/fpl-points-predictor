"""Stage 10 unit tests for src/auto_weekly.py orchestration (mocks only, no network)."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src import auto_weekly
from src.ledger import ledger_csv_path, ledger_scored_csv_path
from src.play_live import AGENT_CHOICES, decision_log_path, settle_log_path, state_path_for_agent


def _make_bootstrap(
    *,
    gw17_finished: bool = False,
    gw18_deadline: str = "2026-12-29T18:00:00Z",
    gw18_is_next: bool = True,
) -> dict:
    return {
        "events": [
            {
                "id": 16,
                "deadline_time": "2026-12-19T11:00:00Z",
                "finished": True,
                "is_next": False,
            },
            {
                "id": 17,
                "deadline_time": "2026-12-26T11:00:00Z",
                "finished": gw17_finished,
                "is_next": False,
            },
            {
                "id": 18,
                "deadline_time": gw18_deadline,
                "finished": False,
                "is_next": gw18_is_next,
            },
        ]
    }


def _touch(path: Path, text: str = "{}\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestAutoWeeklyOrchestrator(unittest.TestCase):
    """Verify all decision branches, immutability, dry-run, and fail-fast behavior."""

    def test_deadline_in_20h_does_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap = _make_bootstrap(gw17_finished=False, gw18_deadline="2026-12-29T18:00:00Z")
            now = datetime(2026, 12, 28, 22, 0, tzinfo=timezone.utc)  # 20h before deadline

            plan = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now)
            self.assertEqual(plan.actions, ())
            self.assertIn("No action needed", plan.summary)

            called: list[str] = []
            with contextlib.redirect_stdout(io.StringIO()):
                rc = auto_weekly.execute_plan(root, plan, runner=lambda a: (called.append(a.step_type), 0)[1])
            self.assertEqual(rc, 0)
            self.assertEqual(called, [])

    def test_deadline_in_5h_no_ledger_runs_record_init_decide_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap = _make_bootstrap(gw17_finished=False, gw18_deadline="2026-12-29T18:00:00Z")
            now = datetime(2026, 12, 29, 13, 0, tzinfo=timezone.utc)  # 5h before deadline

            plan = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now)
            step_types = [a.step_type for a in plan.actions]
            self.assertEqual(
                step_types,
                [
                    "ledger_record",
                    "play_live_init",
                    "play_live_init",
                    "play_live_init",
                    "play_live_decide",
                    "play_live_decide",
                    "play_live_decide",
                    "export_site_data",
                ],
            )
            self.assertEqual(plan.primary_gw, 18)
            self.assertEqual(
                plan.actions[0].argv,
                ("src/ledger.py", "record", "--gw", "18", "--refresh"),
            )

            # Dry run must execute nothing and return 0.
            called: list[str] = []
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = auto_weekly.execute_plan(
                    root,
                    plan,
                    dry_run=True,
                    runner=lambda a: (called.append(a.step_type), 0)[1],
                )
            self.assertEqual(rc, 0)
            self.assertEqual(called, [])
            self.assertIn("DRY RUN", buf.getvalue())

    def test_deadline_in_5h_with_existing_ledger_and_all_decisions_does_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(ledger_csv_path(root, 18), "element_id\n1\n")
            for agent in AGENT_CHOICES:
                _touch(state_path_for_agent(root, agent))
                _touch(decision_log_path(root, 18, agent))
            bootstrap = _make_bootstrap(gw17_finished=False, gw18_deadline="2026-12-29T18:00:00Z")
            now = datetime(2026, 12, 29, 13, 0, tzinfo=timezone.utc)  # 5h before deadline

            plan = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now)
            self.assertEqual(plan.actions, ())

    def test_deadline_in_5h_ledger_exists_one_decision_missing_plans_only_decide_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(ledger_csv_path(root, 18), "element_id\n1\n")
            for agent in AGENT_CHOICES:
                _touch(state_path_for_agent(root, agent))
            _touch(decision_log_path(root, 18, "model"))
            _touch(decision_log_path(root, 18, "last5"))
            # notransfers decision is missing

            bootstrap = _make_bootstrap(gw17_finished=False, gw18_deadline="2026-12-29T18:00:00Z")
            now = datetime(2026, 12, 29, 13, 0, tzinfo=timezone.utc)  # 5h before deadline

            plan = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now)
            self.assertEqual([a.step_type for a in plan.actions], ["play_live_decide", "export_site_data"])
            self.assertEqual(
                plan.actions[0].argv,
                ("src/play_live.py", "decide", "--agent", "notransfers", "--gw", "18"),
            )
            self.assertEqual(plan.actions[1].argv, ("src/export_site_data.py",))

    def test_deadline_passed_or_under_5_minutes_does_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap = _make_bootstrap(gw17_finished=False, gw18_deadline="2026-12-29T18:00:00Z")

            # Passed by 10 minutes
            now_past = datetime(2026, 12, 29, 18, 10, tzinfo=timezone.utc)
            plan_past = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now_past)
            self.assertEqual(plan_past.actions, ())

            # Within final 5 minutes (3m left -> excluded because T > 5m required)
            now_3m = datetime(2026, 12, 29, 17, 57, tzinfo=timezone.utc)
            plan_3m = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now_3m)
            self.assertEqual(plan_3m.actions, ())

    def test_finished_gw_with_unsettled_decisions_and_unscored_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # GW 17 finished with decisions for all 3 agents and a pre-deadline ledger
            for agent in AGENT_CHOICES:
                _touch(decision_log_path(root, 17, agent))
            _touch(ledger_csv_path(root, 17), "element_id\n1\n")

            bootstrap = _make_bootstrap(gw17_finished=True, gw18_deadline="2026-12-29T18:00:00Z")
            now = datetime(2026, 12, 28, 22, 0, tzinfo=timezone.utc)  # 20h before GW18

            plan = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now)
            step_types = [a.step_type for a in plan.actions]
            self.assertEqual(
                step_types,
                [
                    "play_live_settle",
                    "play_live_settle",
                    "play_live_settle",
                    "ledger_score",
                    "ledger_summary",
                    "export_site_data",
                ],
            )
            self.assertEqual(plan.primary_gw, 17)
            self.assertEqual(plan.actions[0].argv, ("src/play_live.py", "settle", "17", "--agent", "model"))
            self.assertEqual(plan.actions[3].argv, ("src/ledger.py", "score", "--gw", "17"))
            self.assertEqual(plan.actions[4].argv, ("src/ledger.py", "summary"))

    def test_everything_settled_does_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for agent in AGENT_CHOICES:
                _touch(state_path_for_agent(root, agent))
                _touch(decision_log_path(root, 17, agent))
                _touch(settle_log_path(root, 17, agent))
            _touch(ledger_csv_path(root, 17), "element_id\n1\n")
            _touch(ledger_scored_csv_path(root, 17), "element_id\n1\n")

            bootstrap = _make_bootstrap(gw17_finished=True, gw18_deadline="2026-12-29T18:00:00Z")
            now = datetime(2026, 12, 28, 22, 0, tzinfo=timezone.utc)

            plan = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now)
            self.assertEqual(plan.actions, ())

    def test_never_overwrites_existing_state_decision_or_settle_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Pre-existing model state + model GW18 decision + model GW17 settle
            model_state = _touch(state_path_for_agent(root, "model"), '{"sentinel": "keep_state"}\n')
            model_dec18 = _touch(decision_log_path(root, 18, "model"), '{"sentinel": "keep_dec18"}\n')
            _touch(decision_log_path(root, 17, "model"), '{"sentinel": "keep_dec17"}\n')
            model_set17 = _touch(settle_log_path(root, 17, "model"), '{"sentinel": "keep_set17"}\n')
            _touch(decision_log_path(root, 17, "last5"), '{"sentinel": "keep_l5_dec17"}\n')

            bootstrap = _make_bootstrap(gw17_finished=True, gw18_deadline="2026-12-29T18:00:00Z")
            now = datetime(2026, 12, 29, 13, 0, tzinfo=timezone.utc)  # 5h before GW18

            plan = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now)
            # Model init, model GW18 decide, and model GW17 settle must all be omitted.
            planned_argvs = [a.argv for a in plan.actions]
            self.assertNotIn(("src/play_live.py", "init", "--agent", "model", "--gw", "18"), planned_argvs)
            self.assertNotIn(("src/play_live.py", "decide", "--agent", "model", "--gw", "18"), planned_argvs)
            self.assertNotIn(("src/play_live.py", "settle", "17", "--agent", "model"), planned_argvs)
            # Missing shadows ARE planned.
            self.assertIn(("src/play_live.py", "init", "--agent", "last5", "--gw", "18"), planned_argvs)
            self.assertIn(("src/play_live.py", "decide", "--agent", "last5", "--gw", "18"), planned_argvs)
            self.assertIn(("src/play_live.py", "settle", "17", "--agent", "last5"), planned_argvs)

            # Runtime immutability guard: if an immutable file appears before execution, skip without overwriting.
            led18 = _touch(ledger_csv_path(root, 18), "sentinel_ledger\n")
            executed: list[tuple[str, ...]] = []
            with contextlib.redirect_stdout(io.StringIO()):
                rc = auto_weekly.execute_plan(
                    root,
                    plan,
                    runner=lambda a: (executed.append(a.argv), 0)[1],
                )
            self.assertEqual(rc, 0)
            self.assertNotIn(("src/ledger.py", "record", "--gw", "18", "--refresh"), executed)
            self.assertEqual(led18.read_text(encoding="utf-8"), "sentinel_ledger\n")
            self.assertEqual(model_state.read_text(encoding="utf-8"), '{"sentinel": "keep_state"}\n')
            self.assertEqual(model_dec18.read_text(encoding="utf-8"), '{"sentinel": "keep_dec18"}\n')
            self.assertEqual(model_set17.read_text(encoding="utf-8"), '{"sentinel": "keep_set17"}\n')

    def test_stops_immediately_on_failure_and_preserves_written_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap = _make_bootstrap(gw17_finished=False, gw18_deadline="2026-12-29T18:00:00Z")
            now = datetime(2026, 12, 29, 13, 0, tzinfo=timezone.utc)  # 5h before GW18
            plan = auto_weekly.plan_weekly_actions(root, bootstrap, now_utc=now)
            self.assertGreaterEqual(len(plan.actions), 4)

            executed_steps: list[str] = []

            def failing_runner(action: auto_weekly.PlannedAction) -> int:
                executed_steps.append(action.step_type)
                if action.step_type == "ledger_record":
                    # Step 1 succeeds and writes its output file.
                    assert action.target_file is not None
                    _touch(action.target_file, "element_id\n42\n")
                    return 0
                # Step 2 fails with exit code 2.
                return 2

            err_buf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_buf):
                rc = auto_weekly.execute_plan(root, plan, runner=failing_runner)

            self.assertEqual(rc, 2)
            # Only step 1 and step 2 ran; remaining steps were never executed.
            self.assertEqual(executed_steps, ["ledger_record", "play_live_init"])
            self.assertIn("Stopping immediately", err_buf.getvalue())
            # File written by step 1 remains completely untouched.
            led18 = ledger_csv_path(root, 18)
            self.assertTrue(led18.is_file())
            self.assertEqual(led18.read_text(encoding="utf-8"), "element_id\n42\n")


if __name__ == "__main__":
    unittest.main()
