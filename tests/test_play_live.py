"""Offline mocked tests for Stage 7c play-along live paper-trading agent (src/play_live.py)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import fpl_rules as rules
from src.play_live import (
    NOISE_WARNING,
    cmd_decide,
    cmd_init,
    cmd_settle,
    cmd_status,
    decision_log_path,
    state_path_for_agent,
)
from src.simulate import OptimizingAgent, SeasonDataset, run_season_simulation


def _forbid_network(*args, **kwargs):
    raise AssertionError(f"Network call attempted in offline test: args={args}, kwargs={kwargs}")


def _make_mock_universe(
    *,
    gw_specs: dict[int, dict[str, object]],
    unavailable_ids: set[int] | None = None,
    chance_zero_ids: set[int] | None = None,
    price_overrides: dict[int, int] | None = None,
    blank_team_ids: set[int] | None = None,
    dgw_team_ids: set[int] | None = None,
) -> tuple[dict, list[dict], pd.DataFrame]:
    """Create a 36-player (6 clubs x 6 players) mock FPL API bootstrap, fixtures, and predictions."""
    unavailable = unavailable_ids or set()
    chance_zero = chance_zero_ids or set()
    price_ov = price_overrides or {}
    blank_teams = blank_team_ids or set()
    dgw_teams = dgw_team_ids or set()

    teams = [{"id": tid, "name": f"Club{tid}"} for tid in range(1, 7)]
    pos_template = [(1, "GK", 45), (2, "DEF", 50), (2, "DEF", 55), (3, "MID", 65), (3, "MID", 75), (4, "FWD", 80)]

    elements = []
    pred_rows = []
    eid = 0
    for tid in range(1, 7):
        for p_idx, (etype, pos_str, base_val) in enumerate(pos_template):
            eid += 1
            fn = f"P{eid:02d}"
            sn = f"Club{tid}"
            pk = f"p{eid:02d} club{tid}"
            status = "i" if eid in unavailable else "a"
            chance = 0 if eid in chance_zero else (0 if eid in unavailable else 100)
            val = price_ov.get(eid, base_val + (tid % 3) * 5)
            elements.append(
                {
                    "id": eid,
                    "first_name": fn,
                    "second_name": sn,
                    "web_name": f"{fn}_{pos_str}",
                    "element_type": etype,
                    "team": tid,
                    "now_cost": val,
                    "status": status,
                    "chance_of_playing_next_round": chance,
                }
            )
            base_ep = 3.0 + (tid % 4) * 0.5 + (1.2 if pos_str in ("MID", "FWD") else 0.0) + (p_idx % 2) * 0.4
            pred_rows.append(
                {
                    "player_key": pk,
                    "expected_points": base_ep,
                    "last5_pred": base_ep + (0.5 if tid % 2 == 0 else -0.3),
                }
            )

    events = []
    fixtures = []
    fid = 100
    for gw, spec in sorted(gw_specs.items()):
        events.append(
            {
                "id": gw,
                "finished": bool(spec.get("finished", False)),
                "is_next": bool(spec.get("is_next", False)),
                "deadline_time": str(spec["deadline_time"]),
                "average_entry_score": spec.get("average_entry_score", 50),
            }
        )
        playing_teams = [t for t in range(1, 7) if t not in blank_teams]
        for i in range(0, len(playing_teams) - 1, 2):
            fid += 1
            fixtures.append(
                {
                    "id": fid,
                    "event": gw,
                    "finished": bool(spec.get("finished", False)),
                    "team_h": playing_teams[i],
                    "team_a": playing_teams[i + 1],
                    "kickoff_time": str(spec["deadline_time"]),
                }
            )
        for dt in sorted(dgw_teams):
            if dt in playing_teams:
                opp = next(t for t in playing_teams if t != dt)
                fid += 1
                fixtures.append(
                    {
                        "id": fid,
                        "event": gw,
                        "finished": bool(spec.get("finished", False)),
                        "team_h": dt,
                        "team_a": opp,
                        "kickoff_time": str(spec["deadline_time"]),
                    }
                )

    bootstrap = {"teams": teams, "elements": elements, "events": events}
    return bootstrap, fixtures, pd.DataFrame(pred_rows)


class TestPlayLiveHardening(unittest.TestCase):
    def test_decide_refuses_after_deadline_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            gw_specs = {18: {"finished": False, "is_next": True, "deadline_time": "2026-12-29T18:00:00Z"}}
            bootstrap, fixtures, preds_df = _make_mock_universe(gw_specs=gw_specs)

            before_dl = datetime(2026, 12, 29, 17, 0, 0, tzinfo=timezone.utc)
            after_dl = datetime(2026, 12, 29, 18, 0, 1, tzinfo=timezone.utc)

            with redirect_stdout(io.StringIO()):
                cmd_init(root, agent="model", bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl)

            # 1. Refuses after deadline
            with self.assertRaises(RuntimeError):
                cmd_decide(root, agent="model", bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=after_dl)

            # 2. Succeeds before deadline and does NOT modify state.json
            state_before = state_path_for_agent(root, "model").read_text(encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                cmd_decide(root, agent="model", bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl)
            state_after = state_path_for_agent(root, "model").read_text(encoding="utf-8")
            self.assertEqual(state_before, state_after)
            self.assertTrue(decision_log_path(root, 18, agent="model").is_file())

            # 3. Refuses to overwrite existing immutable decision file
            with self.assertRaises(FileExistsError):
                cmd_decide(root, agent="model", bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl)

            # 4. init also refuses without --force once state exists
            with self.assertRaises(FileExistsError):
                cmd_init(root, agent="model", force=False, bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl)

    def test_settle_requires_decision_and_ignores_post_decision_prediction_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            gw_specs = {18: {"finished": False, "is_next": True, "deadline_time": "2026-12-29T18:00:00Z", "average_entry_score": 52}}
            bootstrap, fixtures, preds_df = _make_mock_universe(gw_specs=gw_specs)
            before_dl = datetime(2026, 12, 29, 17, 0, 0, tzinfo=timezone.utc)

            with redirect_stdout(io.StringIO()):
                cmd_init(root, agent="model", bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl)

            # 1. Refuses settle when decision file is missing
            bootstrap_fin = json.loads(json.dumps(bootstrap))
            bootstrap_fin["events"][0]["finished"] = True
            live_data = {"elements": [{"id": e["id"], "stats": {"minutes": 90, "total_points": 5}} for e in bootstrap["elements"]]}
            with self.assertRaises(FileNotFoundError):
                cmd_settle(root, gw=18, agent="model", bootstrap=bootstrap_fin, live_event_data=live_data)

            # 2. Log decision before deadline
            with redirect_stdout(io.StringIO()):
                dec = cmd_decide(root, agent="model", bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl)

            # 3. Refuses settle while GW is unfinished
            with self.assertRaises(RuntimeError):
                cmd_settle(root, gw=18, agent="model", bootstrap=bootstrap, live_event_data=live_data)

            # 4. Mutating predictions afterwards has ZERO effect on settled result;
            #    verify captain->vice fallback, autosubs, and valid post-settle squad!
            cap_el = next(p["element_id"] for p in dec["squad"] if p["player_key"] == dec["captain"])
            vc_el = next(p["element_id"] for p in dec["squad"] if p["player_key"] == dec["vice_captain"])
            b1_el = next(p["element_id"] for p in dec["squad"] if p["player_key"] == dec["bench_outfield"][0])

            # Captain plays 0 min -> VC (11 pts) gets x2, and first bench outfielder (8 pts) autosubs on if formation allows!
            live_elements = []
            for e in bootstrap["elements"]:
                eid = e["id"]
                if eid == cap_el:
                    live_elements.append({"id": eid, "stats": {"minutes": 0, "total_points": 0}})
                elif eid == vc_el:
                    live_elements.append({"id": eid, "stats": {"minutes": 90, "total_points": 11}})
                elif eid == b1_el:
                    live_elements.append({"id": eid, "stats": {"minutes": 90, "total_points": 8}})
                else:
                    live_elements.append({"id": eid, "stats": {"minutes": 90, "total_points": 4}})
            # Also mutate preds_df drastically (should not matter because settle reads ONLY decision file + live_data)
            preds_df["expected_points"] = 999.0

            with redirect_stdout(io.StringIO()):
                settled = cmd_settle(
                    root, gw=18, agent="model", bootstrap=bootstrap_fin, live_event_data={"elements": live_elements}
                )

            self.assertTrue(settled["vice_captain_used"])
            self.assertEqual(settled["effective_captain"], dec["vice_captain"])
            self.assertAlmostEqual(settled["captain_raw_points"], 11.0)
            self.assertAlmostEqual(settled["captain_doubled_points"], 22.0)

            # Validate state after settle is strictly legal
            st = json.loads(state_path_for_agent(root, "model").read_text(encoding="utf-8"))
            self.assertEqual(len(st["squad"]), 15)
            self.assertGreaterEqual(st["bank_tenths"], 0)
            self.assertEqual(st["free_transfers"], 1)
            rules.validate_squad(
                squad_ids=[p["player_key"] for p in st["squad"]],
                positions_by_id={p["player_key"]: p["position"] for p in st["squad"]},
                teams_by_id={p["player_key"]: p["team"] for p in st["squad"]},
                bank_tenths=st["bank_tenths"],
                check_club_limit=True,
            )

    def test_unavailable_players_never_selected_in_xi(self) -> None:
        """Players flagged status i/s/u or chance_of_playing=0 must never be chosen in the XI."""
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            gw_specs = {
                18: {"finished": False, "is_next": True, "deadline_time": "2026-12-29T18:00:00Z"},
                19: {"finished": False, "is_next": False, "deadline_time": "2027-01-01T18:30:00Z"},
            }
            # Give injured player #5 (status='i') and chance=0 player #6 huge raw predictions -> must NOT start!
            bootstrap, fixtures, preds_df = _make_mock_universe(
                gw_specs=gw_specs, unavailable_ids={5}, chance_zero_ids={6}
            )
            preds_df.loc[preds_df["player_key"].isin(["p05 club1", "p06 club1"]), "expected_points"] = 50.0
            before_dl18 = datetime(2026, 12, 29, 17, 0, 0, tzinfo=timezone.utc)

            with redirect_stdout(io.StringIO()):
                cmd_init(root, agent="model", explicit_gw=18, bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl18)
                dec18 = cmd_decide(root, agent="model", explicit_gw=18, bootstrap=bootstrap, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl18)

            self.assertNotIn("p05 club1", dec18["xi"])
            self.assertNotIn("p06 club1", dec18["xi"])

            # Now settle GW18, then mark one of our OWN GW18 starters injured (status='i') for GW19!
            bootstrap_fin18 = json.loads(json.dumps(bootstrap))
            bootstrap_fin18["events"][0]["finished"] = True
            live18 = {"elements": [{"id": e["id"], "stats": {"minutes": 90, "total_points": 4}} for e in bootstrap["elements"]]}
            with redirect_stdout(io.StringIO()):
                cmd_settle(root, gw=18, agent="model", bootstrap=bootstrap_fin18, live_event_data=live18)

            # Flag our captain from GW18 as suspended ('s') in GW19!
            injured_starter_key = dec18["captain"]
            injured_starter_eid = next(p["element_id"] for p in dec18["squad"] if p["player_key"] == injured_starter_key)
            bootstrap_gw19 = json.loads(json.dumps(bootstrap_fin18))
            bootstrap_gw19["events"][0]["is_next"] = False
            bootstrap_gw19["events"][1]["is_next"] = True
            for el in bootstrap_gw19["elements"]:
                if el["id"] == injured_starter_eid:
                    el["status"] = "s"
                    el["chance_of_playing_next_round"] = 0

            before_dl19 = datetime(2027, 1, 1, 17, 0, 0, tzinfo=timezone.utc)
            with redirect_stdout(io.StringIO()):
                dec19 = cmd_decide(
                    root, agent="model", explicit_gw=19, bootstrap=bootstrap_gw19, fixtures=fixtures, precomputed_preds_df=preds_df, now_utc=before_dl19
                )

            # The suspended starter must NEVER be in GW19 XI (either benched or transferred out!)
            self.assertNotIn(injured_starter_key, dec19["xi"])

    def test_exact_parity_with_backtest_selling_price_ft_banking_hits_and_autosubs(self) -> None:
        """Multi-GW play_live sequence matches backtest simulate.py identically on selling price, FT banking (max 5), hits, and autosubs."""
        # Build a 7-GW controlled scenario:
        # - GW1: initial squad
        # - GW2..GW6: hold (0 transfers -> FT banks 1 -> 2 -> 3 -> 4 -> 5 -> capped at 5!)
        # - GW7: owned player rises +0.4m (+0.2m selling profit) AND 2 transfers happen with huge gain
        #   plus starting captain plays 0 min -> VC x2 + autosub triggers!
        gw_specs = {
            gw: {
                "finished": False,
                "is_next": gw == 1,
                "deadline_time": f"2026-09-{gw:02d}T12:00:00Z",
                "average_entry_score": 45,
            }
            for gw in range(1, 8)
        }
        bootstrap_base, fixtures_base, preds_base = _make_mock_universe(gw_specs=gw_specs)

        # Make GW1..GW6 predictions identical so agent holds GW2..GW6 and banks FTs up to 5!
        # At GW7, boost two non-owned players to 25.0 xPts and raise all owned prices +4 tenths (+0.4m).
        sim_rows = []
        per_gw_bootstrap = {}
        per_gw_preds = {}
        per_gw_live = {}

        # First compute GW1 squad to know which players are owned
        with tempfile.TemporaryDirectory() as tmp_probe:
            with redirect_stdout(io.StringIO()):
                st_probe = cmd_init(
                    Path(tmp_probe), agent="model", explicit_gw=1,
                    bootstrap=bootstrap_base, fixtures=fixtures_base, precomputed_preds_df=preds_base,
                    now_utc=datetime(2026, 9, 1, 10, 0, 0, tzinfo=timezone.utc),
                )
        owned_eids = {p["element_id"] for p in st_probe["squad"]}
        non_owned_mids = [
            e for e in bootstrap_base["elements"]
            if e["element_type"] == 3 and e["id"] not in owned_eids
        ][:2]
        boost_keys = {f"{e['first_name'].lower()} {e['second_name'].lower()}" for e in non_owned_mids}

        team_by_id = {t["id"]: t["name"] for t in bootstrap_base["teams"]}
        pos_by_etype = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

        for gw in range(1, 8):
            bs_g = json.loads(json.dumps(bootstrap_base))
            for ev in bs_g["events"]:
                ev["finished"] = ev["id"] < gw
                ev["is_next"] = ev["id"] == gw
            if gw == 7:
                for el in bs_g["elements"]:
                    if el["id"] in owned_eids:
                        el["now_cost"] = int(el["now_cost"]) + 4  # +0.4m rise -> +0.2m selling profit

            pr_g = preds_base.copy()
            if gw == 7:
                pr_g.loc[pr_g["player_key"].isin(boost_keys), "expected_points"] = 25.0

            # Actuals for GW gw: make first boosted player play 0 min on GW7 so VC fallback + autosub runs!
            live_els = []
            for el in bs_g["elements"]:
                pk = f"{el['first_name'].lower()} {el['second_name'].lower()}"
                if gw == 7 and el["id"] == non_owned_mids[0]["id"]:
                    mins, pts = 0, 0.0
                else:
                    mins, pts = 90, float(3 + (el["id"] + gw) % 7)
                live_els.append({"id": el["id"], "stats": {"minutes": mins, "total_points": pts}})
                sim_rows.append(
                    {
                        "gameweek": gw,
                        "player_key": pk,
                        "player_name": f"{el['first_name']} {el['second_name']}",
                        "position": pos_by_etype[el["element_type"]],
                        "team": team_by_id[el["team"]],
                        "value": int(el["now_cost"]),
                        "expected_points_total": float(pr_g.loc[pr_g["player_key"] == pk, "expected_points"].iloc[0]),
                        "last5_pred": float(pr_g.loc[pr_g["player_key"] == pk, "last5_pred"].iloc[0]),
                        "total_points": pts,
                        "minutes": mins,
                    }
                )
            per_gw_bootstrap[gw] = bs_g
            per_gw_preds[gw] = pr_g
            per_gw_live[gw] = {"elements": live_els}

        # 1. Run backtest engine (src/simulate.py)
        bt_ds = SeasonDataset(pd.DataFrame(sim_rows))
        bt_res = run_season_simulation(bt_ds, OptimizingAgent("ModelAgent", score_source="expected_points_total"))

        # 2. Run play_live engine step by step (init -> decide -> settle for GW1..7)
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            with redirect_stdout(io.StringIO()):
                cmd_init(
                    root, agent="model", explicit_gw=1,
                    bootstrap=per_gw_bootstrap[1], fixtures=fixtures_base, precomputed_preds_df=per_gw_preds[1],
                    now_utc=datetime(2026, 9, 1, 10, 0, 0, tzinfo=timezone.utc),
                )
                # Also initialize shadow agents so status command can be verified
                cmd_init(
                    root, agent="last5", explicit_gw=1,
                    bootstrap=per_gw_bootstrap[1], fixtures=fixtures_base, precomputed_preds_df=per_gw_preds[1],
                    now_utc=datetime(2026, 9, 1, 10, 0, 0, tzinfo=timezone.utc),
                )
                cmd_init(
                    root, agent="notransfers", explicit_gw=1,
                    bootstrap=per_gw_bootstrap[1], fixtures=fixtures_base, precomputed_preds_df=per_gw_preds[1],
                    now_utc=datetime(2026, 9, 1, 10, 0, 0, tzinfo=timezone.utc),
                )

            for gw in range(1, 8):
                now_pre = datetime(2026, 9, gw, 10, 0, 0, tzinfo=timezone.utc)
                bs_settle = json.loads(json.dumps(per_gw_bootstrap[gw]))
                for ev in bs_settle["events"]:
                    if ev["id"] == gw:
                        ev["finished"] = True
                with redirect_stdout(io.StringIO()):
                    for ag in ("model", "last5", "notransfers"):
                        cmd_decide(
                            root, agent=ag, explicit_gw=gw,
                            bootstrap=per_gw_bootstrap[gw], fixtures=fixtures_base, precomputed_preds_df=per_gw_preds[gw],
                            now_utc=now_pre,
                        )
                        cmd_settle(
                            root, gw=gw, agent=ag,
                            bootstrap=bs_settle, live_event_data=per_gw_live[gw],
                        )

            st_final = json.loads(state_path_for_agent(root, "model").read_text(encoding="utf-8"))
            # Verify FT banked up to 5 by GW6/GW7 and exact point-for-point match with backtest!
            self.assertEqual(len(st_final["history"]), 7)
            for bt_rec, live_rec in zip(bt_res.gw_records, st_final["history"]):
                self.assertEqual(bt_rec.gameweek, live_rec["gameweek"])
                self.assertAlmostEqual(bt_rec.net_points, live_rec["net_points"], places=6)
                self.assertEqual(bt_rec.hit_points, live_rec["hit_points"])
                self.assertEqual(bt_rec.n_transfers, live_rec["n_transfers"])
                self.assertEqual(bt_rec.effective_captain, live_rec["effective_captain"])
                self.assertEqual(bt_rec.bank_tenths, live_rec["bank_tenths"])
            self.assertAlmostEqual(bt_res.summary_dict()["total_points"], st_final["total_points"], places=6)
            # Check GW6 had max 5 banked FTs entering GW7
            dec7 = json.loads(decision_log_path(root, 7, agent="model").read_text(encoding="utf-8"))
            self.assertEqual(dec7["free_transfers_before"], rules.MAX_FREE_TRANSFERS)

            # Verify status output includes noise warning and all shadow columns
            buf = io.StringIO()
            with redirect_stdout(buf):
                status_df, _ = cmd_status(root)
            out_txt = buf.getvalue()
            self.assertIn(NOISE_WARNING, out_txt)
            self.assertEqual(len(status_df), 7)
            self.assertIn("last5_cum", status_df.columns)
            self.assertIn("notr_cum", status_df.columns)

    def test_hit_accounting_and_bootstrap_ci_at_8_gws(self) -> None:
        """2 transfers with 1 FT incurs -4 hit matching backtest; status computes 95% CI once >= 8 GWs settled."""
        gw_specs = {
            gw: {
                "finished": False,
                "is_next": gw == 1,
                "deadline_time": f"2026-10-{gw:02d}T12:00:00Z",
                "average_entry_score": 48,
            }
            for gw in range(1, 9)
        }
        bs_base, fixtures_base, preds_base = _make_mock_universe(gw_specs=gw_specs)

        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get", side_effect=_forbid_network):
            root = Path(tmp)
            with redirect_stdout(io.StringIO()):
                st1 = cmd_init(
                    root, agent="model", explicit_gw=1, bootstrap=bs_base, fixtures=fixtures_base,
                    precomputed_preds_df=preds_base, now_utc=datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc),
                )
                cmd_init(
                    root, agent="last5", explicit_gw=1, bootstrap=bs_base, fixtures=fixtures_base,
                    precomputed_preds_df=preds_base, now_utc=datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc),
                )

            owned_eids = {p["element_id"] for p in st1["squad"]}
            # Pick 2 non-owned cheap MIDs to boost massively at GW2 -> forces 2 transfers with 1 FT = -4 hit!
            non_owned_mids = [
                e for e in bs_base["elements"] if e["element_type"] == 3 and e["id"] not in owned_eids
            ][:2]
            boost_keys = {f"{e['first_name'].lower()} {e['second_name'].lower()}" for e in non_owned_mids}

            for gw in range(1, 9):
                bs_g = json.loads(json.dumps(bs_base))
                for ev in bs_g["events"]:
                    ev["finished"] = ev["id"] < gw
                    ev["is_next"] = ev["id"] == gw
                pr_g = preds_base.copy()
                if gw == 2:
                    pr_g.loc[pr_g["player_key"].isin(boost_keys), "expected_points"] = 25.0
                bs_fin = json.loads(json.dumps(bs_g))
                for ev in bs_fin["events"]:
                    if ev["id"] == gw:
                        ev["finished"] = True
                live_g = {
                    "elements": [
                        {"id": e["id"], "stats": {"minutes": 90, "total_points": 4 + (e["id"] + gw) % 6}}
                        for e in bs_base["elements"]
                    ]
                }
                now_pre = datetime(2026, 10, gw, 10, 0, tzinfo=timezone.utc)
                with redirect_stdout(io.StringIO()):
                    dec_m = cmd_decide(
                        root, agent="model", explicit_gw=gw, bootstrap=bs_g, fixtures=fixtures_base,
                        precomputed_preds_df=pr_g, now_utc=now_pre,
                    )
                    set_m = cmd_settle(root, gw=gw, agent="model", bootstrap=bs_fin, live_event_data=live_g)
                    cmd_decide(
                        root, agent="last5", explicit_gw=gw, bootstrap=bs_g, fixtures=fixtures_base,
                        precomputed_preds_df=pr_g, now_utc=now_pre,
                    )
                    cmd_settle(root, gw=gw, agent="last5", bootstrap=bs_fin, live_event_data=live_g)

                if gw == 2:
                    self.assertEqual(len(dec_m["transfers_in"]), 2)
                    self.assertEqual(dec_m["free_transfers_before"], 1)
                    self.assertEqual(dec_m["hit_cost"], 4)
                    self.assertEqual(set_m["hit_points"], 4)

            buf = io.StringIO()
            with redirect_stdout(buf):
                status_df, info = cmd_status(root)
            self.assertEqual(len(status_df), 8)
            self.assertIsNotNone(info["ci_vs_last5"])
            self.assertIn("Bootstrap 95% CI", buf.getvalue())
            self.assertIn(NOISE_WARNING, buf.getvalue())


if __name__ == "__main__":
    unittest.main()
