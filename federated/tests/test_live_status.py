from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import tempfile
import unittest
from pathlib import Path

from federated.monitoring.dashboard_server import collect_live_status
from federated.monitoring.live_status import StatusReporter, process_is_fresh, utc_now


class LiveStatusTests(unittest.TestCase):
    def test_reporter_atomically_persists_process_status(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workers" / "farm-1.json"
            reporter = StatusReporter(path, role="farm", farm_id="farm-1", status="ready")
            reporter.update(status="training", round=2)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["farm_id"], "farm-1")
            self.assertEqual(payload["status"], "training")
            self.assertEqual(payload["round"], 2)
            self.assertTrue(process_is_fresh(payload))

    def test_live_api_lists_missing_farms_as_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            result = collect_live_status(Path(directory))
            self.assertFalse(result["coordinator"]["run_active"])
            self.assertEqual([row["farm_id"] for row in result["workers"]],
                             ["farm-1", "farm-2", "farm-3"])
            self.assertTrue(all(not row["process_alive"] for row in result["workers"]))

    def test_active_experiment_exists_before_its_first_round(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reporter = StatusReporter(root / "live" / "coordinator.json", role="coordinator",
                                      run_id="fresh-run", phase="starting", algorithm="fedprox",
                                      partition="dirichlet_alpha_1.0", total_rounds=3,
                                      config={"fedprox_mu": 0.1}, payload_bytes=0)
            live = collect_live_status(root)["active_run"]
            self.assertEqual((live["algorithm"], live["partition"]), ("fedprox", "dirichlet_alpha_1.0"))
            self.assertEqual((live["roundCount"], live["plannedRounds"]), (0, 3))
            self.assertNotIn("test", live)
            reporter.update(phase="finished")
            self.assertIsNone(collect_live_status(root)["active_run"])

    def test_live_api_relays_remote_worker_status_from_coordinator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "live"
            reporter = StatusReporter(root / "coordinator.json", role="coordinator",
                                      status="collecting", phase="collecting_updates",
                                      run_id="run-1")
            worker = {"farm_id": "farm-2", "status": "training", "phase": "training",
                      "run_id": "run-1", "updated_at": utc_now()}
            reporter.update(workers={"farm-2": worker})
            result = collect_live_status(Path(directory))
            farm = next(row for row in result["workers"] if row["farm_id"] == "farm-2")
            self.assertTrue(farm["process_alive"])
            self.assertEqual(farm["source"], "rabbitmq_status")
            self.assertEqual(farm["phase"], "training")

    def test_stale_worker_files_do_not_appear_online(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "live"
            old = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
            worker_path = root / "workers" / "farm-2.json"
            worker_path.parent.mkdir(parents=True)
            worker_path.write_text(json.dumps({"farm_id": "farm-2", "status": "ready",
                                               "phase": "waiting_for_round", "updated_at": old}),
                                   encoding="utf-8")
            result = collect_live_status(Path(directory))
            farm = next(row for row in result["workers"] if row["farm_id"] == "farm-2")
            self.assertFalse(farm["process_alive"])
            self.assertIn("stale", farm["event"])

    def test_finished_worker_stays_visible_without_counting_as_active(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "live"
            StatusReporter(root / "workers" / "farm-1.json", role="farm", farm_id="farm-1",
                           status="finished", phase="finished", event="Global model saved; farm client exited")
            result = collect_live_status(Path(directory))
            self.assertEqual(result["workers"][0]["phase"], "finished")
            self.assertFalse(result["workers"][0]["process_alive"])
            self.assertFalse(result["system_active"])

    def test_local_stop_overrides_in_flight_ready_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "live"
            previous_ready = {"farm_id": "farm-3", "run_id": "run-1", "status": "ready",
                              "phase": "waiting_for_round", "updated_at": utc_now()}
            StatusReporter(root / "coordinator.json", role="coordinator", phase="collecting_updates",
                           run_id="run-1", workers={"farm-3": previous_ready})
            for farm in ("farm-1", "farm-2"):
                StatusReporter(root / "workers" / f"{farm}.json", farm_id=farm, status="ready")
            StatusReporter(root / "workers" / "farm-3.json", farm_id="farm-3", status="stopped")
            result = collect_live_status(Path(directory))
            self.assertEqual(sum(row["process_alive"] for row in result["workers"]), 2)
            self.assertEqual(result["workers"][2]["status"], "stopped")

    def test_finished_run_quorum_is_historical_while_one_worker_is_live(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "live"
            old = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
            StatusReporter(root / "coordinator.json", role="coordinator", status="finished",
                           phase="finished", run_id="old-run", round=2, total_rounds=2,
                           quorum=3, accepted_farms=["farm-1", "farm-2", "farm-3"])
            coordinator_path = root / "coordinator.json"
            coordinator = json.loads(coordinator_path.read_text(encoding="utf-8"))
            coordinator["updated_at"] = old
            coordinator_path.write_text(json.dumps(coordinator), encoding="utf-8")
            StatusReporter(root / "workers" / "farm-1.json", role="farm", farm_id="farm-1",
                           status="ready", phase="waiting_for_round")
            result = collect_live_status(Path(directory))
            self.assertFalse(result["coordinator"]["run_active"])
            online = [farm["farm_id"] for farm in result["workers"] if farm["process_alive"]]
            self.assertEqual(online, ["farm-1"])
            self.assertEqual(len(result["coordinator"]["accepted_farms"]), 3)


if __name__ == "__main__":
    unittest.main()
