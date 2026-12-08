import json
import tempfile
import unittest
from pathlib import Path

from federated.experiments.catalog import collect_experiments, report_for
from federated.monitoring.dashboard_server import (build_live_rabbitmq_run, collect_dashboard_live,
                                                   collect_dashboard_runs, collect_live_status, collect_runs, read_json)
from federated.monitoring.live_status import StatusReporter, write_json_atomic


class ArchitectureRunsDashboardTests(unittest.TestCase):
    def test_dashboard_follows_http_in_the_additional_results_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            primary, additional = root / "rabbitmq", root / "http"
            StatusReporter(primary / "live/coordinator.json", run_id="old-rabbit", phase="finished")
            folder = additional / "experiment-catalog/topology-test"
            launcher = StatusReporter(folder / "status.json", transport="http", experiment="topology",
                                      mode="fixed", status="running", num_clients=3, total_rounds=3,
                                      local_epochs=10, partition="iid", algorithm="fedavg", architecture="leaf_cnn")

            live = collect_dashboard_live(primary, (additional,))
            self.assertEqual(live["results_root"], str(additional))
            self.assertEqual(live["active_run"]["coordination"], "Fixed HTTP coordinator")

            write_json_atomic(folder / "fixed/http-fedavg-iid-test.json", {
                "run_id": "http-fixed", "partition": "iid", "transport": "direct_http",
                "rounds": [], "global_test": {"accuracy": 0.25},
            })
            write_json_atomic(primary / "fedavg-rabbit-test.json", {
                "run_id": "rabbit-saved", "rounds": [], "global_test": {"accuracy": 0.50},
            })
            launcher.update(status="complete", phase="Results saved")
            saved = collect_dashboard_runs(primary, (additional,))["runs"]
            self.assertEqual({run["runId"] for run in saved}, {"http-fixed", "rabbit-saved"})
            topology = next(card for card in collect_experiments(primary, (additional,)) if card["key"] == "topology")
            self.assertEqual(topology["report"]["rows"], [["Fixed HTTP", "25.00%", "Fixed coordinator"]])
            self.assertIsNone(collect_dashboard_live(primary, (additional,))["active_run"])

    def test_equal_farm_live_run_can_plot_the_sample_weighted_pair(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "experiment-catalog/aggregation-test"
            metric = {"round": 1, "validation": {"accuracy": 0.25, "loss": 3.0}}
            write_json_atomic(folder / "manual-models.json", {"models": {"fedavg": {
                "aggregation_rule": "sample_weighted", "partition": "iid", "rounds": [metric],
            }}})
            coordinator = {"run_id": "equal-test", "partition": "iid", "aggregation_rule": "equal_client",
                           "config": {"output_dir": str(folder)}}
            equal = build_live_rabbitmq_run(root, coordinator, [])
            self.assertEqual(equal["referenceRounds"], [metric])
            standalone = build_live_rabbitmq_run(root, dict(coordinator, partition="dirichlet_alpha_0.5"), [])
            self.assertEqual(standalone["referenceRounds"], [])

    def test_manual_rabbitmq_catalog_result_is_available_in_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = root / "experiment-catalog/training-test/fedprox-sample_weighted/fedprox-test.json"
            write_json_atomic(result, {"run_id": "manual-fedprox", "algorithm": "fedprox",
                                       "rounds": [], "global_test": {"accuracy": 0.25}})
            runs = collect_runs(root)["runs"]
            self.assertEqual([run["runId"] for run in runs], ["manual-fedprox"])
            self.assertEqual(runs[0]["type"], "rabbitmq")

    def test_rotating_only_catalog_run_shows_its_stage_and_own_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "experiment-catalog" / "topology-test"
            experiment = StatusReporter(folder / "status.json", transport="http", experiment="topology",
                                        mode="rotating", status="running", num_clients=3, total_rounds=3,
                                        local_epochs=10, partition="iid", algorithm="fedavg", architecture="leaf_cnn")
            self.assertEqual(collect_live_status(root)["coordinator"]["stage"], "rotating")

            write_json_atomic(folder / "rotating/rotating-fedavg-iid-test.json", {
                "global_test": {"accuracy": 0.25},
                "rounds": [{"aggregator_id": f"farm-{i}"} for i in range(1, 4)],
            })
            experiment.update(status="complete", phase="Results saved")
            report = report_for("topology", folder)
            self.assertEqual(report["rows"], [["Rotating HTTP", "25.00%", "farm-1, farm-2, farm-3"]])

    def test_http_catalog_follows_rotating_leader_and_retains_last_commit_on_dropout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "experiment-catalog" / "dropout-test"
            experiment = StatusReporter(folder / "status.json", transport="http", experiment="dropout",
                                        status="running", num_clients=3, total_rounds=3, local_epochs=10,
                                        partition="iid", algorithm="fedavg", architecture="leaf_cnn")
            self.assertEqual(collect_live_status(root)["coordinator"]["coordination"], "Fixed HTTP coordinator")
            live = folder / "rotating/live"
            write_json_atomic(live / "stage.json", {"phase": "preparing"})
            StatusReporter(live / "rounds/round-0001.json", run_id="rotating-test", round=1,
                           phase="committed", metrics={"round": 1, "participants": ["farm-1", "farm-2", "farm-3"],
                                                        "validation": {"accuracy": 0.25}})
            round_two = StatusReporter(live / "rounds/round-0002.json", run_id="rotating-test", round=2,
                                       phase="collecting", aggregator_id="farm-2", accepted_farms=[])
            farm = StatusReporter(live / "workers/farm-3.json", phase="training", status="running",
                                  round=2, epoch=4, local_epochs=10)
            active = collect_live_status(root)
            self.assertEqual(active["coordinator"]["aggregator_id"], "farm-2")
            self.assertEqual(active["workers"][2]["epoch"], 4)
            self.assertEqual(active["active_run"]["roundCount"], 1)

            farm.update(phase="dropped", status="stopped", event="HTTP 503")
            round_two.update(phase="failed", failures={"farm-3": "HTTP 503"})
            experiment.update(status="complete", phase="Results saved")
            saved = collect_live_status(root)
            self.assertIsNone(saved["active_run"])
            self.assertFalse(saved["workers"][2]["process_alive"])
            self.assertEqual(saved["workers"][2]["phase"], "dropped")
            self.assertEqual(saved["coordinator"]["last_committed_version"], 1)

    def test_pi_lan_export_is_visible_and_native_result_takes_precedence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = {
                "run_id": "lan-1", "algorithm": "fedavg", "partition": "dirichlet_alpha_0.5",
                "rounds": [{"round": 1, "participants": ["farm-1", "farm-2"], "status": "partial_quorum"}],
                "global_test": {"accuracy": 0.1, "macro_f1": 0.04, "samples": 195},
            }
            export = root / "raspberry-pi-lan" / "pi-lan-sample" / "partial-1" / "result.json"
            export.parent.mkdir(parents=True)
            export.write_text(json.dumps(result))
            runs = collect_runs(root)["runs"]
            self.assertEqual([run["runId"] for run in runs], ["lan-1"])
            self.assertIn("Raspberry Pi coordinator", runs[0]["locality"])

            native = root / "rabbitmq" / "pi-lan-sample" / "partial-1" / "fedavg-lan-1.json"
            native.parent.mkdir(parents=True)
            native.write_text(json.dumps(result))
            runs = collect_runs(root)["runs"]
            self.assertEqual([run["source"] for run in runs], [str(native.relative_to(root))])

    def test_collect_runs_exposes_peer_gossip_as_in_process_simulation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "gossip-ring-20261122"
            run_dir.mkdir()
            result = {
                "experiment_type": "peer_gossip_ring_simulation", "run_id": "gossip-1",
                "status": "complete", "config": {"partition": "iid", "architecture": "leaf_cnn"},
                "farm_metadata": [{"farm_id": "farm-1", "train_samples": 10,
                                    "represented_classes": 2, "class_counts": {"healthy": 5, "rust": 5}},
                                   {"farm_id": "farm-2", "train_samples": 10,
                                    "represented_classes": 2, "class_counts": {"healthy": 5, "rust": 5}}],
                "global_class_counts": {"healthy": 10, "rust": 10},
                "split_counts": {"test": 4},
                "rounds": [{"round": 1, "mean_validation_accuracy": 0.5,
                            "mean_validation_macro_f1": 0.4,
                            "directed_messages": 2,
                            "estimated_model_payload_bytes": 200,
                            "edge_rms_disagreement_after_gossip": 0.01,
                            "local_training": [{"farm_id": "farm-1", "loss": 1.2},
                                                {"farm_id": "farm-2", "loss": 1.0}]}],
                "final_test_by_farm": {
                    "farm-1": {"accuracy": 0.5, "macro_f1": 0.4, "samples": 4},
                    "farm-2": {"accuracy": 0.25, "macro_f1": 0.2, "samples": 4}},
                "mean_final_test_accuracy": 0.375, "mean_final_test_macro_f1": 0.3,
                "estimated_parameter_payload_bytes": 200,
                "elapsed_seconds_single_run": 3.0,
            }
            (run_dir / "gossip-ring-results.json").write_text(json.dumps(result))
            runs = collect_runs(root)["runs"]

        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["coordination"], "Peer-to-peer ring gossip simulation")
        self.assertIn("no network", runs[0]["locality"])
        self.assertEqual(runs[0]["roundCount"], 1)
        self.assertEqual(runs[0]["test"]["accuracy"], 0.375)
        self.assertEqual(runs[0]["farms"][0]["test"]["accuracy"], 0.5)
        self.assertEqual(runs[0]["rounds"][0]["messages"], 2)

    def test_collect_runs_exposes_external_plantdoc_validation_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            external = root / "external-validation" / "plantdoc"
            external.mkdir(parents=True)
            (external / "plantdoc-evaluation.json").write_text(json.dumps({
                "status": "complete", "dataset": "PlantDoc official test split",
                "source_repository": "https://example.test/dataset", "source_commit": "abc123",
                "license": "CC BY 4.0", "image_count": 236, "category_count": 27,
                "scope_note": "External benchmark only.",
                "across_seed_summary": {"accuracy_top1": {"n": 3, "mean": 0.04,
                                                              "population_sd": 0.002}},
                "models": [{"model": "seed-a", "accuracy_top1": 0.04,
                            "macro_f1_27_classes": 0.03, "macro_recall_27_classes": 0.04,
                            "top1_prediction_coverage_in_mapped_classes": 0.65,
                            "ece_top1_15_bins": 0.6}],
            }))
            output = collect_runs(root)

        validation = output["externalValidation"]
        self.assertEqual(validation["status"], "complete")
        self.assertEqual(validation["imageCount"], 236)
        self.assertEqual(validation["categoryCount"], 27)
        self.assertEqual(validation["acrossSeedSummary"]["accuracy_top1"]["mean"], 0.04)
        self.assertEqual(validation["models"][0]["ece"], 0.6)

    def test_json_cache_refreshes_when_artifact_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            path.write_text(json.dumps({"state": "old"}))
            self.assertEqual(read_json(path)["state"], "old")
            path.write_text(json.dumps({"state": "new and longer"}))
            self.assertEqual(read_json(path)["state"], "new and longer")

    def test_collect_runs_includes_fixed_and_rotating_cnn_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "prepared" / "data"
            data_dir.mkdir(parents=True)
            (data_dir / "summary.json").write_text(json.dumps({"classes": ["healthy"]}))
            (data_dir / "train.json").write_text(json.dumps([
                {"class_name": "healthy"}, {"class_name": "disease"}]))
            (data_dir / "partition-iid.json").write_text(json.dumps({"clients": [
                {"client_id": "farm-1", "train_indices": [0]},
                {"client_id": "farm-2", "train_indices": [1]},
            ]}))
            comparison = root / "architecture-comparison"
            fixed_dir = comparison / "fixed"
            rotating_dir = comparison / "rotating"
            fixed_dir.mkdir(parents=True)
            rotating_dir.mkdir(parents=True)
            fixed = {
                "run_id": "fixed-1", "architecture": "leaf_cnn", "partition": "iid",
                "algorithm": "fedavg", "aggregation_rule": "sample_weighted",
                "farms": ["farm-1", "farm-2"], "rounds": [
                    {"round": 1, "status": "complete", "participants": ["farm-1", "farm-2"],
                     "sample_count": 2, "model_version": 1,
                     "validation": {"accuracy": 0.5, "loss": 0.8}}],
                "global_test": {"accuracy": 0.5, "macro_f1": 0.4, "samples": 2},
                "communication_entity_body_bytes": 100, "elapsed_seconds": 1.2,
                "config": {"num_clients": 2, "rounds": 1, "local_epochs": 1,
                           "image_size": 48, "seed": 7,
                           "output_dir": str(root / "prepared")},
            }
            rotating = {
                **fixed, "run_id": "rotating-1", "transport": "direct_http_rotating_aggregator",
                "rounds": [{**fixed["rounds"][0], "aggregator_id": "farm-1",
                            "next_aggregator_id": "farm-2", "status": "committed"}],
                "network_entity_body_bytes": 125,
            }
            (fixed_dir / "http-fedavg-fixed-1.json").write_text(json.dumps(fixed))
            (rotating_dir / "rotating-fedavg-rotating-1.json").write_text(json.dumps(rotating))
            runs = collect_runs(root)["runs"]

        self.assertEqual({run["runId"] for run in runs}, {"fixed-1", "rotating-1"})
        by_id = {run["runId"]: run for run in runs}
        self.assertEqual(by_id["fixed-1"]["coordination"], "Fixed HTTP coordinator")
        self.assertEqual(by_id["rotating-1"]["coordination"], "Rotating HTTP aggregator")
        self.assertEqual(by_id["rotating-1"]["rounds"][0]["aggregator_id"], "farm-1")
        self.assertEqual(by_id["fixed-1"]["payloadBytes"], 100)
        self.assertEqual(by_id["rotating-1"]["payloadBytes"], 125)
        self.assertEqual(by_id["rotating-1"]["test"]["accuracy"], 0.5)

    def test_collect_runs_exposes_matched_dropout_as_archived_aborted_architectures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pair = {}
            for architecture in ("fixed", "rotating"):
                pair[architecture] = {
                    "architecture": architecture, "run_id": f"{architecture}-run",
                    "partition": "dirichlet_alpha_0.5", "algorithm": "fedavg",
                    "aggregation_rule": "sample_weighted", "status": "aborted",
                    "failed_round": 2, "last_committed_model_version": 1,
                    "farms": ["farm-1", "farm-2", "farm-3"],
                    "dropout": {"farm_id": "farm-3", "round": 2},
                    "rounds": [
                        {"round": 1, "model_version": 1, "status": "complete",
                         "participants": ["farm-1", "farm-2", "farm-3"]},
                        {"round": 2, "model_version": 2, "status": "aborted",
                         "participants": ["farm-1", "farm-2"], "failed_farm": "farm-3",
                         "aggregator_id": "farm-2"}],
                    "config": {"seed": 17}, "error": "simulated 503"}
            (root / "dropout-comparison-latest.json").write_text(json.dumps(
                {"experiment_type": "matched_worker_dropout_comparison",
                 "architectures": pair}))
            runs = collect_runs(root)["runs"]
        self.assertEqual(len(runs), 2)
        self.assertEqual({run["coordination"] for run in runs},
                         {"Fixed HTTP coordinator", "Rotating HTTP aggregator"})
        self.assertTrue(all(run["status"] == "aborted" for run in runs))
        self.assertTrue(all(run["lastCommittedModelVersion"] == 1 for run in runs))
        self.assertTrue(all(run["rounds"][-1]["status"] == "aborted" for run in runs))
        rotating = next(run for run in runs if run["coordination"] == "Rotating HTTP aggregator")
        self.assertEqual(rotating["rounds"][-1]["aggregator_id"], "farm-2")

    def test_collect_runs_shows_centralized_federated_seed_summary_without_farm_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics = {}
            for name, mean in (("central", 0.2), ("fixed", 0.18), ("rotating", 0.18)):
                metrics[f"{name}_accuracy"] = {"n": 3, "mean": mean,
                                                "population_sd": 0.01,
                                                "min": mean - 0.01, "max": mean + 0.01}
                metrics[f"{name}_macro_f1"] = {"n": 3, "mean": mean / 2,
                                               "population_sd": 0.005,
                                               "min": mean / 2 - 0.005,
                                               "max": mean / 2 + 0.005}
            summary = {"iid": metrics}
            (root / "centralized-comparison-latest.json").write_text(json.dumps({
                "experiment_type": "centralized_federated_matrix",
                "status": "complete", "protocol": {"seeds": [7, 8, 9],
                    "partitions": ["iid"], "rounds": 4, "local_epochs": 2,
                    "pooled_epochs": 8, "test_samples": 312},
                "summary": summary, "rows": []}))
            (root / "extended-diagnostics.json").write_text(json.dumps({
                "stability_definition": "population SD of validation-accuracy changes",
                "round_stability": {"iid": {
                    "fixed": {"mean": 0.02, "population_sd": 0.003},
                    "rotating": {"mean": 0.02, "population_sd": 0.003}}},
                "per_farm_test": {"iid": {"farm-1": {
                    "test_samples_per_seed": {"min": 4, "max": 5},
                    "metrics": {"accuracy": {"mean": 0.3, "population_sd": 0.02},
                                "macro_f1": {"mean": 0.25, "population_sd": 0.01}}}}},
                "per_class_recall": {"iid": [{"class_index": 0,
                    "class_name": "healthy", "test_support_per_seed": 8,
                    "fixed": {"mean": 0.5, "population_sd": 0.1},
                    "rotating": {"mean": 0.5, "population_sd": 0.1}}]}}))
            runs = collect_runs(root)["runs"]
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run["coordination"], "Centralized vs. federated summary")
        self.assertEqual(run["summaryType"], "centralized_federated_matrix")
        self.assertEqual(run["farms"], [])
        by_name = {model["name"]: model for model in run["models"]}
        self.assertEqual(by_name["Centralized pooled" ]["accuracy"], 0.2)
        self.assertEqual(by_name["Centralized pooled"]["accuracySd"], 0.01)
        self.assertEqual(by_name["Fixed HTTP coordinator"]["stability"], 0.02)
        self.assertEqual(run["perFarmTest"][0]["samplesMax"], 5)
        self.assertEqual(run["perClassRecall"][0]["class_name"], "healthy")

    def test_collect_runs_shows_pooled_fedavg_fedprox_summary_without_live_farms(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary_dir = root / "centralized-baseline"
            summary_dir.mkdir()
            metrics = {}
            for name, value in (("central", 0.4), ("fedavg", 0.25), ("fedprox", 0.2)):
                metrics[f"{name}_accuracy"] = {"n": 3, "mean": value,
                                                "population_sd": 0.02}
                metrics[f"{name}_macro_f1"] = {"n": 3, "mean": value / 2,
                                               "population_sd": 0.01}
            (summary_dir / "centralized-replicate-comparison-latest.json").write_text(json.dumps({
                "experiment_type": "centralized_replicate_comparison", "status": "complete",
                "protocol": {"seeds": [7, 8, 9], "partitions": ["iid"], "rounds": 20,
                             "local_epochs": 1, "pooled_epochs": 20, "test_samples": 780,
                             "fedprox_mu": 0.01},
                "summary": {"iid": metrics}, "rows": []}))
            (root / "replicate-summary.json").write_text(json.dumps({
                "class_names": ["healthy"],
                "aggregates": [
                    {"partition": "iid", "method": "fedavg",
                     "s_delta_accuracy": {"mean": 0.04, "sample_sd": 0.01},
                     "per_class_recall_mean": [0.6], "per_class_recall_sample_sd": [0.1],
                     "per_class_support_mean": [8]},
                    {"partition": "iid", "method": "fedprox_mu_0.01",
                     "s_delta_accuracy": {"mean": 0.03, "sample_sd": 0.005},
                     "per_class_recall_mean": [0.7], "per_class_recall_sample_sd": [0.08],
                     "per_class_support_mean": [8]},
                ],
                "per_farm_aggregates": [
                    {"partition": "iid", "method": method, "farm": farm,
                     "accuracy": {"mean": accuracy, "sample_sd": 0.02},
                     "macro_f1": {"mean": accuracy - 0.05, "sample_sd": 0.01},
                     "samples_mean": 10}
                    for method, accuracy in (("fedavg", 0.24), ("fedprox_mu_0.01", 0.21))
                    for farm in ("farm-1", "farm-2", "farm-3")
                ]}))
            runs = collect_runs(root)["runs"]
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual(run["summaryType"], "centralized_federated_matrix")
        self.assertEqual(run["summaryScope"], "optimizer_comparison")
        self.assertEqual(run["farms"], [])
        by_name = {model["name"]: model for model in run["models"]}
        self.assertEqual(set(by_name), {"Centralized pooled", "FedAvg", "FedProx"})
        self.assertEqual(by_name["FedAvg"]["accuracy"], 0.25)
        self.assertEqual(by_name["FedProx"]["macroF1Sd"], 0.01)
        self.assertEqual(by_name["FedAvg"]["stability"], 0.04)
        self.assertEqual(len(run["perFarmTest"]), 3)
        self.assertEqual(run["perFarmTest"][0]["models"]["FedAvg"]["accuracy"], 0.24)
        self.assertEqual(run["perClassRecall"][0]["FedProx"]["mean"], 0.7)
        self.assertEqual(run["perClassRecall"][0]["FedProx"]["sample_sd"], 0.08)


if __name__ == "__main__":
    unittest.main()
