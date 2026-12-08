"""Definitions and measured views for the dashboard's eight experiments."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

from federated.monitoring.live_status import process_is_fresh


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "federated/results"
EXPERIMENTS = {
    "training": ("Centralized CNN vs. FedAvg vs. FedProx", "Accuracy and macro-F1 on a shared test set", "Local model training"),
    "aggregation": ("Sample-weighted vs. equal-client averaging", "Effect of the aggregation rule across partitions", "Local model training"),
    "topology": ("Fixed vs. rotating HTTP coordinator", "Compare final tensors and follow leadership by round", "Independent HTTP processes"),
    "dropout": ("HTTP farm dropout", "Observe the aborted round and the last committed version", "Independent HTTP processes"),
    "rabbitmq": ("RabbitMQ on Windows and Raspberry Pi", "Record participants, quorum, committed rounds and timeouts", "Local broker or two-host Wi-Fi"),
    "simulation": ("Hierarchical averaging and directed ring", "Inspect regional averaging and neighbor-only exchanges", "In-process simulation"),
    "plantdoc": ("PlantDoc external evaluation", "Measure transfer to an external dataset with fixed checkpoints", "External test set"),
    "leaflab": ("LeafLab inference", "Measure prediction latency and open the photo app", "Device benchmark"),
}


def read_record(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def metric_table(headers, rows, note):
    return {"headers": headers, "rows": rows, "note": note}


def percent(value):
    return f"{value:.2%}" if isinstance(value, (int, float)) else "—"


def decimal(value, digits=4):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "—"


def model_rows(path, additional=None):
    models = {**read_record(path).get("models", {}), **read_record(additional).get("models", {})}
    rows = []
    for name, model in models.items():
        test = model.get("global_test", {})
        row = [name, percent(test.get("accuracy")), decimal(test.get("macro_f1"))]
        if additional is not None:
            rounds = model.get("rounds", [])
            epochs = rounds[-1].get("accepted_local_epochs", {}) if rounds else {}
            row.append(", ".join(f"{farm}: {count}" for farm, count in sorted(epochs.items())) or "—")
        rows.append(row)
    return rows


def report_for(key: str, folder: Path | None = None) -> dict:
    model_headers = ["Model", "Test accuracy", "Macro-F1"]
    manual = folder and read_record(folder / "status.json").get("mode") == "manual_farms"
    manual_models = folder / "manual-models.json" if manual else None
    if manual:
        model_headers.append("Farm epochs (last round)")
    if key == "training":
        if folder and (manual or (folder / "experiment_results.json").is_file()):
            rows = model_rows(folder / "experiment_results.json", manual_models)
            names = {"centralized": "Centralized", "fedavg": "FedAvg", "fedprox": "FedProx", "fedprox_mu_0.01": "FedProx"}
            return metric_table(model_headers, [[names.get(name, name), *metrics] for name, *metrics in rows],
                                "Farm updates exchanged over RabbitMQ. The last round shows the epochs actually accepted from each farm." if manual
                                else "One-seed terminal run on shared manifests.")
        source = (folder / "baseline/summary.json" if folder else
                  REFERENCE / "expanded-budget-150-alpha05/centralized-baseline-final/summary.json")
        values = read_record(source).get("dirichlet_alpha_0.5", {})
        rows = [[label, percent(values[name + "_accuracy"]["mean"]), decimal(values[name + "_macro_f1"]["mean"])]
                for name, label in (("central", "Centralized"), ("fedavg", "FedAvg"), ("fedprox", "FedProx"))
                if name + "_accuracy" in values]
        return metric_table(model_headers, rows, "Mean over three seeds. Dirichlet α = 0.5, 150 training images per label.")
    if key == "aggregation":
        if folder:
            rows = model_rows(folder / "experiment_results.json", manual_models)
            names = {"fedavg": "Sample-weighted", "fedavg_equal": "Equal-client"}
            return metric_table(["Aggregation rule", *model_headers[1:]], [[names.get(name, name), *metrics] for name, *metrics in rows],
                                "The two FedAvg runs share the initial weights and manifests." +
                                (" Farm workers were started in separate terminals." if manual else ""))
        rows = [[row["partition"], percent(row["weighted_accuracy_mean"]), percent(row["equal_accuracy_mean"])]
                for row in read_record(REFERENCE / "aggregation-matrix/matrix-summary.json").get("aggregates", [])]
        return metric_table(["Partition", "Sample-weighted", "Equal-client"], rows, "Mean test accuracy from 12 paired runs.")
    if key == "topology":
        if folder:
            mode = read_record(folder / "status.json").get("mode")
            if mode in ("fixed", "rotating"):
                pattern = "http-fed*.json" if mode == "fixed" else "rotating-fed*.json"
                result = read_record(next((folder / mode).glob(pattern), None))
                test = result.get("global_test", {})
                leaders = ("Fixed coordinator" if mode == "fixed" else
                           ", ".join(row["aggregator_id"] for row in result.get("rounds", [])))
                rows = [[f"{mode.title()} HTTP", percent(test.get("accuracy")), leaders]] if result else []
                return metric_table(["Architecture", "Accuracy", "Leaders"], rows,
                                    "Single topology run. Use --mode both for the matched tensor comparison.")
            data = read_record(next(folder.glob("comparison-*.json"), None))
            rows = [["Fixed HTTP", percent(data.get("fixed_accuracy")), "Fixed coordinator"],
                    ["Rotating HTTP", percent(data.get("rotating_accuracy")), ", ".join(data.get("rotating_round_leaders", []))]] if data else []
            exact = f" Final tensors equal: {data['final_model_exact_match']}." if data else ""
            return metric_table(["Architecture", "Accuracy", "Leaders"], rows, "Matched local HTTP runs." + exact)
        data = read_record(REFERENCE / "architecture-matrix-20261121/summary.json")
        return metric_table(["Partition", "Fixed accuracy", "Rotating accuracy"],
                            [[name, percent(row["fixed_accuracy"]["mean"]), percent(row["rotating_accuracy"]["mean"])]
                             for name, row in data.items()], "Final tensors were equal in all nine matched pairs.")
    if key == "dropout":
        base = folder or REFERENCE / "dropout-comparison-20261121"
        rows = [[name, row.get("dropout", {}).get("farm_id"), row.get("failed_round"), row.get("last_committed_model_version")]
                for name, row in read_record(base / "dropout-comparison-latest.json").get("architectures", {}).items()]
        return metric_table(["Architecture", "Failed farm", "Aborted round", "Last saved version"], rows,
                            "The HTTP barrier requires all invited farms.")
    if key == "rabbitmq":
        path = folder / "summary.json" if folder else REFERENCE / "raspberry-pi-lan/pi-lan-20261123T230448Z/summary.json"
        if folder and (folder / "lan/summary.json").is_file():
            path = folder / "lan/summary.json"
        trials = read_record(path).get("trials", [])
        rows = [[row["case"], row["quorum"], len((row.get("result") or {}).get("rounds", [])), row["expected"]] for row in trials]
        location = "Windows and Raspberry Pi over Wi-Fi" if not folder or path.parent.name == "lan" else "Separate processes on the Windows computer"
        return metric_table(["Case", "Quorum", "Committed rounds", "Outcome"], rows, location)
    if key == "simulation":
        hierarchy = folder / "experiment_results.json" if folder else REFERENCE / "topology-validation/experiment_results.json"
        ring = read_record((folder / "ring" if folder else REFERENCE / "gossip-ring-20261122") / "gossip-ring-results.json")
        rows = [["Hierarchical", value, "Weighted farm → region → global"] for name, value, _ in model_rows(hierarchy) if name == "hierarchical"]
        if ring:
            rows.append(["Directed ring", percent(ring["mean_final_test_accuracy"]), f"{ring['message_count']} in-memory exchanges"])
        return metric_table(["Simulation", "Test accuracy", "Recorded behavior"], rows,
                            "The ring reports the mean of three farm models. The hierarchy evaluates a single global model.")
    if key == "plantdoc":
        data = read_record((folder or REFERENCE / "external-validation/plantdoc") / "plantdoc-evaluation.json")
        models = data.get("models", [])
        rows = [[model["model"], percent(model["accuracy_top1"]), decimal(model["macro_f1_27_classes"]), decimal(model["ece_top1_15_bins"])]
                for model in models]
        if len(models) > 1:
            rows.append(["Mean", percent(fmean(model["accuracy_top1"] for model in models)),
                         decimal(fmean(model["macro_f1_27_classes"] for model in models)),
                         decimal(fmean(model["ece_top1_15_bins"] for model in models))])
        return metric_table(["Checkpoint", "Top-1 accuracy", "Macro-F1", "ECE"], rows,
                            f"External holdout · {data['image_count']} images, {data['category_count']} mapped labels." if data else "Waiting for evaluation.")
    data = read_record(folder / "device-benchmark.json" if folder else REFERENCE / "raspberry-pi-lan/device-benchmark.json")
    rows = [[data["device"], len(data["records"]), decimal(data["median_ms"], 2), decimal(data["p95_ms"], 2)]] if data else []
    return metric_table(["Device", "Inferences", "Median (ms)", "P95 (ms)"], rows,
                        "Includes decoding, resize and model inference. Transfer and browser rendering are outside the timer.")


def collect_experiments(results_root: Path, also_results: tuple[Path, ...] = ()) -> list[dict]:
    catalogs = [root / "experiment-catalog" for root in (results_root, *also_results)]

    def catalog_attempts(key: str) -> list[Path]:
        paths = (path for catalog in catalogs for path in catalog.glob(f"{key}-*/status.json"))
        return sorted(paths, key=lambda path: path.parent.name, reverse=True)

    cards = []
    for key, (title, subtitle, execution) in EXPERIMENTS.items():
        attempts = catalog_attempts(key)
        latest = read_record(attempts[0]) if attempts else {}
        folder = attempts[0].parent if attempts else None
        if latest.get("status") == "running":
            if not process_is_fresh(latest):
                latest.update(status="interrupted", phase="The launcher has stopped reporting progress.")
            elif latest.get("mode") == "manual_farms":
                coordinator = read_record(folder.parent.parent / "live/coordinator.json")
                if Path(coordinator.get("config", {}).get("output_dir", "")) == folder:
                    latest["detail"] = coordinator.get("event")
            elif key == "rabbitmq" and folder:
                current = read_record(folder / "partial/live/coordinator.json") or read_record(folder / "full/live/coordinator.json")
                if current and current.get("phase") not in ("finished", "failed", "stopped"):
                    latest["detail"] = current.get("event")
        report = report_for(key, folder)
        reference = report_for(key)
        other = None
        if key == "rabbitmq" and folder:
            suite = "lan/summary.json" if (folder / "summary.json").is_file() else "summary.json"
            alternate = next((attempt.parent for attempt in attempts[1:] if (attempt.parent / suite).is_file()), None)
            if alternate:
                other = report_for(key, alternate)
                if suite == "lan/summary.json":
                    lan = read_record(alternate / suite)
                    fingerprint = lan.get("trial_configuration_sha256")
                    if fingerprint:
                        cases = {row[0]: row for row in other["rows"]}
                        for attempt in attempts[1:]:
                            prior = read_record(attempt.parent / suite)
                            if (prior.get("trial_configuration_sha256") == fingerprint
                                    and prior.get("manifest_sha256") == lan.get("manifest_sha256")):
                                for row in report_for(key, attempt.parent)["rows"]:
                                    cases.setdefault(row[0], row)
                        if len(cases) > len(other["rows"]):
                            order = ("full-1", "partial-1", "full-2", "partial-2", "startup-timeout", "round-timeout")
                            other["rows"] = [cases[name] for name in order if name in cases]
                            other["note"] += f" · {lan['local_epochs_per_round']} local epochs · verified cases from matching launches"
        if key == "leaflab" and report["rows"]:
            device = report["rows"][0][0]
            for attempt in attempts[1:]:
                prior = report_for(key, attempt.parent)
                if prior["rows"] and prior["rows"][0][0] != device:
                    other = prior
                    break
        if key == "plantdoc" and report["rows"]:
            for attempt in attempts[1:]:
                prior = report_for(key, attempt.parent)
                if prior["rows"] and len(prior["rows"]) != len(report["rows"]):
                    other = prior
                    break
        latest = {field: latest[field] for field in ("status", "phase", "detail", "artifact", "parameters", "mode") if field in latest}
        card = {"key": key, "title": title, "subtitle": subtitle, "execution": execution,
                "latest": latest, "report": report, "reference": reference, "other": other}
        if key == "training":
            baselines = catalog_attempts("centralized")
            path = baselines[0] if baselines else None
            state = read_record(path)
            if state.get("status") == "running" and not process_is_fresh(state):
                state.update(status="interrupted", phase="The launcher has stopped reporting progress.")
            data = model_rows(path.parent / "experiment_results.json") if path else []
            card["baseline"] = {
                "state": {field: state[field] for field in ("status", "phase", "parameters", "artifact") if field in state},
                "report": metric_table(["Model", "Test accuracy", "Macro-F1"], [["Centralized CNN", *row[1:]] for row in data],
                                       "Standalone pooled training and evaluation on the same split used in the short class runs."),
            }
        cards.append(card)
    return cards
