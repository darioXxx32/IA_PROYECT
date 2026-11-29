# Federated project map

This page points to the implementation, reproducible results, and documentation for the final project.

The [beginner's walkthrough in Spanish](../documentacion/guia_tecnica/ENTENDER_EL_PROYECTO.md) follows a photograph through the data, training, communication, and evaluation pipeline. Its [source reference](../documentacion/guia_tecnica/REFERENCIA_PYTHON.md) links to each class, function, and test.

## Main folders

| Path | Contents | Use |
|---|---|---|
| [`data_prep/`](data_prep/) | Dataset audit, duplicate-safe partitioning, and image loader | Prepare the image manifests |
| [`learning/`](learning/) | CNN, local training, aggregation, metrics, and checkpoints | Shared learning code and sequential comparison |
| [`communication/`](communication/) | RabbitMQ, fixed HTTP, rotating HTTP, and shared tensor serialization | Coordinate rounds and exchange model states |
| [`monitoring/`](monitoring/) | Heartbeats, dashboard server, and web interface | Inspect live progress and saved runs |
| [`edge/`](edge/) | LeafLab, model packaging, and device benchmark | Run photo inference on the same computer |
| [`experiments/`](experiments/) | Experiment drivers, fault injection, and ring simulation | Run training and transport comparisons |
| [`analysis/`](analysis/) | Comparisons, summaries, diagnostics, and figures | Recalculate metrics from saved runs |
| [`configs/`](configs/) | Default and named project configurations | Select datasets, partitions, and round budgets |
| [`external_validation/`](external_validation/) | PlantDoc download and evaluation | Check cross-dataset performance |
| `federated/tests/` | Unit and API contract tests | Current automated checks |
| `federated/monitoring/dashboard_web/` | Read-only experiment dashboard | Historical run summaries (including per-farm and per-class optimizer diagnostics) and live RabbitMQ worker status |
| `federated/edge/farm_app_web/` | Local photo upload and prediction interface | Loopback-only research prototype |
| `federated/results/repeated-seed/` | Three seeds × four partitions, 20-round FedAvg/FedProx matrix | Main current model-quality comparison |
| `federated/results/repeated-seed/centralized-baseline/` | Three pooled baselines, paired result table, logs, configs, manifests, and app package | Main current pooled-versus-federated comparison |
| `federated/results/repeated-seed-100train/` | Separate 100/20/20-per-class, 3-seed pooled/FedAvg/FedProx comparison and per-class/per-farm diagnostics | Expanded training-budget follow-up; same held-out set as the 60-image matrix, not merged with it |
| `federated/results/expanded-budget-pilot-150train/` | One-seed 150/20/20-per-class paired pooled/FedAvg/FedProx pilot, including configs, manifests, logs, checkpoints, and dashboard screenshot | Confirms the larger cap runs; exploratory only, not a replicated matrix or field evaluation |
| `federated/results/architecture-matrix-20261121/` | Fixed versus rotating HTTP aggregator experiment | Separate systems architecture comparison with a smaller training budget |
| `federated/results/gossip-ring-20261122/` | Four-round CNN ring-gossip run on the matched IID split | In-process P2P simulation; model checkpoints and directed message estimates, no network |
| `federated/analysis/summarize_architecture_diagnostics.py` | Derives stability, per-farm test summaries, and per-class recall from saved architecture runs | Rebuilds the diagnostics JSON/CSV and report section without retraining |
| `federated/results/dropout-comparison-20261121/` | Paired worker-dropout records | Process-level failure behavior on one workstation |
| `federated/results/README.md` | Catalog of run families and evidence boundaries | Find results and avoid mixing pilots |
| [Final results report](../documentacion/informe_final/README.md) | MDPI course manuscript, PDF and template files | Read the results and reproducibility protocol |
| [Bilingual defense guide](../documentacion/guia_defensa_bilingue/guia_defensa_bilingue.pdf) | Walkthrough, questions, and source map | Prepare to present from the paper |
| [Live demo](../servidor/operacion/README.md) | RabbitMQ setup, configs, guide, and run records | Reproduce the one-workstation demonstration |

## Source of truth by topic

- **Data inventory and split rules:** `federated/data_prep/audit_dataset.py`, `federated/data_prep/prepare_data.py`, settings under `federated/configs/`, and duplicate-safe manifests under each run directory.
- **Model and local training:** `federated/learning/model.py`, `federated/learning/aggregation.py`, `federated/learning/run_experiment.py`.
- **RabbitMQ communication:** `federated/communication/rabbitmq/rabbitmq_coordinator.py`, `federated/communication/rabbitmq/rabbitmq_worker.py`, `federated/communication/serialization.py`, and `federated/monitoring/live_status.py`.
- **Direct HTTP / rotating aggregator:** `federated/communication/http/`, `federated/communication/rotating/`, and `federated/experiments/run_architecture_comparison.py`.
- **Peer gossip simulation:** `federated/experiments/gossip_ring.py`, `federated/experiments/run_gossip_ring.py`, and `results/gossip-ring-20261122/REPORT.md`. The runner models synchronous neighbor-only state mixing in one process; it is not a networked service.
- **Dashboard:** `federated/monitoring/dashboard_server.py` plus `federated/monitoring/dashboard_web/`. `/api/data` reads saved experiment artifacts; `/api/live` reports fresh local process heartbeats. It is read-only and does not start training.
- **Farmer inference demo:** `federated/edge/package_farm_model.py`, `federated/edge/farm_app.py`, `federated/edge/farm_app_web/`, and `results/repeated-seed/centralized-baseline/farm-app-package/`.
- **Final analysis and current limitations:** `federated/REPORT.md`, `federated/FINALIZATION_CHECKLIST.md`, and `federated/FARM_APP_PLAN.md`.

## Evidence priority

1. For the original 60-image-per-class three-method training comparison, use `results/repeated-seed/centralized-baseline/REPORT.md` and its per-seed `runs.csv`.
2. For the expanded 100-image-per-class follow-up, use `results/repeated-seed-100train/centralized-baseline/REPORT.md` and its `runs.csv`.
3. For the fixed-versus-rotating architecture result, use `results/architecture-matrix-20261121/REPORT.md`, its extended diagnostics JSON/CSV, and paired `centralized/REPORT.md`.
4. For worker dropout, use `results/dropout-comparison-20261121/REPORT.md`.
5. For the defense setup, use the [two-host Raspberry Pi and Windows experiment](results/raspberry-pi-lan/REPORT.md). The manual one-PC fallback is documented under `servidor/operacion/`.
6. The `results/gossip-ring-20261122/` folder records a single in-process P2P simulation.

## Reproduce checks

Run these commands from the repository root in PowerShell:

```powershell
& .\venv\Scripts\python.exe -m unittest discover -s federated/tests -v
node --check federated/monitoring/dashboard_web/app.js
node --check federated/edge/farm_app_web/app.js
```

The 60- and 100-image four-partition training matrices, the focused 150-image `alpha=0.5` matrix, the fixed/rotating HTTP matrix, the gossip-ring simulation, and the dropout test are separate experiments with different configurations and budgets. Do not pool their measurements into one mean. Model-quality results use a capped 39-class subset and one fixed balanced holdout; the farmer app is therefore for demonstration and must not guide disease treatment.
