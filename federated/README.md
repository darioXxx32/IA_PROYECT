# Federated crop-disease experiments

This folder contains the project's image-classification implementation, experiment configurations, results, and final implementation report.

## Project map and evidence hierarchy

For the source tree, current evidence paths, and rules for distinguishing active results from historical pilots, see [`PROJECT_MAP.md`](PROJECT_MAP.md).

I keep the working implementation here and leave historical runs in place so old report links remain valid. The current, comparable artifacts are:

| Area | Source of truth | What belongs there |
|---|---|---|
| Training and protocols | `federated/data_prep/`, `federated/learning/`, and `federated/communication/` | Image manifests, centralized and federated training, and RabbitMQ/HTTP protocols. |
| Tests | `federated/tests/` | Unit and API contract tests; run the full suite from the repository root. |
| Dashboard | `federated/monitoring/` | Read-only experiment results and process status. |
| Farm inference demo | `federated/edge/` | Local image inference, model packaging, and the Raspberry Pi benchmark. |
| 150-image expanded-budget pilot | `results/expanded-budget-pilot-150train/` | Single-seed pooled/FedAvg/FedProx feasibility run; separate from replicated matrices. |
| 150-image alpha=0.5 matrix | `results/expanded-budget-150-alpha05/` | Three paired seeds of FedAvg/FedProx plus three matched pooled baselines; one non-IID partition, fixed duplicate-safe holdout. |
| Repeated training matrix | `results/repeated-seed/` | 12 FedAvg/FedProx replicates (3 seeds ? 4 partitions); `centralized-baseline/` adds one pooled model per seed. |
| HTTP architecture study | `results/architecture-matrix-20261121/` | Fixed vs rotating protocol runs, plus the separate low-budget pooled baseline comparison. |
| Peer-to-peer ring | `gossip_ring.py`, `run_gossip_ring.py`, `results/gossip-ring-20261122/` | Synchronous directed gossip simulation using the matched IID CNN split; in-memory only, no network claim. |
| Main report and roadmap | `REPORT.md`, `FINALIZATION_CHECKLIST.md`, `FARM_APP_PLAN.md` | Measured results, limits, remaining work, and app deployment gate. |
| Class demonstration | `../servidor/operacion/` | Reproducible commands, configs, and evidence for the one-workstation and two-host Raspberry Pi demos. |
| Demonstration videos | [Google Drive folder](https://drive.google.com/drive/folders/1j6hI72FxRhjFumkT9oBf2rmdwaRQbynk?usp=sharing) | Screen recordings demonstrating selected experiments (live execution, coordination, and monitoring). |
| Final defense | [Bilingual guide](../PDFs/Guias/guia_defensa_bilingue/guia_defensa_bilingue.pdf) | Preparation for presenting the final paper, with walkthrough and questions. |

Use [`results/README.md`](results/README.md) as the catalog for experiment folders. Treat each result folder's config, manifests, logs, metrics, and checkpoint as one run unit; do not mix historical smoke outputs into the final comparison.

## System design

```mermaid
flowchart LR
    F1["Farm 1<br/>private image partition<br/>local CNN training"] -->|model update| R[("RabbitMQ<br/>message broker")]
    F2["Farm 2<br/>private image partition<br/>local CNN training"] -->|model update| R
    F3["Farm 3<br/>private image partition<br/>local CNN training"] -->|model update| R
    R <--> C["Coordinator<br/>round state and FedAvg/FedProx aggregation"]
    C -->|global model for next round| R
```

For federated runs, each worker reads only its own indices from the local train manifest and trains on that farm's images. Workers serialize model parameters and metadata; image files and raw image pixels are not sent to the coordinator. The coordinator owns the current round/model version and computes the weighted aggregate. This is a crash-stop design with one coordinator; RabbitMQ does not replicate coordinator state or provide coordinator failover.

The message-oriented middleware is **RabbitMQ**, using **AMQP 0-9-1**. RabbitMQ is the broker that routes and buffers round instructions and model-update messages; it is not the coordinator or the aggregation algorithm. The project uses the Python **Pika** client library to connect workers and coordinator to the broker. For the local demonstration, the broker runs in a Docker container; Docker is the deployment environment, not the middleware protocol.

There are two execution modes:

- `run_experiment` executes farm trainers sequentially in one process. It is convenient for controlled algorithm experiments on one machine.
- `rabbitmq_worker` starts each farm trainer as an independent process and exchanges model updates through RabbitMQ. It exercises the actual message path, but the validation in this repository still runs on one workstation rather than on physically separate farms.

The optional hierarchical mode simulates farm-to-gateway and gateway-to-coordinator aggregation locally. It is not part of the RabbitMQ worker path. The centralized model is a reference baseline trained from the combined training manifest; it is not a federated method.

There is now a second real-CNN communication path over direct HTTP. Run `python -m federated.experiments.run_http_smoke` from the repository root to launch three independent local farm-worker processes, wait for their `/health` endpoints, and execute a synchronous coordinator round sequence. The coordinator sends serialized CNN tensors and each worker trains on its own partition before returning its updated model state. It is still a localhost software smoke test, not a physical multi-host or WAN evaluation. Its two-round evidence and logs are in [`results/http-validation/REPORT.md`](results/http-validation/REPORT.md).

The direct-HTTP implementation now also has a **semi-decentralized rotating-aggregator** path. Each farm process can aggregate one round, commit that version to the peers, and hand the model and next round to the next farm in the roster. The fixed coordinator does not decide rounds after the initial launcher request. This is round-robin role rotation, not leader election or consensus; the current implementation requires every farm and aborts the chain on timeout or invalid commit. Run the matched three-round smoke comparison with:

```powershell
& .\venv\Scripts\python.exe -m federated.experiments.run_architecture_comparison --timeout 180
```

This runs the fixed HTTP coordinator and rotating HTTP path with the same seed, partition, CNN, local training settings, and aggregation rule. It writes the comparison report and CSV under [`results/architecture-comparison/`](results/architecture-comparison/), alongside each run's JSON, model state, process logs, and checkpoints. The current comparison uses one workstation and a small capped image subset; it is a protocol smoke, not a model-quality or WAN benchmark. The `rotating_node` module can also be started per farm with `--farm`, `--peer farm-id=http://host:port`, and `--port`, but physical multi-host deployment still needs network/firewall setup and farm-local manifest/data handling.

### Peer-to-peer ring gossip simulation

I added a synchronous directed ring where each farm trains locally, sends its model to its successor, and averages the received state with its own state. There is no server-side aggregation step. The reproducible run reuses the IID split and seed from one fixed/rotating comparison pair:

```powershell
& .\venv\Scripts\python.exe -m federated.experiments.run_gossip_ring `
  --config federated\results\architecture-matrix-20261121\iid-seed-20261118\fixed\http-fedavg-iid-0c423a6177be.json `
  --output-dir federated\results\gossip-ring-20261122
```

This is a **single-process simulation**, not peer-to-peer networking. The current run has four rounds, 12 directed model-state transfers, mean farm-model test accuracy 3.42%, and macro-F1 0.0140. Payload is a raw tensor-size estimate. Since the score averages three local models, it is not directly comparable with the fixed/rotating global-model score. See [`results/gossip-ring-20261122/REPORT.md`](results/gossip-ring-20261122/REPORT.md) for protocol, checkpoint, and interpretation details.

```mermaid
flowchart LR
    L[One-time launcher] -->|initial model + round 1| A
    subgraph Round_1
        F1[Farm 1 trains locally] --> A[Farm 1 aggregates round 1]
        F2[Farm 2 trains locally] --> A
        F3[Farm 3 trains locally] --> A
    end
    A -->|global version 1 + round 2| B
    subgraph Round_2
        F1 --> B[Farm 2 aggregates round 2]
        F2 --> B
        F3 --> B
    end
    B -->|global version 2 + round 3| C
    subgraph Round_3
        F1 --> C[Farm 3 aggregates round 3]
        F2 --> C
        F3 --> C
    end
```

The launcher only starts the first elected farm and retrieves the completed artifacts. A rotating aggregator trains its own farm data and contacts the other farm processes directly. All farms must respond in every round; a missing peer aborts the chain and does not trigger a new leader election.

The project's hierarchical CNN mode uses two simulated gateways in one process. Its [configuration](configs/config-topology-validation.json) defines which farms report to each region. The [saved result](results/topology-validation/experiment_results.json) records the regional aggregation and final evaluation. Direct HTTP communication measurements come from the [fixed versus rotating CNN matrix](results/architecture-matrix-20261121/REPORT.md).

## Current architecture comparison

I completed a paired comparison of a pooled centralized CNN, the fixed HTTP coordinator, and the round-robin HTTP aggregator. The fixed/rotating matrix has three seeds across IID and two Dirichlet partitions (nine pairs). I trained one pooled baseline per seed for eight epochs and reused it for the three corresponding partition rows. The same duplicate-safe train, validation, and test manifests, CNN, optimizer, initialization seed, and per-image epoch exposure were used. A preflight validator checks each matrix CSV row against its source JSON/config before training; manifest SHA-256 hashes are saved with the baseline.

The results and exact run records are in [`results/architecture-matrix-20261121/centralized/REPORT.md`](results/architecture-matrix-20261121/centralized/REPORT.md). Across seeds, centralized test accuracy was 8.33% for all three partition comparisons; fixed and rotating HTTP averaged 4.59% on IID, 3.63% on Dirichlet alpha=1.0, and 3.31% on alpha=0.5. Fixed and rotating metrics matched exactly in these runs because both used the same synchronous all-worker barrier and sample-weighted aggregation. These are small, class-capped pilot results, not evidence of field-level diagnostic performance or a general architecture ranking. Equal per-image epoch exposure does not make minibatch update order/count or optimization trajectories identical.

The dashboard discovers `results/architecture-matrix-20261121/centralized/centralized-comparison-latest.json` and displays three historical summaries, one per partition. These cards show means and population SD across the paired seeds; they do not imply current farm connectivity.

The architecture matrix also has [`extended-diagnostics.json`](results/architecture-matrix-20261121/extended-diagnostics.json) and [`per-class-recall.csv`](results/architecture-matrix-20261121/per-class-recall.csv), generated from the saved nine pairs by `python -m federated.analysis.summarize_architecture_diagnostics`. They add round-to-round validation-accuracy stability, simulated per-farm held-out metrics, and per-class recall without rerunning training. The dashboard shows them when one of the architecture summaries is selected. Per-farm test scores are derived from a shared test set according to simulated training-partition proportions; they are not independently collected farm data.

To reproduce the centralized baseline and report (after the existing architecture matrix is complete), run from the project root:

```powershell
.\venv\Scripts\python.exe -m federated.experiments.run_centralized_matrix --matrix-dir federated/results/architecture-matrix-20261121
```

## Larger-budget pooled and federated training comparison

The earlier HTTP architecture matrix is a deliberately small protocol study (25 train images per class, 8 epochs). The original duplicate-safe model matrix in `results/repeated-seed/` uses 60 train / 20 validation / 20 test images per class, 20 federated rounds, three seeds, and four partitions. I then completed an isolated expanded-budget matrix in `results/repeated-seed-100train/` with 100/20/20 images per class, the same fixed holdout, 12 paired FedAvg/FedProx replicates, and three pooled baselines. Its pooled mean is 47.52% accuracy and 0.4525 macro-F1; the federated models remain lower under the tested regimes. The two budgets are separate results, not pooled together. Both are capped subsets and do not establish field diagnostic quality.

The paired report is [`results/repeated-seed/centralized-baseline/REPORT.md`](results/repeated-seed/centralized-baseline/REPORT.md), with per-seed rows in `runs.csv`, summary JSON, model checkpoints, configs, logs, and SHA-256 manifests. Across the three seeds, pooled test accuracy averaged 37.48% and macro-F1 0.3452 on 780 held-out examples. FedAvg accuracy means were 20.60% (IID), 8.85% (alpha=1.0), 5.77% (alpha=0.5), and 5.00% (dominant); FedProx means were 18.46%, 7.39%, 4.79%, and 3.76%. These are results for one fixed balanced holdout and a capped 39-class subset; they do not establish field diagnostic quality or a universal ranking. The training budgets match per-image exposure, but optimizer update schedules differ.

To add/rebuild those three pooled checkpoints and summaries without rerunning the 24 federated models:

```powershell
.\venv\Scripts\python.exe -m federated.experiments.run_pooled_replicate_baseline --matrix-root federated/results/repeated-seed
```

The separate 100-image-per-class extension is reproducible with its saved config and manifests. Its 24 federated runs are already complete; to regenerate only the pooled baselines and paired summary, use:

```powershell
.\venv\Scripts\python.exe -m federated.experiments.run_pooled_replicate_baseline --matrix-root federated/results/repeated-seed-100train --output-dir federated/results/repeated-seed-100train/centralized-baseline
.\venv\Scripts\python.exe -m federated.analysis.summarize_replicates --root federated/results/repeated-seed-100train
.\venv\Scripts\python.exe -m federated.analysis.plot_replicate_summary --root federated/results/repeated-seed-100train
```

The expanded-budget results are in [`results/repeated-seed-100train/centralized-baseline/REPORT.md`](results/repeated-seed-100train/centralized-baseline/REPORT.md). Their mean pooled accuracy is 47.52% (macro-F1 0.4525); the test holdout remains 780 images. This does not make the capped dataset field representative.

I also ran a separate 150-train-images-per-class feasibility pilot with one seed and the non-IID `dirichlet_alpha_0.5` partition. It trained pooled, FedAvg, and FedProx models against the same 780-example holdout. Accuracy / macro-F1 were 44.10% / 0.4224, 16.28% / 0.1037, and 10.26% / 0.0573, respectively. Because this is one seed and one partition, it is not a replicated estimate and should not be compared as proof of a general method ranking. Artifacts and limits are in [`results/expanded-budget-pilot-150train/REPORT.md`](results/expanded-budget-pilot-150train/REPORT.md); reproduce it with:

```powershell
.\venv\Scripts\python.exe -m federated.experiments.run_expanded_budget_pilot
```

The dashboard discovers this saved run separately and labels it as a single-seed pilot. A fresh pilot overwrites only its own `expanded-budget-pilot-150train/` output directory; preserve or archive that folder before rerunning if the current result must be retained.

The repeated 150-image extension focuses on the non-IID Dirichlet `alpha=0.5` regime. It uses three seeds, 20 rounds per federated model, 20 pooled epochs, and 150/20/20 images per class. The three-seed test means +/- population SD were 51.54% +/- 2.20% accuracy for the pooled model, 14.91% +/- 3.23% for FedAvg, and 15.85% +/- 4.08% for FedProx; macro-F1 was 0.4955 +/- 0.0257, 0.0912 +/- 0.0307, and 0.1021 +/- 0.0415. This is not the four-partition matrix, and the fixed holdout and local image source limit the conclusions. FedProx's mean advantage over FedAvg was small and changed direction in one seed.

To reproduce the focused matrix and its summaries from the saved base config:

```powershell
& .\venv\Scripts\python.exe -m federated.experiments.run_replicates `
  --base-config federated/results/expanded-budget-150-alpha05/base-config.json `
  --output-root federated/results/expanded-budget-150-alpha05 `
  --partition dirichlet_alpha_0.5
& .\venv\Scripts\python.exe -m federated.analysis.summarize_replicates `
  --root federated/results/expanded-budget-150-alpha05
& .\venv\Scripts\python.exe -m federated.analysis.plot_replicate_summary `
  --root federated/results/expanded-budget-150-alpha05
& .\venv\Scripts\python.exe -m federated.experiments.run_pooled_replicate_baseline `
  --matrix-root federated/results/expanded-budget-150-alpha05 `
  --output-dir federated/results/expanded-budget-150-alpha05/centralized-baseline-final
```

This CPU run is substantially longer than the one-round class demo. Its complete metrics, configs, manifests, checkpoints and logs are in [`results/expanded-budget-150-alpha05/`](results/expanded-budget-150-alpha05/). The earlier 12-condition attempt is incomplete and excluded; see [`results/expanded-budget-150matrix/ABORTED.md`](results/expanded-budget-150matrix/ABORTED.md).

## Data and experiment protocol

The local PlantVillage-style folder has 61,486 image files across 39 class directories. The [TensorFlow Datasets PlantVillage catalog](https://www.tensorflow.org/datasets/catalog/plant_village) describes a standardized 54,303-image, 38-class release that omits the background class, so I record the local inventory without claiming it is the same release. The exact local download source and license remain unverified. The default audit samples files; `--full-validation --hash-files` performs a slower complete integrity and duplicate scan. The completed full audit is saved as [`results/dataset_audit_full.json`](results/dataset_audit_full.json): all images decoded, and 190 exact-duplicate groups (402 files) were found, with no group spanning multiple labels.

`prepare_data` creates stratified train/validation/test manifests and four farm partitions: IID, Dirichlet `alpha=1.0`, Dirichlet `alpha=0.5`, and dominant-farm `85/7.5/7.5`. A farm keeps its training examples through all rounds of one run. Replicates may change `partition_seed` and training `seed`, while holding `split_seed` fixed so methods share the same held-out examples. The manifests contain paths and indices; they do not copy the image files.

FedAvg computes a sample-count-weighted average of locally trained model parameters. FedProx adds `(mu/2) * ||w - w_global||^2` to each farm's local training objective. All farms in a standard FedAvg/FedProx run must use the same model architecture and class order, since their parameter tensors must have matching shapes. `leaf_cnn` and `leaf_cnn_wide` are available.

The aggregation comparison now separates the local training method from the server rule. `sample_weighted` uses each farm's training-sample count as its weight; `equal_client` gives each responding farm weight `1/K`, independent of local sample count. Both rules combine model parameters, while FedAvg/FedProx describe how each farm trains before sending its model. The single-seed centralized/FedAvg pilot is saved under [`results/aggregation-comparison-alpha05/`](results/aggregation-comparison-alpha05/). The paired three-seed/four-partition aggregation matrix, which reuses exact-matched FedAvg baselines, is in [`results/aggregation-matrix/REPORT.md`](results/aggregation-matrix/REPORT.md). For RabbitMQ, pass `--aggregation-rule sample_weighted` (default) or `--aggregation-rule equal_client` to the coordinator; the chosen rule is included in each worker instruction and saved result.

Prepare the manifests and execute the local CNN comparison from the repository root:

```powershell
& .\venv\Scripts\python.exe -m federated.data_prep.prepare_data --config federated/configs/config-aggregation-comparison.json
& .\venv\Scripts\python.exe -u -m federated.learning.run_experiment --config federated/configs/config-aggregation-comparison.json
```

The output is isolated under `federated/results/aggregation-comparison-alpha05/`. It contains centralized training plus two federated runs initialized from the same seed and using the same fixed holdout and partition. In the current `dirichlet_alpha_0.5` condition, the farms received 854, 535, and 951 training examples. For the paired 12-run matrix across IID, two Dirichlet conditions, and dominant-farm quantity skew, run:

```powershell
& .\venv\Scripts\python.exe -u -m federated.experiments.run_aggregation_matrix --plan-only
& .\venv\Scripts\python.exe -u -m federated.experiments.run_aggregation_matrix
```

The matrix runner reuses the existing weighted FedAvg runs only after verifying their settings and exact farm indices, then trains the equal-client variant. It is resumable and stores each candidate run's config, manifests, logs, metrics, and checkpoints under `federated/results/aggregation-matrix/`.

Run the real-CNN direct-HTTP smoke test from the project root:

```powershell
& .\venv\Scripts\python.exe -m federated.experiments.run_http_smoke --timeout 900
```

It prepares the configured manifests, starts one HTTP worker per farm on loopback ports, runs the fixed coordinator, captures process logs and health responses, and stops only the worker processes it created. The default two-round run is intentionally small and checks message serialization, local training, aggregation, model evaluation, and artifact persistence. Inspect [`results/http-validation/REPORT.md`](results/http-validation/REPORT.md) for the measured result and scope limits. Direct HTTP has no quorum or coordinator failover: any missing or invalid worker response aborts the round before the coordinator advances the global model.

To isolate who holds the aggregation role while keeping middleware constant (direct HTTP), run `python -m federated.experiments.run_architecture_comparison`. The rotating farm aggregates its own local update and remote farm updates, then commits the model version and directly hands the model to the next leader. All three farms are required in the current synchronous experiment. The project evaluation intentionally runs the three farms as separate localhost processes on one computer; it does not make a multi-host or WAN claim.

Run a matched multi-seed architecture matrix on that same computer:

```powershell
& .\venv\Scripts\python.exe -u -m federated.experiments.run_architecture_matrix --seeds 20261118 20261119 20261120 --partitions iid dirichlet_alpha_1.0 dirichlet_alpha_0.5 --rounds 4 --local-epochs 2 --train-per-class 25 --validation-per-class 8 --test-per-class 8 --output-dir federated/results/architecture-matrix-20261121
```

The driver writes one matched fixed/rotating pair per seed and partition, progress JSON, per-pair configs/logs/results, a run-level CSV, and a mean/population-spread report. It fixes the image split seed while varying model and farm-partition seeds. A partially completed matrix is labeled incomplete in `progress.json`; do not use it as the final summary. The finished report is `federated/results/architecture-matrix-20261121/REPORT.md`.

The local dashboard also reads these saved HTTP result files and displays the selected architecture, round leader, participants, test metrics, and accounted HTTP payload. It shows the ring-gossip simulation as an in-process, historical run and labels its payload as estimated tensor bytes rather than network traffic. Its live heartbeat panel is reserved for active RabbitMQ processes; saved HTTP and gossip runs are historical. See [`LIVE_DASHBOARD.md`](LIVE_DASHBOARD.md) for startup and API checks.

To compare how the fixed coordinator and rotating farm aggregator react when one worker stops during a declared round, run the matched process-level fail-stop experiment:

```powershell
& .\venv\Scripts\python.exe -m federated.experiments.run_dropout_comparison --config federated/configs/config-architecture-smoke.json --partition dirichlet_alpha_0.5 --algorithm fedavg --aggregation-rule sample_weighted --drop-farm farm-3 --drop-on-round 2 --output-dir federated/results/dropout-comparison-20261121
```

The current evidence has all three farms commit round 1, then abort round 2 when Farm 3 returns HTTP 503. Both paths preserve model version 1. This is a one-workstation loopback protocol test; it does not demonstrate recovery, quorum tolerance, leader re-election, consensus, or model quality. The paired report, JSON summaries, worker logs, and coordinator logs are in [`results/dropout-comparison-20261121/`](results/dropout-comparison-20261121/). The dashboard lists the outcomes as archived runs, not current worker status.

The RabbitMQ worker validation below uses only 12 training images per class and reaches chance-level accuracy (1/39); it validates message exchange and aggregation, not diagnostic quality. The corrected 20-round pilots were single-seed observations. I then completed the resumable repeated-seed comparison: three training/partition seeds across all four partition regimes, paired FedAvg/FedProx (`mu=0.01`), 20 rounds, and one fixed duplicate-safe train/validation/test split. The completed matrix is descriptive evidence for this capped setup; it does not establish a general ranking. The completed [architecture comparison](results/architecture-matrix-20261121/centralized/REPORT.md) evaluates pooled centralized training, a fixed HTTP coordinator, and a rotating HTTP aggregator. See the project roadmap for the remaining validation work [`FINALIZATION_CHECKLIST.md`](FINALIZATION_CHECKLIST.md). The wider `mu` sweep is secondary work, not a substitute for this architecture comparison.

Run the matrix from the repository root with the project environment:

```powershell
& .\venv\Scripts\python.exe -m federated.experiments.run_replicates --plan-only
& .\venv\Scripts\python.exe -u -m federated.experiments.run_replicates
& .\venv\Scripts\python.exe -m federated.analysis.summarize_replicates
& .\venv\Scripts\python.exe -m federated.analysis.plot_replicate_summary
```

In PowerShell, check how many of the 12 replicates have a completed result file with:

```powershell
(Get-ChildItem federated\results\repeated-seed -Recurse -Filter experiment_results.json).Count
```

This CPU-bound matrix is expected to take roughly 60–90 minutes on the verified workstation; actual time varies with system load. The runner prints `[job/12]` progress and can be interrupted and restarted safely at replicate boundaries.

The driver saves one configuration, prepared manifest set, log, and result directory per partition/seed under `federated/results/repeated-seed/`. It skips a completed run only when its stored seed, partition, fixed split seed, and paired methods match the plan. If interrupted, rerun the same command: completed replicates are skipped, and only an incomplete replicate is cleared and restarted from its beginning. The summarizer refuses an incomplete matrix by default; use `--allow-incomplete` only to inspect interim progress. It reports per-seed metrics, mean and sample standard deviation, paired FedProx-minus-FedAvg differences, farm-slice metrics, partition-skew checks (pairwise Jensen-Shannon divergence and normalized entropy), and a class-named per-class-recall CSV. The plotter creates SVG figures for model metrics and generated label skew; interim figures are explicitly marked preliminary. With three seeds and one fixed holdout, these are descriptive summaries conditional on that split, not a significance test or a measure of external-farm variation.

To compare the four planned FedProx proximal strengths with the same seeds and partitions, use the separate resumable sweep driver. Each `mu` is stored in its own directory, and the final cross-`mu` table is written only after all requested matrices finish:

```powershell
& .\venv\Scripts\python.exe -m federated.experiments.run_mu_sweep --plan-only
& .\venv\Scripts\python.exe -u -m federated.experiments.run_mu_sweep
```

The default sweep evaluates `mu` in `{0.001, 0.01, 0.1, 1.0}`, three seeds, four partitions, and 20 rounds. Restarting the same command skips committed replicate results. Outputs go to `federated/results/mu-sweep-20round/`; `mu-comparison.md` and `.csv` compare FedProx with the paired FedAvg baseline. The matrix is substantially larger than the `mu=0.01` comparison above and is intended for a long CPU run.

## Reproduce the local process-level RabbitMQ validation

Run from the repository root using the project virtual environment (`& .\venv\Scripts\python.exe` in PowerShell). The checked-in `config-worker-validation.json` fixes the split and partition seeds, caps training at 12 images per class, uses three rounds, and writes to a dedicated result directory.

```powershell
& .\venv\Scripts\python.exe -m federated.data_prep.prepare_data --config federated/configs/config-worker-validation.json
docker run -d --name fl-rabbitmq -p 5672:5672 rabbitmq:3-management
```

Start one worker in each of three terminals:

```powershell
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-1 --config federated/configs/config-worker-validation.json --partition dirichlet_alpha_0.5
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-2 --config federated/configs/config-worker-validation.json --partition dirichlet_alpha_0.5
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-3 --config federated/configs/config-worker-validation.json --partition dirichlet_alpha_0.5
```

Then run the coordinator in another terminal. Repeat with `--algorithm fedprox` for the paired FedProx run, or use `--dropout farm-3 --quorum 2` to test partial-quorum behavior.

```powershell
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_coordinator --config federated/configs/config-worker-validation.json --partition dirichlet_alpha_0.5 --algorithm fedavg --quorum 3 --timeout 180 --output-dir federated/results/rabbitmq-worker-validation/rabbitmq
```

When starting a new coordinator run, the coordinator purges any commands left in durable farm queues by an interrupted prior run. Each new command carries a run ID, round, model version, architecture, and algorithm. The coordinator accepts only matching updates, and the workers persist local model/optimizer checkpoints by farm and run.

## Run the sequential experiment suite

```powershell
& .\venv\Scripts\python.exe -m federated.data_prep.audit_dataset --dataset dataset --output federated/results/dataset_audit.json
& .\venv\Scripts\python.exe -m federated.data_prep.prepare_data --config federated/configs/config.json
& .\venv\Scripts\python.exe -m federated.learning.run_experiment --config federated/configs/config.json
& .\venv\Scripts\python.exe -m unittest discover -s federated/tests -v
```

To reproduce the small centralized/flat-FL/hierarchical topology smoke, run:

```powershell
& .\venv\Scripts\python.exe -m federated.data_prep.prepare_data --config federated/configs/config-topology-validation.json
& .\venv\Scripts\python.exe -m federated.learning.run_experiment --config federated/configs/config-topology-validation.json
```

This configuration uses the same bounded split as the process-level validation. Hierarchical gateway aggregation is simulated inside the sequential runner; it is not a multi-process or RabbitMQ gateway deployment.

## Folder map

| Path | Contents |
|---|---|
| `federated/experiments/` | Runners for paired training, transport, dropout, and ring-gossip experiments. |
| `federated/analysis/` | Summaries, diagnostics, and plots. |
| `federated/tests/` | Unit tests for partitions, metrics, model state, aggregation, and message serialization. |
| `federated/results/` | Immutable-by-convention outputs grouped by run; see its `README.md` for the catalog. |
| `federated/REPORT.md` | Detailed implementation and experiment report, including limits and measured results. |
| `federated/configs/` | Default and named, reproducible run configurations. |

## Farm-local inference demo

I added a local browser interface and model package so I can demonstrate the intended per-farm photo path. First package the predetermined seed-20261108 pooled checkpoint; temperature scaling is fitted only on that run's validation split. Then start the app:

```powershell
.\venv\Scripts\python.exe -m federated.edge.package_farm_model
.\venv\Scripts\python.exe -m federated.edge.farm_app
```

Open `http://127.0.0.1:8780`. The server binds to loopback by default, accepts an image in memory, returns the top three labels, and does not save photos or prediction history. The package reports the held-out test score and validation ECE before/after temperature scaling. This is a classroom research demo only: the model remains too weak and unvalidated for crop diagnosis or treatment advice. See [`FARM_APP_PLAN.md`](FARM_APP_PLAN.md) for the app boundary and release gates.

## Local web dashboard

The project includes a responsive HTML/CSS/JavaScript dashboard served by a small Python standard-library HTTP server. It reads saved JSON metrics, partition manifests, worker logs, and checkpoint inventories from disk. While the RabbitMQ coordinator/workers are running, it also polls a live-status API: every process writes its own atomic heartbeat JSON, and workers publish their current phase through RabbitMQ for the coordinator to relay. It does not require a JavaScript build system or a cloud service.

```powershell
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results federated/results --host 127.0.0.1 --port 8768
```

Open `http://127.0.0.1:8768`. The pages show the live coordinator phase, current round/quorum, each worker's latest phase, and the selected run's overview, farm partitions, round metrics, model summaries, and configuration. Historical pooled/FedAvg/FedProx matrices also expose per-farm accuracy/macro-F1 and per-class recall by seed; those farm slices use the shared holdout and are not independent farm test sets. The Edge visual check of the earlier 150-image pilot is saved in `results/expanded-budget-pilot-150train/dashboard-preview.png`; the current three-seed matrix is present in the live artifact API with the three method means and per-class diagnostics. The final browser check covered navigation, saved-run downloads, and the Raspberry Pi screen size. The dashboard service itself does not connect to RabbitMQ; farm workers publish status and model updates, and the coordinator writes the live JSON file. Bind to loopback as shown so the local API is not exposed to the network. See [`LIVE_DASHBOARD.md`](LIVE_DASHBOARD.md) for the five CMD windows, broker startup, and per-process output structure.

The farmer inference app is now a separate loopback-only research prototype, not a dashboard page. It loads the versioned model package described above, keeps the uploaded photo in memory, and does not persist prediction history. It is not validated on field images or devices and does not provide treatment recommendations. See [`FARM_APP_PLAN.md`](FARM_APP_PLAN.md) for its release gates.




