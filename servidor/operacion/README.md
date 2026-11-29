# Operation and validation

The [two-host Raspberry Pi trial](../../federated/results/raspberry-pi-lan/REPORT.md) records the Wi-Fi setup with Windows farm processes. The original one-workstation demo remains available below.

This folder holds the operational configurations, PowerShell launchers, and recorded evidence for running the federated learning system. The coordinator and farms run the CNN and transport code in `federated/`. The [run summary](results/evidence/run-summary.md) links each run ID to its result JSON and coordinator log.

## What the demo shows

1. Three independent farm worker processes communicate through RabbitMQ using AMQP 0-9-1.
2. A coordinator sends round instructions, validates replies, applies its configured quorum, aggregates accepted model updates, and saves the global model.
3. A missing worker can produce either a partial round when the configured quorum is met or a timeout without aggregation.
4. The read-only dashboard shows saved experiment artifacts separately from fresh worker heartbeats.
5. A separate loopback-only farm app can run the packaged CNN on an uploaded photo without saving the photo.

All workers and services run on one computer for this class demonstration. That demonstrates process isolation and message exchange; it is not a physical multi-farm or WAN deployment. Federated learning alone does not guarantee privacy. The app is a research prototype and must not be used for diagnosis or treatment.

## Project architecture

```text
Farm 1 worker --> RabbitMQ --> Coordinator --> Dashboard (read-only)
Farm 2 worker -- AMQP --> RabbitMQ broker --> Coordinator --> saved model/results
Farm 3 worker                             round state, quorum, aggregation

Farm-local photo --> local inference app --> top-three model scores
```

RabbitMQ routes and buffers serialized messages. The coordinator owns the authoritative round and model version; it is not RabbitMQ. Farm workers train on their own assigned indices and send model parameters and metadata, not raw image files. The current design assumes crash-stop worker failures. It does not provide coordinator failover, consensus, split-brain prevention, or Byzantine tolerance.

The dashboard is not a broker monitor: `/api/data` reads saved result files and `/api/live` reads current heartbeat/status files. A finished run remains visible as historical evidence and does not imply that its workers are still online.

## Requirements and setup

- Windows 10/11, Docker Desktop, Python environment at `venv/`, and dependencies in `federated/requirements.txt`.
- Local image dataset under `dataset/` for data preparation and model training.
- Ports available for the demo broker and dashboard: AMQP `5673`, RabbitMQ management `15673`, dashboard `8769`.

Run commands from the repository root in PowerShell:

```powershell
Set-Location "C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed"
& .\venv\Scripts\python.exe -m pip install -r federated\requirements.txt
& .\venv\Scripts\python.exe -m unittest discover -s federated/tests -v
```

Prepare the small demo partitions if they do not exist:

```powershell
& .\venv\Scripts\python.exe -m federated.data_prep.prepare_data --config servidor/operacion/config-local.json
& .\venv\Scripts\python.exe -m federated.data_prep.prepare_data --config servidor/operacion/config-rabbitmq.json
```

## Quick local training smoke

```powershell
& .\venv\Scripts\python.exe -m federated.learning.run_experiment --config servidor/operacion/config-local.json
```

This small configuration compares a pooled trainer, FedAvg, and FedProx. Its saved measurements are pipeline smoke-test outputs, not the primary model-quality result. See `federated/results/repeated-seed/centralized-baseline/REPORT.md` for the larger three-seed, 20-round comparison.

## RabbitMQ live demonstration

To start the coordinator first and watch farm readiness on the dashboard, use the [server and farm entry points](../README.md).

Start the isolated demo broker. The script reuses the demo container if it already exists:

```powershell
powershell -ExecutionPolicy Bypass -File .\servidor\operacion\start_broker.ps1
```

RabbitMQ Management is at <http://localhost:15673>. Open five PowerShell windows from the repository root. In the coordinator and each worker window, set:

```powershell
$env:RABBITMQ_HOST = '127.0.0.1'
$env:RABBITMQ_PORT = '5673'
```

**Window 1 - dashboard:**

```powershell
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results servidor/operacion/results --host 127.0.0.1 --port 8769
```

Open <http://127.0.0.1:8769>.

**Windows 2-4 - workers:** run one command per window and change the farm ID for each worker:

```powershell
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-1 --config servidor/operacion/config-rabbitmq.json --partition dirichlet_alpha_0.5 --checkpoint-dir servidor/operacion/results/rabbitmq/checkpoints --status-dir servidor/operacion/results/live
```

Wait until each worker prints `READY`.

**Window 5 - coordinator with all three farms:**

```powershell
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_coordinator --config servidor/operacion/config-rabbitmq.json --partition dirichlet_alpha_0.5 --algorithm fedavg --quorum 3 --timeout 90 --rounds 1 --output-dir servidor/operacion/results/rabbitmq --status-dir servidor/operacion/results/live
```

The completed round and its three accepted updates should appear in the dashboard. The result JSON, logs, and checkpoints are saved under `servidor/operacion/results/rabbitmq/`.

### Partial quorum and timeout

Start Farm 1 and Farm 2 for the next run. The clients from the completed run exit by default. For a separate run, explicitly omit Farm 3 and set quorum to two:

```powershell
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_coordinator --config servidor/operacion/config-rabbitmq.json --partition dirichlet_alpha_0.5 --algorithm fedavg --dropout farm-3 --quorum 2 --timeout 90 --rounds 1 --output-dir servidor/operacion/results/rabbitmq-dropout --status-dir servidor/operacion/results/live-dropout
```

The expected result is `partial_quorum` with two accepted workers. To demonstrate the timeout path instead, leave Farm 3 out, remove `--dropout farm-3`, and request `--quorum 3`; no partial global model should be committed. Run one coordinator at a time so queue names and output records do not collide.

## Dashboard and farmer app

The dashboard is served at <http://127.0.0.1:8769> for the demo commands above. It presents historical method/architecture summaries separately from live process heartbeats. Its API does not connect to RabbitMQ or start training.

To launch the local photo inference prototype from the repository root:

```powershell
& .\venv\Scripts\python.exe -m federated.edge.farm_app
```

Open [LeafLab](http://127.0.0.1:8780). With **Model ready** visible, upload a JPEG, PNG or WebP, or click **Use sample image**. Click **Analyze image** to see the three ranked classes. Opening `index.html` directly displays setup instructions and a link to the local server.

The service uses the package at `federated/results/repeated-seed/centralized-baseline/farm-app-package/` and handles each photo in memory. The model scores 41.03% test accuracy and 0.3763 macro-F1 over 39 classes. The [original API smoke record](../../federated/results/repeated-seed/centralized-baseline/farm-app-package/app-smoke-check.json) documents the packaged model. This is a research demonstration.

## Evidence and interpretation

The initial model-quality matrix in [`../../federated/results/repeated-seed/centralized-baseline/REPORT.md`](../../federated/results/repeated-seed/centralized-baseline/REPORT.md) used three seeds, four partitions, 20 federated rounds, and 60/20/20 images per class. I completed a separate expanded-budget matrix in [`../../federated/results/repeated-seed-100train/centralized-baseline/REPORT.md`](../../federated/results/repeated-seed-100train/centralized-baseline/REPORT.md) with 100/20/20 images per class and the same 780-image holdout. Its pooled mean was 47.52% accuracy and 0.4525 macro-F1; IID FedAvg/FedProx averaged 29.23%/28.42% accuracy, while the non-IID federated means were lower. These are separate capped-split measurements, not field-farm or diagnostic-quality evidence.

I then completed a focused repeated 150/20/20-per-class matrix for `dirichlet_alpha_0.5`: three paired seeds, 20 rounds for FedAvg/FedProx, a fixed 780-image holdout, and 20 pooled epochs for the centralized baseline. Mean accuracy was 51.54% (SD 2.20%) centralized, 14.91% (SD 3.23%) FedAvg, and 15.85% (SD 4.08%) FedProx; macro-F1 was 0.4955, 0.0912, and 0.1021, respectively. FedProx's paired accuracy difference was small and changed sign across seeds, so this does not establish that it is better. I also evaluated the three pooled checkpoints on the external PlantDoc test split: mean accuracy was 4.10% and macro-F1 was 0.0272. That external check found substantial domain shift; it is not a local farm validation. See the [matrix report](../../federated/results/expanded-budget-150-alpha05/centralized-baseline-final/REPORT.md), [three-seed summary](../../federated/results/expanded-budget-150-alpha05/replicate-summary.md), [comparison figure](../../federated/results/expanded-budget-150-alpha05/replicate-comparison.svg), and [external benchmark report](../../federated/results/external-validation/plantdoc/REPORT.md).

The current automated suite contains 76 tests after adding coverage for ring-gossip invariants and dashboard exposure. Earlier demo evidence records 22 tests for that earlier snapshot and smoke-specific metrics. Keep those historical counts attached to their original evidence rather than presenting them as the current full suite.

The research dashboard started with `--results federated/results` discovers saved run records including the three-seed `alpha=0.5` matrix, its matched pooled baselines, the external PlantDoc panel, and the in-process ring-gossip simulation. Saved model results remain historical and do not imply a coordinator or live farms. The replicated optimizer summaries expose per-farm accuracy/macro-F1 and per-class recall; farm rows are slices of the shared holdout, not independent farm evaluations. The fixed/rotating summaries expose their saved architecture diagnostics. The gossip record is labeled as an in-memory simulation and its tensor-size estimate is not shown as network traffic. The class-demo dashboard uses `--results servidor/operacion/results` and is intentionally scoped to its own live exercise artifacts. API smoke records are kept with the expanded matrix and PlantDoc results. Historical research results remain under `federated/results/`; see its [`README.md`](../../federated/results/README.md) and the [`project map`](../../federated/PROJECT_MAP.md) for authoritative outputs.

## Live demo guide and final defense

- Present the completed study directly from the [final paper](../../documentacion/informe_final/FINAL_RESULTS_REPORT.pdf). The [bilingual defense guide](../../documentacion/guia_defensa_bilingue/guia_defensa_bilingue.pdf) provides questions and evidence links.
- [Technical guide and speaker notes](../../documentacion/guia_tecnica/guia_tecnica.tex) and [compiled guide](../../documentacion/guia_tecnica/guia_tecnica.pdf).
- [Run evidence and screenshots](results/evidence/run-summary.md).
- [Current implementation report](../../federated/REPORT.md).
- [Finalization roadmap](../../federated/FINALIZATION_CHECKLIST.md).

Compile the technical guide from `documentacion/guia_tecnica/` with XeLaTeX:

```powershell
latexmk -xelatex -interaction=nonstopmode -halt-on-error guia_tecnica.tex
```

## Stop the demo

After saving the final model, the coordinator tells the farm clients to exit. Use `Ctrl+C` to stop a running worker early or close the dashboard. Stop only the isolated demo broker with:

```powershell
docker stop federated-demo-rabbitmq
```

Do not stop or remove `federated-rabbitmq-validation`; it belongs to a separate validation setup.
