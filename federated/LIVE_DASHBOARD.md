# Live federated dashboard

## Dashboard views for fixed and rotating HTTP experiments

The saved-run selector also loads the CNN HTTP result files produced by `run_http_smoke.py` and `run_rotating_smoke.py`. Select **Fixed HTTP coordinator** or **Rotating HTTP aggregator** to inspect the matching run, its validation curve, final test metrics, farm participation, and per-round aggregator. The rotating view lists the elected farm for each round; the fixed view labels the coordinator explicitly. Payload values are HTTP entity-body bytes, not total network traffic.

The selector also includes the matched planned-dropout result at `results/dropout-comparison-20261121/dropout-comparison-latest.json`. Select either architecture's archived entry to see the completed first round, the aborted second round, the farm that stopped, and the last committed model version. This artifact is historical and does not act as a live heartbeat. The reproduction command is documented in [`README.md`](README.md); the pair report and process logs are kept beside the JSON.

For the recording, start the dashboard from the repository root and leave it open on [Overview](http://127.0.0.1:8773/). This dashboard follows RabbitMQ experiments in `servidor/results` and HTTP experiments in `outputs/video-plantvillage`. Use one of those directories as the experiment's `--results` value. Check the current folder beside **Watching** in the live panel.

```powershell
New-Item -ItemType Directory -Path 'servidor/results' -Force | Out-Null
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results servidor/results --also-results outputs/video-plantvillage --host 127.0.0.1 --port 8773
```

In a second terminal, run each command to completion before starting the next:

```powershell
& .\venv\Scripts\python.exe -m federated.experiments.run_catalog topology --mode fixed --rounds 3 --local-epochs 10 --results outputs/video-plantvillage
& .\venv\Scripts\python.exe -m federated.experiments.run_catalog topology --mode rotating --rounds 3 --local-epochs 10 --results outputs/video-plantvillage
```

Each command starts at model `v0` and writes a separate report. For the automatic tensor comparison, run `topology --mode both` with the same round, epoch, and results options. For the planned-fault comparison, use `dropout` with those options. Both comparisons run HTTP fixed and rotating in sequence.

Overview follows the selected architecture. The diagram connects the coordinator to the farm cards and highlights the acting farm in the rotating run. Network labels identify delivered instructions and returned updates. The coordinator card shows the committed model version. Farm cards and terminal messages show completed local epochs. The validation and duration charts update when a round commits. The fault run marks Farm C's HTTP 503 and shows the last committed version. The **Experiments** tab keeps the latest result. For a fresh checkout, create the results directory before starting the dashboard or start the first experiment to create it.

The monitor polls `/api/live` approximately once per second. HTTP workers and round leaders write status files inside the catalog run's `fixed/live/` and `rotating/live/` directories. In a RabbitMQ run the coordinator writes to `live/coordinator.json` and the workers write to `live/workers/farm-N.json` under the configured results directory. RabbitMQ farms also publish status events for cross-machine monitoring. `/api/data` serves saved metrics and checkpoints available to the selector.

When a run ends, the live view clears its round, quorum, and charts. Any farm process still sending heartbeats stays marked online. Choose an entry under **Saved experiments** to review a completed run, or choose **Live** to return to the current process view.

Each process writes only its own JSON file, using a temporary file followed by an atomic rename with short retries for transient Windows file locks. A process is considered active while its heartbeat is newer than 12 seconds. This is a process and recent-message indicator, not a promise that a physical farm or internet link is healthy. When the coordinator saves its final JSON model summary, the dashboard automatically adds that result to the experiment selector.

## What is the server, and how do I start it?

In this project, **the coordinator is the federated-learning server**: it owns the current global model, opens rounds, waits for worker updates, checks the quorum, aggregates accepted weights, evaluates the model, and saves results. **RabbitMQ is the message broker**, not the aggregation server. The **dashboard is a separate read-only web server** that displays status and saved artifacts; it does not train or aggregate models.

Start the components in this order: RabbitMQ broker, dashboard, three farm workers, and finally the coordinator. The command in the question (`python -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-1 ...`) starts one worker only. Run it once in each of three separate CMD windows, changing `farm-1` to `farm-2` and `farm-3`. Do not paste all three commands one after another into the same CMD: each worker keeps running and occupies that window.

## Local three-farm demonstration in Windows CMD

The following blocks use **Command Prompt (CMD)** syntax. PowerShell differs: use `Set-Location "C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed"` instead of `cd /d ...`, and `$env:RABBITMQ_HOST = "localhost"` instead of `set RABBITMQ_HOST=localhost`. Run each long-lived command in a separate window.

Run every command from the repository root:

```cmd
cd /d C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed
```

Use the project's virtual environment in each terminal. If it has not been created yet, create it and install the requirements once:

```powershell
python -m venv venv
& .\venv\Scripts\python.exe -m pip install -r federated/requirements.txt
```

The commands below call `venv\Scripts\python.exe` explicitly in CMD and `& .\venv\Scripts\python.exe` in PowerShell. This avoids accidentally using a separate system Python installation.

The duplicate-safe `alpha=0.5` manifests already exist under `federated\results\dedup-pilot-alpha05\data`. If they are missing, regenerate them once before starting the farm processes:

```cmd
venv\Scripts\python.exe -m federated.data_prep.prepare_data --config federated/configs/config-dedup-pilot-alpha05.json
```

Start the RabbitMQ broker in Docker. On the first run:

```cmd
docker run -d --name federated-rabbitmq-validation -p 5672:5672 rabbitmq:3-management
```

If Docker reports that the container name is already in use, do **not** run `docker run` again. Start the existing container instead:

On later runs, start the existing container:

```cmd
docker start federated-rabbitmq-validation
```

Open **five CMD windows**. Keep the dashboard and the three workers running while the coordinator completes its rounds. The broker is a Docker background container, so it does not need its own CMD window.

**CMD 1 — dashboard:**

```cmd
cd /d C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed
venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results federated/results --host 127.0.0.1 --port 8768
```

This starts the dashboard's HTTP server. Leave this CMD open and visit `http://127.0.0.1:8768` in a browser. The green farm indicators update from process heartbeats; the round, quorum, and event update from coordinator status. The dashboard binds to the local computer only.

PowerShell equivalent for this window:

```powershell
Set-Location "C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed"
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results federated/results --host 127.0.0.1 --port 8768
```

**CMD 2 — Farm 1:**

```cmd
cd /d C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed
set RABBITMQ_HOST=localhost
set RABBITMQ_PORT=5672
venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-1 --config federated/configs/config-dedup-pilot-alpha05.json --partition dirichlet_alpha_0.5 --checkpoint-dir federated/results/rabbitmq/live_runs
```

PowerShell equivalent for Farm 1 (use its own window):

```powershell
Set-Location "C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed"
$env:RABBITMQ_HOST = "localhost"
$env:RABBITMQ_PORT = "5672"
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-1 --config federated/configs/config-dedup-pilot-alpha05.json --partition dirichlet_alpha_0.5 --checkpoint-dir federated/results/rabbitmq/live_runs
```

**CMD 3 — Farm 2:**

In PowerShell, repeat the Farm 1 block in another window, changing `--farm farm-1` to `--farm farm-2`.

```cmd
cd /d C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed
set RABBITMQ_HOST=localhost
set RABBITMQ_PORT=5672
venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-2 --config federated/configs/config-dedup-pilot-alpha05.json --partition dirichlet_alpha_0.5 --checkpoint-dir federated/results/rabbitmq/live_runs
```

**CMD 4 — Farm 3:**

In PowerShell, repeat the Farm 1 block in another window, changing `--farm farm-1` to `--farm farm-3`.

```cmd
cd /d C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed
set RABBITMQ_HOST=localhost
set RABBITMQ_PORT=5672
venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_worker --farm farm-3 --config federated/configs/config-dedup-pilot-alpha05.json --partition dirichlet_alpha_0.5 --checkpoint-dir federated/results/rabbitmq/live_runs
```

Wait until all three CMD windows print `READY`, then open **CMD 5 — coordinator**:

```cmd
cd /d C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed
set RABBITMQ_HOST=localhost
set RABBITMQ_PORT=5672
venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_coordinator --config federated/configs/config-dedup-pilot-alpha05.json --partition dirichlet_alpha_0.5 --algorithm fedavg --quorum 3 --timeout 900 --output-dir federated/results/rabbitmq/live_runs --status-dir federated/results/live
```

PowerShell equivalent for the coordinator (start it only after all three workers show `READY`):

```powershell
Set-Location "C:\Users\User\Desktop\8vo\Sistemas-Distribuidos\Proyect-Machine-Distributed"
$env:RABBITMQ_HOST = "localhost"
$env:RABBITMQ_PORT = "5672"
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_coordinator --config federated/configs/config-dedup-pilot-alpha05.json --partition dirichlet_alpha_0.5 --algorithm fedavg --quorum 3 --timeout 900 --output-dir federated/results/rabbitmq/live_runs --status-dir federated/results/live
```

This uses the configuration's 20 rounds, one local epoch, 780 capped training examples per farm, `leaf_cnn`, and all three responses per round. `--timeout 900` is a generous per-round deadline for three CPU workers on one computer. For a quick 2-round live check, append `--rounds 2` to the coordinator command. The clients exit when the coordinator confirms that the final model is saved. Add `--keep-waiting` to a worker command to reuse the process in another run. Stop the broker with `docker stop federated-rabbitmq-validation` when finished.

Avoid starting the same worker twice; each farm identity should have one process consuming its queue. Calling the project interpreter explicitly also avoids the experimental MinGW NumPy warning produced by some system Python installations.

### What should the dashboard show when only one farm is running?

If only Farm 1 is started and the coordinator has **not** been started, the live panel should show `1/3 workers activos`; there is no active round yet, so the coordinator is not waiting for quorum. Starting the coordinator with `--quorum 2` makes it wait for **two farm updates for the current round**. With only Farm 1 connected, the panel should show round `1 / N` and accepted quorum `1 / 2`; the coordinator waits until its timeout, then exits with a quorum error if Farm 2 does not respond. Farm 3 is optional for that run. Use `--timeout 60` for a short check instead of the full-run `--timeout 900`.

Example short quorum test in the coordinator window, after Farm 1 is `READY`:

```powershell
& .\venv\Scripts\python.exe -m federated.communication.rabbitmq.rabbitmq_coordinator --config federated/configs/config-dedup-pilot-alpha05.json --partition dirichlet_alpha_0.5 --algorithm fedavg --quorum 2 --timeout 60 --rounds 2 --output-dir federated/results/rabbitmq/live_runs --status-dir federated/results/live
```

If Farm 2 is also ready, each round may aggregate after those two updates arrive; it does not need to wait for Farm 3. The standard all-farms demonstration uses `--quorum 3`, so all three updates are required. In the dashboard, a finished coordinator's round and quorum are the **last saved run's** values, not a current wait. Its worker cards use fresh heartbeats; old status JSON must appear offline. After updating the dashboard code, restart the dashboard process (`Ctrl+C`, then rerun the dashboard command) and hard-refresh the browser (`Ctrl+F5`) to load the corrected live panel.

## Files created by a run

```text
federated/results/live/
  coordinator.json                 # current phase, round, quorum, worker heartbeats
  workers/farm-1.json              # one process-owned heartbeat per farm
  workers/farm-2.json
  workers/farm-3.json
federated/results/rabbitmq/live_runs/
  fedavg-dirichlet_alpha_0.5-<run_id>.json  # completed rounds and final test metrics
  fedavg-<run_id>.pt                        # final global weights
  checkpoints/fedavg/<run_id>/round-*.ckpt  # global model history
  checkpoints/farms/<farm>/fedavg/<run_id>/ # each worker's local state
```

The JSON run result contains the run ID, participants and accepted sample count per round, round duration, local training losses, quorum settings, test metrics, payload size, configuration, and prepared-manifest location. The dashboard adds it to the saved-run selector when the coordinator finishes. Farm checkpoints are stored in `live_runs`, separately from the prepared manifests and corrected offline pilot artifacts.

## Difference from `Aprendizaje\\grupal`

| Aspect | `Aprendizaje\\grupal` lab | This project |
|---|---|---|
| Dataset and clients | Fashion-MNIST, four client identities (`c1`–`c4`; the team's live session can place one client on the server machine). | Leaf-disease images, three farm identities (`farm-1`–`farm-3`). |
| Network path | Custom TCP server/client protocol with length framing and optional shared Fernet encryption; clients connect directly to the server. | AMQP 0-9-1 through RabbitMQ; workers consume per-farm queues and publish parameter updates to exchanges. |
| Main update | The lab's primary FedAvg mode sends global weights and receives model deltas. It also has a separate probabilities/distillation mode. | Each farm trains a CNN locally and sends model tensors; the coordinator computes a sample-weighted FedAvg or FedProx round update. |
| Failure behavior | Server tracks TCP connections and client identity; clients retry their connection and rejoin at a later round. CSV and JSON capture participation and metrics. | Durable per-farm commands, round-specific result routing, deadline, and configurable response quorum. Coordinator and each process write separate live JSON status records; round results and model checkpoints are saved separately. |
| Dashboard status | Server console/log and run CSV/JSON are the main evidence. | Browser polls local process status files while the coordinator relays worker phase heartbeats over RabbitMQ. Completed run JSON is added to the selector. |

Both prototypes keep image shards on the client machine and exchange model-derived information rather than raw images. Their transport and aggregation variants differ, so timing or accuracy values should not be compared directly: they use different datasets, CNNs, partitions, sample caps, and training budgets. The current RabbitMQ commands above run three independent processes on one workstation; they demonstrate round communication and live status, not three physical farm servers or a WAN deployment. RabbitMQ connection security and remote host credentials/TLS require deployment-specific setup before using a shared network.
