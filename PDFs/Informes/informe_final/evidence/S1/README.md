# Supplementary Data S1 — Ten-local-epoch validation

The validation uses a minimum of 10 local epochs per participating farm and round. The matched pooled CNN uses 20 epochs. PlantDoc and LeafLab use frozen models. Both inference benchmarks verify the packaged checkpoint by SHA-256. The study repository retains the earlier repeated-seed matrices as a separate statistical comparison.

## Reproduce the protocol

Open PowerShell at the repository root. Ensure the trained model package, image dataset, PlantDoc holdout and duplicate-group manifest are available. The [classroom walkthrough](../../../../Guias/guia_tecnica/REPRODUCIR_EXPERIMENTOS.md) gives the environment variables and commands for the three worker terminals. Start Docker Desktop before using the local broker and keep the dashboard on `127.0.0.1:8769`.

```powershell
$py = '.\venv\Scripts\python.exe'
powershell -ExecutionPolicy Bypass -File .\servidor\operacion\start_broker.ps1
& $py -m federated.monitoring.dashboard_server --results servidor/results --port 8769
```

Use another terminal to execute the validation. For each `--manual-farms` command, start the three printed worker commands after the coordinator reports it is waiting. Leave each worker's epoch argument unset so it inherits 10. Stop the three workers after the coordinator prints `Comparison saved`. The pooled command prints its new run directory. Save that path as `$pooled` for the external evaluation.

```powershell
& $py -m federated.experiments.run_catalog training --manual-farms --federated-only --rounds 2 --local-epochs 10 --dirichlet-alpha 0.5
& $py -m federated.experiments.run_catalog centralized --epochs 20
& $py -m federated.experiments.run_catalog aggregation --manual-farms --rounds 2 --local-epochs 10 --dirichlet-alpha 0.5
& $py -m federated.experiments.run_catalog topology --rounds 3 --local-epochs 10
& $py -m federated.experiments.run_catalog dropout --rounds 3 --local-epochs 10
& $py -m federated.experiments.run_catalog rabbitmq --rounds 2 --local-epochs 10
& $py -m federated.experiments.run_catalog rabbitmq --pi-host 192.168.1.25 --local-epochs 10
& $py -m federated.experiments.run_catalog simulation --rounds 4 --local-epochs 10
& $py -m federated.experiments.run_catalog plantdoc --plantdoc-models $pooled
& $py -m federated.experiments.run_catalog plantdoc
& $py -m federated.experiments.run_catalog leaflab
& $py -m federated.experiments.run_catalog leaflab --pi-host 192.168.1.25
```

For the Windows startup-timeout case, start only `farm-1` and `farm-2`, each with `--local-epochs 10`, then run the coordinator below. The expected exit code is 1. This case sends no training round.

```powershell
& $py -m servidor --rounds 1 --quorum 3 --worker-wait-timeout 25 --local-epochs 10
```

The Raspberry Pi runs use the installed broker and coordinator. The LAN launcher confirms matching inputs across hosts and verifies the effective local budget from the Windows worker logs. Device timings cover decode, resize and model inference over 100 calls after warm-up. Browser and network transfer time are excluded. The transport timings describe this validation campaign and may include contention from other Windows processes.

The LAN connection dropped after the four successful quorum trials. Those eight committed rounds were retained. The two timeout cases were rerun in a fresh SSH session with `--pi-case startup-timeout --pi-case round-timeout`. The Windows broker handshake was retried once. The run ledger distinguishes the successful retries from the interrupted setup attempts.

## Audit the results

- `summary.json` records study conditions, run identifiers, final quality metrics, protocol outcomes, and device timing.
- `records/` contains the retained configurations and original measurements with their logs. Windows runtime results and checkpoints remain in each dated local run directory.
- `SHA256SUMS` contains SHA-256 fingerprints for the supplementary files. Each line identifies a file relative to this directory.
