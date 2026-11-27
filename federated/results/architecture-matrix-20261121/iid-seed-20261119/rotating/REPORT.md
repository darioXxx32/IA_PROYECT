# Rotating-aggregator CNN smoke run

- Run ID: `78713a01e87a`.
- Elected leaders: farm-1, farm-2, farm-3, farm-1.
- Completed rounds: 4/4; all 3 farms participated in each round.
- Test samples: 312; accuracy: 0.0449; macro-F1: 0.0123.
- Peer protocol HTTP entity-body bytes: 1,520,128.
- Launcher bootstrap request/response: 79,109/4,403 bytes (reported separately).
- Elapsed time from first-round kickoff through model evaluation: 26.36 s.

| Round | Aggregator | Version | Participants | Peer HTTP bytes | Round seconds |
|---:|---|---:|---|---:|---:|
| 1 | farm-1 | 1 | farm-1, farm-2, farm-3 | 400,668 | 10.54 |
| 2 | farm-2 | 2 | farm-1, farm-2, farm-3 | 401,007 | 4.68 |
| 3 | farm-3 | 3 | farm-1, farm-2, farm-3 | 401,038 | 4.65 |
| 4 | farm-1 | 4 | farm-1, farm-2, farm-3 | 317,415 | 4.63 |

## Scope and limits

Each farm is an independent HTTP process and may aggregate the round selected by the deterministic roster policy. The launcher initializes the first round and collects results; every later round is handed directly from the current farm aggregator to the next one. Raw images remain local to each worker. The run uses one workstation, synchronous all-farm participation, and a small class-capped dataset. It does not provide consensus, automatic leader re-election, crash recovery, TLS/authentication, WAN evidence, or field-diagnostic evidence. A failure during the commit fan-out can leave farm version records split; restart with a new run ID.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\iid-seed-20261119\rotating\rotating-fedavg-iid-78713a01e87a.json`.
- Global model state: `federated\results\architecture-matrix-20261121\iid-seed-20261119\rotating\rotating-fedavg-78713a01e87a.pt`.
- Worker logs and health snapshot: `federated\results\architecture-matrix-20261121\iid-seed-20261119\rotating\process-logs\20261121-095359`.
- Per-farm round journals: `node-events/<farm>/<run-id>/`.
