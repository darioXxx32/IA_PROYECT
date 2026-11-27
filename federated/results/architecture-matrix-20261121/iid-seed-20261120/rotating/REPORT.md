# Rotating-aggregator CNN smoke run

- Run ID: `ae2e41c3a75e`.
- Elected leaders: farm-1, farm-2, farm-3, farm-1.
- Completed rounds: 4/4; all 3 farms participated in each round.
- Test samples: 312; accuracy: 0.0673; macro-F1: 0.0097.
- Peer protocol HTTP entity-body bytes: 1,520,937.
- Launcher bootstrap request/response: 79,170/4,402 bytes (reported separately).
- Elapsed time from first-round kickoff through model evaluation: 26.04 s.

| Round | Aggregator | Version | Participants | Peer HTTP bytes | Round seconds |
|---:|---|---:|---|---:|---:|
| 1 | farm-1 | 1 | farm-1, farm-2, farm-3 | 400,860 | 10.63 |
| 2 | farm-2 | 2 | farm-1, farm-2, farm-3 | 401,267 | 4.59 |
| 3 | farm-3 | 3 | farm-1, farm-2, farm-3 | 401,256 | 4.74 |
| 4 | farm-1 | 4 | farm-1, farm-2, farm-3 | 317,554 | 4.41 |

## Scope and limits

Each farm is an independent HTTP process and may aggregate the round selected by the deterministic roster policy. The launcher initializes the first round and collects results; every later round is handed directly from the current farm aggregator to the next one. Raw images remain local to each worker. The run uses one workstation, synchronous all-farm participation, and a small class-capped dataset. It does not provide consensus, automatic leader re-election, crash recovery, TLS/authentication, WAN evidence, or field-diagnostic evidence. A failure during the commit fan-out can leave farm version records split; restart with a new run ID.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\iid-seed-20261120\rotating\rotating-fedavg-iid-ae2e41c3a75e.json`.
- Global model state: `federated\results\architecture-matrix-20261121\iid-seed-20261120\rotating\rotating-fedavg-ae2e41c3a75e.pt`.
- Worker logs and health snapshot: `federated\results\architecture-matrix-20261121\iid-seed-20261120\rotating\process-logs\20261121-095629`.
- Per-farm round journals: `node-events/<farm>/<run-id>/`.
