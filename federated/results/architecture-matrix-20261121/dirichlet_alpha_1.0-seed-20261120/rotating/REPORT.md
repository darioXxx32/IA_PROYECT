# Rotating-aggregator CNN smoke run

- Run ID: `2c224c525351`.
- Elected leaders: farm-1, farm-2, farm-3, farm-1.
- Completed rounds: 4/4; all 3 farms participated in each round.
- Test samples: 312; accuracy: 0.0288; macro-F1: 0.0065.
- Peer protocol HTTP entity-body bytes: 1,520,570.
- Launcher bootstrap request/response: 79,186/4,407 bytes (reported separately).
- Elapsed time from first-round kickoff through model evaluation: 27.70 s.

| Round | Aggregator | Version | Participants | Peer HTTP bytes | Round seconds |
|---:|---|---:|---|---:|---:|
| 1 | farm-1 | 1 | farm-1, farm-2, farm-3 | 400,933 | 11.58 |
| 2 | farm-2 | 2 | farm-1, farm-2, farm-3 | 401,105 | 4.80 |
| 3 | farm-3 | 3 | farm-1, farm-2, farm-3 | 401,087 | 4.71 |
| 4 | farm-1 | 4 | farm-1, farm-2, farm-3 | 317,445 | 4.56 |

## Scope and limits

Each farm is an independent HTTP process and may aggregate the round selected by the deterministic roster policy. The launcher initializes the first round and collects results; every later round is handed directly from the current farm aggregator to the next one. Raw images remain local to each worker. The run uses one workstation, synchronous all-farm participation, and a small class-capped dataset. It does not provide consensus, automatic leader re-election, crash recovery, TLS/authentication, WAN evidence, or field-diagnostic evidence. A failure during the commit fan-out can leave farm version records split; restart with a new run ID.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261120\rotating\rotating-fedavg-dirichlet_alpha_1.0-2c224c525351.json`.
- Global model state: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261120\rotating\rotating-fedavg-2c224c525351.pt`.
- Worker logs and health snapshot: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261120\rotating\process-logs\20261121-100344`.
- Per-farm round journals: `node-events/<farm>/<run-id>/`.
