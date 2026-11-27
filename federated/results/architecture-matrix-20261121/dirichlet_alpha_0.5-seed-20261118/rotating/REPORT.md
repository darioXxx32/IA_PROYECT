# Rotating-aggregator CNN smoke run

- Run ID: `c9b0abc3ed22`.
- Elected leaders: farm-1, farm-2, farm-3, farm-1.
- Completed rounds: 4/4; all 3 farms participated in each round.
- Test samples: 312; accuracy: 0.0417; macro-F1: 0.0072.
- Peer protocol HTTP entity-body bytes: 1,519,768.
- Launcher bootstrap request/response: 79,144/4,407 bytes (reported separately).
- Elapsed time from first-round kickoff through model evaluation: 28.76 s.

| Round | Aggregator | Version | Participants | Peer HTTP bytes | Round seconds |
|---:|---|---:|---|---:|---:|
| 1 | farm-1 | 1 | farm-1, farm-2, farm-3 | 400,735 | 11.28 |
| 2 | farm-2 | 2 | farm-1, farm-2, farm-3 | 400,877 | 5.11 |
| 3 | farm-3 | 3 | farm-1, farm-2, farm-3 | 400,866 | 5.23 |
| 4 | farm-1 | 4 | farm-1, farm-2, farm-3 | 317,290 | 5.49 |

## Scope and limits

Each farm is an independent HTTP process and may aggregate the round selected by the deterministic roster policy. The launcher initializes the first round and collects results; every later round is handed directly from the current farm aggregator to the next one. Raw images remain local to each worker. The run uses one workstation, synchronous all-farm participation, and a small class-capped dataset. It does not provide consensus, automatic leader re-election, crash recovery, TLS/authentication, WAN evidence, or field-diagnostic evidence. A failure during the commit fan-out can leave farm version records split; restart with a new run ID.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261118\rotating\rotating-fedavg-dirichlet_alpha_0.5-c9b0abc3ed22.json`.
- Global model state: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261118\rotating\rotating-fedavg-c9b0abc3ed22.pt`.
- Worker logs and health snapshot: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261118\rotating\process-logs\20261121-100615`.
- Per-farm round journals: `node-events/<farm>/<run-id>/`.
