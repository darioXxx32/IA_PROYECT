# Rotating-aggregator CNN smoke run

- Run ID: `0ac525575497`.
- Elected leaders: farm-1, farm-2, farm-3, farm-1.
- Completed rounds: 4/4; all 3 farms participated in each round.
- Test samples: 312; accuracy: 0.0321; macro-F1: 0.0028.
- Peer protocol HTTP entity-body bytes: 1,520,127.
- Launcher bootstrap request/response: 79,186/4,401 bytes (reported separately).
- Elapsed time from first-round kickoff through model evaluation: 25.57 s.

| Round | Aggregator | Version | Participants | Peer HTTP bytes | Round seconds |
|---:|---|---:|---|---:|---:|
| 1 | farm-1 | 1 | farm-1, farm-2, farm-3 | 400,844 | 10.47 |
| 2 | farm-2 | 2 | farm-1, farm-2, farm-3 | 400,976 | 4.51 |
| 3 | farm-3 | 3 | farm-1, farm-2, farm-3 | 400,967 | 4.32 |
| 4 | farm-1 | 4 | farm-1, farm-2, farm-3 | 317,340 | 4.49 |

## Scope and limits

Each farm is an independent HTTP process and may aggregate the round selected by the deterministic roster policy. The launcher initializes the first round and collects results; every later round is handed directly from the current farm aggregator to the next one. Raw images remain local to each worker. The run uses one workstation, synchronous all-farm participation, and a small class-capped dataset. It does not provide consensus, automatic leader re-election, crash recovery, TLS/authentication, WAN evidence, or field-diagnostic evidence. A failure during the commit fan-out can leave farm version records split; restart with a new run ID.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261120\rotating\rotating-fedavg-dirichlet_alpha_0.5-0ac525575497.json`.
- Global model state: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261120\rotating\rotating-fedavg-0ac525575497.pt`.
- Worker logs and health snapshot: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261120\rotating\process-logs\20261121-101055`.
- Per-farm round journals: `node-events/<farm>/<run-id>/`.
