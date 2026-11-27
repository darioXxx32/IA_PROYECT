# Rotating-aggregator CNN smoke run

- Run ID: `b5445fee97c9`.
- Elected leaders: farm-1, farm-2, farm-3.
- Completed rounds: 3/3; all 3 farms participated in each round.
- Test samples: 156; accuracy: 0.0256; macro-F1: 0.0013.
- Peer protocol HTTP entity-body bytes: 1,118,794.
- Launcher bootstrap request/response: 79,144/4,405 bytes (reported separately).
- Elapsed time from first-round kickoff through model evaluation: 5.68 s.

| Round | Aggregator | Version | Participants | Peer HTTP bytes | Round seconds |
|---:|---|---:|---|---:|---:|
| 1 | farm-1 | 1 | farm-1, farm-2, farm-3 | 400,659 | 3.31 |
| 2 | farm-2 | 2 | farm-1, farm-2, farm-3 | 400,887 | 1.02 |
| 3 | farm-3 | 3 | farm-1, farm-2, farm-3 | 317,248 | 0.93 |

## Scope and limits

Each farm is an independent HTTP process and may aggregate the round selected by the deterministic roster policy. The launcher initializes the first round and collects results; every later round is handed directly from the current farm aggregator to the next one. Raw images remain local to each worker. The run uses one workstation, synchronous all-farm participation, and a small class-capped dataset. It does not provide consensus, automatic leader re-election, crash recovery, TLS/authentication, WAN evidence, or field-diagnostic evidence. A failure during the commit fan-out can leave farm version records split; restart with a new run ID.

## Artifacts

- Result JSON: `federated\results\architecture-comparison\rotating\rotating-fedavg-dirichlet_alpha_0.5-b5445fee97c9.json`.
- Global model state: `federated\results\architecture-comparison\rotating\rotating-fedavg-b5445fee97c9.pt`.
- Worker logs and health snapshot: `federated\results\architecture-comparison\rotating\process-logs\20261121-092558`.
- Per-farm round journals: `node-events/<farm>/<run-id>/`.
