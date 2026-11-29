# Rotating-aggregator CNN smoke run

- Run ID: `7f5f44dacc20`.
- Elected leaders: farm-1, farm-2.
- Completed rounds: 2/2; all 3 farms participated in each round.
- Test samples: 195; accuracy: 0.0256; macro-F1: 0.0013.
- Peer protocol HTTP entity-body bytes: 717,899.
- Launcher bootstrap request/response: 79,145/4,400 bytes (reported separately).
- Elapsed time from first-round kickoff through model evaluation: 12.61 s.

| Round | Aggregator | Version | Participants | Peer HTTP bytes | Round seconds |
|---:|---|---:|---|---:|---:|
| 1 | farm-1 | 1 | farm-1, farm-2, farm-3 | 400,635 | 8.56 |
| 2 | farm-2 | 2 | farm-1, farm-2, farm-3 | 317,264 | 2.52 |

## Scope and limits

Each farm is an independent HTTP process and may aggregate the round selected by the deterministic roster policy. The launcher initializes the first round and collects results; every later round is handed directly from the current farm aggregator to the next one. Raw images remain local to each worker. The run uses one workstation, synchronous all-farm participation, and a small class-capped dataset. It does not provide consensus, automatic leader re-election, crash recovery, TLS/authentication, WAN evidence, or field-diagnostic evidence. A failure during the commit fan-out can leave farm version records split; restart with a new run ID.

## Artifacts

- Result JSON: `federated\results\transfer-study-20261129\reproduction-audit\http-rotating\rotating-fedprox-dirichlet_alpha_0.5-7f5f44dacc20.json`.
- Global model state: `federated\results\transfer-study-20261129\reproduction-audit\http-rotating\rotating-fedprox-7f5f44dacc20.pt`.
- Worker logs and health snapshot: `federated\results\transfer-study-20261129\reproduction-audit\http-rotating\process-logs\20261129-101058`.
- Per-farm round journals: `node-events/<farm>/<run-id>/`.
