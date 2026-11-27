# Direct HTTP CNN smoke run

- Run ID: `51ff679be299`.
- Partition: `dirichlet_alpha_1.0`; farms: farm-1, farm-2, farm-3.
- Algorithm: `fedavg`; aggregation rule: `sample_weighted`.
- Completed rounds: 4/4.
- Test samples: 312; accuracy: 0.0288; macro-F1: 0.0065.
- HTTP entity-body bytes (FitIns + FitRes): 1,898,890.
- Total elapsed time: 24.41 s; includes local worker training and request/response wait.

| Round | Participants | Samples | HTTP body bytes | Round seconds | Validation accuracy |
|---:|---|---:|---:|---:|---:|
| 1 | farm-1, farm-2, farm-3 | 975 | 474,512 | 10.59 | 0.0417 |
| 2 | farm-1, farm-2, farm-3 | 975 | 474,733 | 3.64 | 0.0256 |
| 3 | farm-1, farm-2, farm-3 | 975 | 474,838 | 3.65 | 0.0321 |
| 4 | farm-1, farm-2, farm-3 | 975 | 474,807 | 3.79 | 0.0321 |

## Scope and limits

This run exchanges actual serialized CNN tensor states over direct HTTP among independent local worker processes and a fixed coordinator. Workers read their farm-specific training indices; raw images are not included in messages. The smoke uses one computer and a small class-capped subset. It verifies the software message path, not WAN performance, physical farm deployment, useful diagnostic quality, authentication/TLS, coordinator failover, or semi-decentralized aggregation.

A timeout or invalid worker response aborts the coordinator round before global model advancement. The current prototype does not roll back worker-local optimizer state after an aborted round, so restart the smoke with a new run ID rather than retrying the same run.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261120\fixed\http-fedavg-dirichlet_alpha_1.0-51ff679be299.json`.
- Run config: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261120\fixed\config-51ff679be299.json`.
- Worker/coordinator logs and health snapshot: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261120\fixed\process-logs\20261121-100230`.
- Worker and global checkpoints: `worker-checkpoints/` and `checkpoints/` under this result directory.
