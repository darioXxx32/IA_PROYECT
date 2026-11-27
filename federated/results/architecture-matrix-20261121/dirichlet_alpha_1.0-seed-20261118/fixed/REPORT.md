# Direct HTTP CNN smoke run

- Run ID: `c930eb069d79`.
- Partition: `dirichlet_alpha_1.0`; farms: farm-1, farm-2, farm-3.
- Algorithm: `fedavg`; aggregation rule: `sample_weighted`.
- Completed rounds: 4/4.
- Test samples: 312; accuracy: 0.0385; macro-F1: 0.0134.
- HTTP entity-body bytes (FitIns + FitRes): 1,898,509.
- Total elapsed time: 24.53 s; includes local worker training and request/response wait.

| Round | Participants | Samples | HTTP body bytes | Round seconds | Validation accuracy |
|---:|---|---:|---:|---:|---:|
| 1 | farm-1, farm-2, farm-3 | 975 | 474,301 | 10.59 | 0.0224 |
| 2 | farm-1, farm-2, farm-3 | 975 | 474,760 | 3.56 | 0.0256 |
| 3 | farm-1, farm-2, farm-3 | 975 | 474,751 | 3.68 | 0.0256 |
| 4 | farm-1, farm-2, farm-3 | 975 | 474,697 | 3.87 | 0.0353 |

## Scope and limits

This run exchanges actual serialized CNN tensor states over direct HTTP among independent local worker processes and a fixed coordinator. Workers read their farm-specific training indices; raw images are not included in messages. The smoke uses one computer and a small class-capped subset. It verifies the software message path, not WAN performance, physical farm deployment, useful diagnostic quality, authentication/TLS, coordinator failover, or semi-decentralized aggregation.

A timeout or invalid worker response aborts the coordinator round before global model advancement. The current prototype does not roll back worker-local optimizer state after an aborted round, so restart the smoke with a new run ID rather than retrying the same run.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261118\fixed\http-fedavg-dirichlet_alpha_1.0-c930eb069d79.json`.
- Run config: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261118\fixed\config-c930eb069d79.json`.
- Worker/coordinator logs and health snapshot: `federated\results\architecture-matrix-20261121\dirichlet_alpha_1.0-seed-20261118\fixed\process-logs\20261121-095741`.
- Worker and global checkpoints: `worker-checkpoints/` and `checkpoints/` under this result directory.
