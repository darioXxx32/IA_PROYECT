# Direct HTTP CNN smoke run

- Run ID: `e39684abc3f7`.
- Partition: `iid`; farms: farm-1, farm-2, farm-3.
- Algorithm: `fedavg`; aggregation rule: `sample_weighted`.
- Completed rounds: 4/4.
- Test samples: 312; accuracy: 0.0449; macro-F1: 0.0123.
- HTTP entity-body bytes (FitIns + FitRes): 1,898,414.
- Total elapsed time: 23.72 s; includes local worker training and request/response wait.

| Round | Participants | Samples | HTTP body bytes | Round seconds | Validation accuracy |
|---:|---|---:|---:|---:|---:|
| 1 | farm-1, farm-2, farm-3 | 975 | 474,198 | 10.84 | 0.0256 |
| 2 | farm-1, farm-2, farm-3 | 975 | 474,690 | 3.35 | 0.0321 |
| 3 | farm-1, farm-2, farm-3 | 975 | 474,706 | 3.32 | 0.0288 |
| 4 | farm-1, farm-2, farm-3 | 975 | 474,820 | 3.40 | 0.0288 |

## Scope and limits

This run exchanges actual serialized CNN tensor states over direct HTTP among independent local worker processes and a fixed coordinator. Workers read their farm-specific training indices; raw images are not included in messages. The smoke uses one computer and a small class-capped subset. It verifies the software message path, not WAN performance, physical farm deployment, useful diagnostic quality, authentication/TLS, coordinator failover, or semi-decentralized aggregation.

A timeout or invalid worker response aborts the coordinator round before global model advancement. The current prototype does not roll back worker-local optimizer state after an aborted round, so restart the smoke with a new run ID rather than retrying the same run.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\iid-seed-20261119\fixed\http-fedavg-iid-e39684abc3f7.json`.
- Run config: `federated\results\architecture-matrix-20261121\iid-seed-20261119\fixed\config-e39684abc3f7.json`.
- Worker/coordinator logs and health snapshot: `federated\results\architecture-matrix-20261121\iid-seed-20261119\fixed\process-logs\20261121-095244`.
- Worker and global checkpoints: `worker-checkpoints/` and `checkpoints/` under this result directory.
