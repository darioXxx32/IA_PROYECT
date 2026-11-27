# Direct HTTP CNN smoke run

- Run ID: `0c423a6177be`.
- Partition: `iid`; farms: farm-1, farm-2, farm-3.
- Algorithm: `fedavg`; aggregation rule: `sample_weighted`.
- Completed rounds: 4/4.
- Test samples: 312; accuracy: 0.0256; macro-F1: 0.0013.
- HTTP entity-body bytes (FitIns + FitRes): 1,898,235.
- Total elapsed time: 23.92 s; includes local worker training and request/response wait.

| Round | Participants | Samples | HTTP body bytes | Round seconds | Validation accuracy |
|---:|---|---:|---:|---:|---:|
| 1 | farm-1, farm-2, farm-3 | 975 | 474,191 | 10.82 | 0.0256 |
| 2 | farm-1, farm-2, farm-3 | 975 | 474,672 | 3.32 | 0.0353 |
| 3 | farm-1, farm-2, farm-3 | 975 | 474,633 | 3.44 | 0.0256 |
| 4 | farm-1, farm-2, farm-3 | 975 | 474,739 | 3.48 | 0.0288 |

## Scope and limits

This run exchanges actual serialized CNN tensor states over direct HTTP among independent local worker processes and a fixed coordinator. Workers read their farm-specific training indices; raw images are not included in messages. The smoke uses one computer and a small class-capped subset. It verifies the software message path, not WAN performance, physical farm deployment, useful diagnostic quality, authentication/TLS, coordinator failover, or semi-decentralized aggregation.

A timeout or invalid worker response aborts the coordinator round before global model advancement. The current prototype does not roll back worker-local optimizer state after an aborted round, so restart the smoke with a new run ID rather than retrying the same run.

## Artifacts

- Result JSON: `federated\results\architecture-matrix-20261121\iid-seed-20261118\fixed\http-fedavg-iid-0c423a6177be.json`.
- Run config: `federated\results\architecture-matrix-20261121\iid-seed-20261118\fixed\config-0c423a6177be.json`.
- Worker/coordinator logs and health snapshot: `federated\results\architecture-matrix-20261121\iid-seed-20261118\fixed\process-logs\20261121-095003`.
- Worker and global checkpoints: `worker-checkpoints/` and `checkpoints/` under this result directory.
