# Direct HTTP CNN smoke run

- Run ID: `b3cfe6161bbe`.
- Partition: `dirichlet_alpha_0.5`; farms: farm-1, farm-2, farm-3.
- Algorithm: `fedavg`; aggregation rule: `sample_weighted`.
- Completed rounds: 3/3.
- Test samples: 156; accuracy: 0.0256; macro-F1: 0.0013.
- HTTP entity-body bytes (FitIns + FitRes): 1,423,201.
- Total elapsed time: 4.47 s; includes local worker training and request/response wait.

| Round | Participants | Samples | HTTP body bytes | Round seconds | Validation accuracy |
|---:|---|---:|---:|---:|---:|
| 1 | farm-1, farm-2, farm-3 | 390 | 474,167 | 2.81 | 0.0256 |
| 2 | farm-1, farm-2, farm-3 | 390 | 474,514 | 0.61 | 0.0256 |
| 3 | farm-1, farm-2, farm-3 | 390 | 474,520 | 0.58 | 0.0256 |

## Scope and limits

This run exchanges actual serialized CNN tensor states over direct HTTP among independent local worker processes and a fixed coordinator. Workers read their farm-specific training indices; raw images are not included in messages. The smoke uses one computer and a small class-capped subset. It verifies the software message path, not WAN performance, physical farm deployment, useful diagnostic quality, authentication/TLS, coordinator failover, or semi-decentralized aggregation.

A timeout or invalid worker response aborts the coordinator round before global model advancement. The current prototype does not roll back worker-local optimizer state after an aborted round, so restart the smoke with a new run ID rather than retrying the same run.

## Artifacts

- Result JSON: `federated\results\architecture-comparison\fixed\http-fedavg-dirichlet_alpha_0.5-b3cfe6161bbe.json`.
- Run config: `federated\results\architecture-comparison\fixed\config-b3cfe6161bbe.json`.
- Worker/coordinator logs and health snapshot: `federated\results\architecture-comparison\fixed\process-logs\20261121-092538`.
- Worker and global checkpoints: `worker-checkpoints/` and `checkpoints/` under this result directory.
