# Fixed versus rotating aggregator: matched CNN smoke comparison

- Fixed coordinator run: `b3cfe6161bbe`.
- Rotating aggregator run: `b5445fee97c9`.
- Matched setup: leaf_cnn, `dirichlet_alpha_0.5`, fedavg, sample_weighted, 3 rounds, 156 held-out samples.
- Rotating leaders: farm-1 -> farm-2 -> farm-3.
- Final tensor states exactly equal: **True** (maximum absolute difference 0).

| Measure | Fixed HTTP coordinator | Rotating HTTP aggregator | Rotating minus fixed |
|---|---:|---:|---:|
| Test accuracy | 0.0256 | 0.0256 | +0.0000 |
| Test macro-F1 | 0.0013 | 0.0013 | +0.0000 |
| HTTP entity-body bytes | 1,423,201 | 1,118,794 | -304,407 |
| Elapsed seconds | 4.47 | 5.68 | +1.20 |

## Interpretation

Both runs use the same initial seed, fixed split, farm partition, CNN, local training settings, aggregation rule, and round budget. The fixed-coordinator path sends fit instructions/results between one coordinator and the farms. In the rotating path, the elected farm aggregates locally, commits the version to peers, and hands the next round/model directly to the next elected farm. The one-time launcher initializes round 1 and retrieves artifacts; it does not drive later rounds.

These measurements are a localhost process-level protocol comparison. HTTP byte totals count entity bodies and exclude HTTP headers and TCP/IP framing; rotating totals also exclude the one-time launcher bootstrap, event collection, and final artifact download. Fixed and rotating paths count different network roles, so byte totals describe this declared accounting boundary, not total production-network cost. The timing is one run per architecture and is not a robust latency benchmark.

The class-capped, three-round smoke is not a diagnostic-quality experiment. Accuracy and macro-F1 are retained to check that both paths evaluate the same task; they must not be cited as field performance. The final research report covers the larger paired HTTP matrix, the worker-dropout test, and the separate two-host RabbitMQ trial.

## Artifacts

- Fixed run report: [`federated\results\architecture-comparison\fixed\REPORT.md`](fixed/REPORT.md).
- Rotating run report: [`federated\results\architecture-comparison\rotating\REPORT.md`](rotating/REPORT.md).
- Comparison JSON: `federated\results\architecture-comparison\comparison-b3cfe6161bbe-b5445fee97c9.json`.
- Comparison CSV: `federated\results\architecture-comparison\comparison.csv`.
- Launcher logs: `federated\results\architecture-comparison\logs\fixed-20261121-092538.log` and `federated\results\architecture-comparison\logs\rotating-20261121-092538.log`.
