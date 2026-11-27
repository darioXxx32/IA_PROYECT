# Fixed versus rotating aggregator: matched CNN smoke comparison

- Fixed coordinator run: `006479cd7126`.
- Rotating aggregator run: `5e565c990e9d`.
- Matched setup: leaf_cnn, `dirichlet_alpha_0.5`, fedavg, sample_weighted, 4 rounds, 312 held-out samples.
- Rotating leaders: farm-1 -> farm-2 -> farm-3 -> farm-1.
- Final tensor states exactly equal: **True** (maximum absolute difference 0).

| Measure | Fixed HTTP coordinator | Rotating HTTP aggregator | Rotating minus fixed |
|---|---:|---:|---:|
| Test accuracy | 0.0256 | 0.0256 | +0.0000 |
| Test macro-F1 | 0.0013 | 0.0013 | +0.0000 |
| HTTP entity-body bytes | 1,898,088 | 1,519,935 | -378,153 |
| Elapsed seconds | 23.26 | 25.73 | +2.48 |

## Interpretation

Both runs use the same initial seed, fixed split, farm partition, CNN, local training settings, aggregation rule, and round budget. The fixed-coordinator path sends fit instructions/results between one coordinator and the farms. In the rotating path, the elected farm aggregates locally, commits the version to peers, and hands the next round/model directly to the next elected farm. The one-time launcher initializes round 1 and retrieves artifacts; it does not drive later rounds.

These measurements are a localhost process-level protocol comparison. HTTP byte totals count entity bodies and exclude HTTP headers and TCP/IP framing; rotating totals also exclude the one-time launcher bootstrap, event collection, and final artifact download. Fixed and rotating paths count different network roles, so byte totals describe this declared accounting boundary, not total production-network cost. The timing is one run per architecture and is not a robust latency benchmark.

The class-capped, three-round smoke is not a diagnostic-quality experiment. Accuracy and macro-F1 are retained to check that both paths evaluate the same task; they must not be cited as field performance. A multi-host trial, repeated timed runs, larger data/training budget, dropout/recovery experiment, and the fully matched central/federated architecture matrix remain separate work.

## Artifacts

- Fixed run report: [`federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261119\fixed\REPORT.md`](fixed/REPORT.md).
- Rotating run report: [`federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261119\rotating\REPORT.md`](rotating/REPORT.md).
- Comparison JSON: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261119\comparison-006479cd7126-5e565c990e9d.json`.
- Comparison CSV: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261119\comparison.csv`.
- Launcher logs: `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261119\logs\fixed-20261121-100726.log` and `federated\results\architecture-matrix-20261121\dirichlet_alpha_0.5-seed-20261119\logs\rotating-20261121-100726.log`.
