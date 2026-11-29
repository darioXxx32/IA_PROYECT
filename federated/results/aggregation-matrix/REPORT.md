# Paired aggregation-rule matrix

- Completed pairs: 12 of 12.
- Seeds: 20261108, 20261109, 20261110; fixed split seed: 20261107.
- Partitions: iid, dirichlet_alpha_1.0, dirichlet_alpha_0.5, dominant_85_7.5; 20 rounds; one local epoch per round.
- Baseline: existing FedAvg sample-weighted result from the matching repeated-seed run.
- Candidate: equal-client FedAvg result trained with the same seed, split, partition indices, architecture, and local-training settings.
- The tables report means and sample standard deviations across the three paired seeds. They are descriptive and conditional on the fixed held-out split.

| Partition | Weighted accuracy | Equal-client accuracy | Equal - weighted accuracy | Weighted macro-F1 | Equal-client macro-F1 | Equal - weighted macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| iid | 20.60% +/- 2.18% | 20.60% +/- 2.18% | 0.00% +/- 0.00% | 0.1580 +/- 0.0168 | 0.1580 +/- 0.0168 | 0.0000 +/- 0.0000 |
| dirichlet_alpha_1.0 | 8.85% +/- 2.24% | 8.42% +/- 2.74% | -0.43% +/- 0.58% | 0.0408 +/- 0.0183 | 0.0407 +/- 0.0208 | 0.0000 +/- 0.0035 |
| dirichlet_alpha_0.5 | 5.77% +/- 3.82% | 6.54% +/- 2.94% | 0.77% +/- 0.90% | 0.0225 +/- 0.0269 | 0.0298 +/- 0.0187 | 0.0074 +/- 0.0087 |
| dominant_85_7.5 | 5.00% +/- 1.22% | 5.60% +/- 1.99% | 0.60% +/- 2.15% | 0.0217 +/- 0.0090 | 0.0218 +/- 0.0146 | 0.0001 +/- 0.0221 |

![Accuracy and macro-F1 by aggregation rule and partition](aggregation-matrix.svg)

## Automated validation

- Federated project tests: 24 passed; log: `../aggregation-comparison-alpha05/logs/federated-tests.txt`.
- Every candidate result contains all configured rounds; regenerated client indices were compared with the paired baseline before aggregation metrics were accepted.

## Interpretation limits

FedAvg weighted results are reused from the existing paired three-seed matrix. This runner regenerated each partition with its original seeds and refuses to run if the client indices differ. The new equal-client condition changes only the model-state averaging weights. The same workstation, capped per-class dataset, single fixed holdout, and simulated farm partitions limit external validity.

This is an aggregation-policy comparison. It does not compare centralized versus federated architecture, use FedProx, model real WAN latency, or prove privacy/fault tolerance. Use per-class and per-farm results in `paired-runs.csv` only as supplementary outcomes; the full per-run JSON and logs are preserved in each partition/seed directory.

## Reproduction

```powershell
& .\venv\Scripts\python.exe -u -m federated.experiments.run_aggregation_matrix --plan-only
& .\venv\Scripts\python.exe -u -m federated.experiments.run_aggregation_matrix
```
la