# CNN aggregation comparison: saved run

- Run ID: `e924c52a235e`
- Seed: `20261118`; split seed: `20261107`; partition seed: `20261118`
- Partition: `dirichlet_alpha_0.5`; 20 federated rounds; one local epoch per round.
- Architecture: `leaf_cnn`; classes: 39; device: `cpu`.
- Split counts: train 2340, validation 780, test 780 (caps: 60/20/20 examples per class).
- Environment: Python `3.14.0`, PyTorch `2.14.1+cpu`, NumPy `2.5.3`; `Windows-11-10.0.26200-SP0`.
- Federated farm training counts: farm-1: 854 (36.5%), farm-2: 535 (22.9%), farm-3: 951 (40.6%).
- Total elapsed time for all three models: 214.02 seconds. This is not a per-method timing comparison.

## Final held-out test metrics

| Model | Aggregation | Test samples | Accuracy | Macro-F1 | Loss |
|---|---|---:|---:|---:|---:|
| centralized | pooled_data | 780 | 0.3244 (32.44%) | 0.2852 | 2.3950 |
| fedavg | sample_weighted | 780 | 0.0821 (8.21%) | 0.0352 | 3.4887 |
| fedavg_equal | equal_client | 780 | 0.0513 (5.13%) | 0.0217 | 3.5325 |

![Test metrics and validation trajectories](aggregation-comparison.svg)

## Interpretation

The two rules are `w_global = sum_k (n_k / sum_j n_j) * w_k` (sample-weighted) and `w_global = (1/K) * sum_k w_k` (equal-client). Here `n_k` is farm k's training sample count and K is the number of responding farms.

This is one seed, one fixed holdout, and one Dirichlet partition. It is a pilot, not a statistical comparison. Centralized training differs from federated training in more than the aggregation rule, so use the paired FedAvg rows to discuss aggregation. In this run, the sample-weighted rule reached higher test accuracy and macro-F1 than equal-client averaging. A separate 12-pair matrix with three seeds and four partition regimes is archived in `../aggregation-matrix/REPORT.md`; the present pilot remains a single-run diagnostic.

The two aggregation runs use the same model, data split, partition, seed, number of rounds, and local training method. Their intended independent variable is how client states are combined. FedProx was not part of this run; it is a local-training objective, not another aggregation rule.

Accuracy is far below a deployment-ready diagnostic level. The test contains 20 examples per class, and the local data is a capped subset whose original source/license still needs confirmation. No agronomic advice or field use is supported by this result.

## Artifacts

- `experiment_results.json`: complete metrics, configuration snapshot, round results, and confusion matrices.
- `data/`: train/validation/test manifests, partition manifests, and partition summary.
- `model_summary.csv`, `round_metrics.csv`, `farm_sizes.csv`, `farm_class_counts.csv`: compact tables for analysis.
- `aggregation-comparison.svg`: dependency-free comparison chart.
- `run.log`: console output from the training command.
- `checkpoints/` and `*_model.pt`: model checkpoints and final weights for reproduction.
- `config-used.json`: exact configuration used.

## Validation

- Federated project unit tests: 24 passed. Full output: `logs/federated-tests.txt`.

## Reproduction

Run from the repository root:

```powershell
& .\venv\Scripts\python.exe -m federated.data_prep.prepare_data --config federated/configs/config-aggregation-comparison.json
& .\venv\Scripts\python.exe -u -m federated.learning.run_experiment --config federated/configs/config-aggregation-comparison.json
& .\venv\Scripts\python.exe -m federated.analysis.summarize_aggregation_comparison
```
