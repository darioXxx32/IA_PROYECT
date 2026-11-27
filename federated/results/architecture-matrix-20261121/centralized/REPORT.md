# Centralized and federated architecture comparison

- Paired seed/partition rows: 9.
- Training seeds: 20261118, 20261119, 20261120.
- Partitions: dirichlet_alpha_0.5, dirichlet_alpha_1.0, iid.
- Shared test split: 312 examples; exact manifest SHA-256 checks passed.
- Budget: 4 federated rounds × 2 local epochs; the pooled model trains for 8 epochs.
- One pooled baseline is trained per seed and reused across partition regimes; it trains on all pooled training images.
- The same CNN, optimizer, learning rate, seed, class order, image split, and per-image epoch exposure are used.

## Test metrics by farm partition

Values are mean ± population SD across the paired seeds. Accuracy and macro-F1 are test-set metrics.

| Partition | Central accuracy | Fixed HTTP accuracy | Rotating accuracy | Central macro-F1 | Fixed HTTP macro-F1 | Rotating macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.0833 ± 0.0120 | 0.0331 ± 0.0066 | 0.0331 ± 0.0066 | 0.0354 ± 0.0047 | 0.0038 ± 0.0025 | 0.0038 ± 0.0025 |
| dirichlet_alpha_1.0 | 0.0833 ± 0.0120 | 0.0363 ± 0.0054 | 0.0363 ± 0.0054 | 0.0354 ± 0.0047 | 0.0080 ± 0.0039 | 0.0080 ± 0.0039 |
| iid | 0.0833 ± 0.0120 | 0.0459 ± 0.0170 | 0.0459 ± 0.0170 | 0.0354 ± 0.0047 | 0.0078 ± 0.0047 | 0.0078 ± 0.0047 |

## Paired differences

Positive central-minus-federated values mean the centralized model scored higher on that metric for the same seed and test split.

| Partition | Central − fixed accuracy | Central − rotating accuracy | Rotating − fixed accuracy | Central − fixed macro-F1 | Central − rotating macro-F1 |
|---|---:|---:|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.0502 ± 0.0149 | 0.0502 ± 0.0149 | 0.0000 ± 0.0000 | 0.0316 ± 0.0072 | 0.0316 ± 0.0072 |
| dirichlet_alpha_1.0 | 0.0470 ± 0.0066 | 0.0470 ± 0.0066 | 0.0000 ± 0.0000 | 0.0274 ± 0.0086 | 0.0274 ± 0.0086 |
| iid | 0.0374 ± 0.0267 | 0.0374 ± 0.0267 | 0.0000 ± 0.0000 | 0.0276 ± 0.0012 | 0.0276 ± 0.0012 |

## Protocol and interpretation limits

For each seed, the centralized CNN uses the complete pooled training manifest. The federated paths use the same examples split among three farm partitions and train each local partition for the same total number of epochs across rounds. This matches per-example data exposure, but not the number/order of minibatch optimizer updates or optimization trajectory. The centralized baseline has no network messages, so its training time is not a direct measure of distributed communication efficiency.

The matrix is a small, class-capped experiment on one workstation. The partitions are simulated from one local dataset, and the test set contains only the declared 312 examples. These results compare this implementation under three seeds; they do not establish field diagnostic quality, privacy, WAN behavior, or general superiority of centralized or federated learning.

## Artifacts

`runs.csv` contains each paired seed/partition result. `summary.json` stores means and population standard deviations. `centralized/<seed>/` contains the exact run config, split manifests, logs, model, metrics, and checkpoint for the pooled run.

## Exact run records

| Seed | Partition | Central accuracy | Fixed accuracy | Rotating accuracy | Test samples |
|---:|---|---:|---:|---:|---:|
| 20261118 | dirichlet_alpha_0.5 | 0.0865 | 0.0417 | 0.0417 | 312 |
| 20261119 | dirichlet_alpha_0.5 | 0.0962 | 0.0256 | 0.0256 | 312 |
| 20261120 | dirichlet_alpha_0.5 | 0.0673 | 0.0321 | 0.0321 | 312 |
| 20261118 | dirichlet_alpha_1.0 | 0.0865 | 0.0385 | 0.0385 | 312 |
| 20261119 | dirichlet_alpha_1.0 | 0.0962 | 0.0417 | 0.0417 | 312 |
| 20261120 | dirichlet_alpha_1.0 | 0.0673 | 0.0288 | 0.0288 | 312 |
| 20261118 | iid | 0.0865 | 0.0256 | 0.0256 | 312 |
| 20261119 | iid | 0.0962 | 0.0449 | 0.0449 | 312 |
| 20261120 | iid | 0.0673 | 0.0673 | 0.0673 | 312 |
