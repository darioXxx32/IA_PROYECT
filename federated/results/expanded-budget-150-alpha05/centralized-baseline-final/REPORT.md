# Pooled centralized, FedAvg, and FedProx comparison

- Paired records: 3 across 3 seeds and 1 partitions.
- Fixed split seed: 20261107; 780 test images per seed.
- Training: 20 federated rounds x 1 local epoch(s); pooled training uses 20 epochs.
- The same pooled CNN baseline per seed is reused across the 1 selected farm partition(s).
- Reported spread is population SD across 3 training/partition seeds, conditional on one fixed held-out split.

## Test-set metrics by partition

| Partition | Central accuracy | FedAvg accuracy | FedProx accuracy | Central macro-F1 | FedAvg macro-F1 | FedProx macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.5154 +/- 0.0220 | 0.1491 +/- 0.0323 | 0.1585 +/- 0.0408 | 0.4955 +/- 0.0257 | 0.0912 +/- 0.0307 | 0.1021 +/- 0.0415 |

## Paired accuracy differences

Positive central-minus-federated values mean the pooled model scored higher on the same seed/test split.

| Partition | Central - FedAvg | Central - FedProx | FedProx - FedAvg |
|---|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.3662 +/- 0.0169 | 0.3568 +/- 0.0276 | 0.0094 +/- 0.0107 |

## Protocol and limitations

Every centralized run uses the complete pooled training manifest; the federated methods train on the same examples split among three simulated farms. All three use the same initial seed, CNN, optimizer, learning rate, and total per-example epoch exposure. Minibatch order/count and optimization trajectories differ by architecture. The split is duplicate-safe and shared; test labels are not used in training or selection.

The 39-class task uses a class-capped subset (150 training, 20 validation, and 20 test images per class), 20 pooled training epochs, and one workstation. The 3 seeds vary initialization and client allocation, not the fixed holdout. These metrics are preliminary and do not establish field diagnostic performance, external-farm generalization, or privacy. The application must remain a research demonstration until validation and calibration criteria are met.

## Artifacts

`runs.csv` and `summary.json` contain paired metrics. `seed-*/` contains each pooled run, exact manifests, checkpoint, and result JSON; `configs/` and `logs/` preserve execution settings and output.

<!-- seed=20261108 partition=dirichlet_alpha_0.5 central=0.542308 fedavg=0.194872 fedprox=0.215385 -->
<!-- seed=20261109 partition=dirichlet_alpha_0.5 central=0.515385 fedavg=0.126923 fedprox=0.121795 -->
<!-- seed=20261110 partition=dirichlet_alpha_0.5 central=0.488462 fedavg=0.125641 fedprox=0.138462 -->