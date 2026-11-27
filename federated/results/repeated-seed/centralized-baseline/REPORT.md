# Pooled centralized, FedAvg, and FedProx comparison

- Paired records: 12 across 3 seeds and 4 partitions.
- Fixed split seed: 20261107; 780 test images per seed.
- Training: 20 federated rounds x 1 local epoch(s); pooled training uses 20 epochs.
- The same pooled CNN baseline per seed is reused across the four farm partitions.
- Reported spread is population SD across three training/partition seeds, conditional on one fixed held-out split.

## Test-set metrics by partition

| Partition | Central accuracy | FedAvg accuracy | FedProx accuracy | Central macro-F1 | FedAvg macro-F1 | FedProx macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.3748 +/- 0.0253 | 0.0577 +/- 0.0312 | 0.0479 +/- 0.0137 | 0.3452 +/- 0.0221 | 0.0225 +/- 0.0220 | 0.0129 +/- 0.0107 |
| dirichlet_alpha_1.0 | 0.3748 +/- 0.0253 | 0.0885 +/- 0.0183 | 0.0739 +/- 0.0178 | 0.3452 +/- 0.0221 | 0.0408 +/- 0.0149 | 0.0276 +/- 0.0157 |
| dominant_85_7.5 | 0.3748 +/- 0.0253 | 0.0500 +/- 0.0100 | 0.0376 +/- 0.0079 | 0.3452 +/- 0.0221 | 0.0217 +/- 0.0074 | 0.0111 +/- 0.0060 |
| iid | 0.3748 +/- 0.0253 | 0.2060 +/- 0.0178 | 0.1846 +/- 0.0383 | 0.3452 +/- 0.0221 | 0.1580 +/- 0.0138 | 0.1370 +/- 0.0315 |

## Paired accuracy differences

Positive central-minus-federated values mean the pooled model scored higher on the same seed/test split.

| Partition | Central - FedAvg | Central - FedProx | FedProx - FedAvg |
|---|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.3171 +/- 0.0071 | 0.3269 +/- 0.0129 | -0.0098 +/- 0.0178 |
| dirichlet_alpha_1.0 | 0.2863 +/- 0.0180 | 0.3009 +/- 0.0105 | -0.0145 +/- 0.0079 |
| dominant_85_7.5 | 0.3248 +/- 0.0267 | 0.3372 +/- 0.0179 | -0.0124 +/- 0.0141 |
| iid | 0.1688 +/- 0.0171 | 0.1902 +/- 0.0225 | -0.0214 +/- 0.0208 |

## Protocol and limitations

Every centralized run uses the complete pooled training manifest; the federated methods train on the same examples split among three simulated farms. All three use the same initial seed, CNN, optimizer, learning rate, and total per-example epoch exposure. Minibatch order/count and optimization trajectories differ by architecture. The split is duplicate-safe and shared; test labels are not used in training or selection.

The 39-class task uses a class-capped subset (60 training, 20 validation, and 20 test images per class), 20 training epochs, and one workstation. Three seeds vary initialization and client allocation, not the fixed holdout. These metrics are preliminary and do not establish field diagnostic performance, external-farm generalization, or privacy. The application must remain a research demonstration until validation and calibration criteria are met.

## Artifacts

`runs.csv` and `summary.json` contain paired metrics. `seed-*/` contains each pooled run, exact manifests, checkpoint, and result JSON; `configs/` and `logs/` preserve execution settings and output.

<!-- seed=20261108 partition=dirichlet_alpha_0.5 central=0.410256 fedavg=0.100000 fedprox=0.065385 -->
<!-- seed=20261109 partition=dirichlet_alpha_0.5 central=0.361538 fedavg=0.047436 fedprox=0.046154 -->
<!-- seed=20261110 partition=dirichlet_alpha_0.5 central=0.352564 fedavg=0.025641 fedprox=0.032051 -->
<!-- seed=20261108 partition=dirichlet_alpha_1.0 central=0.410256 fedavg=0.103846 fedprox=0.096154 -->
<!-- seed=20261109 partition=dirichlet_alpha_1.0 central=0.361538 fedavg=0.098718 fedprox=0.073077 -->
<!-- seed=20261110 partition=dirichlet_alpha_1.0 central=0.352564 fedavg=0.062821 fedprox=0.052564 -->
<!-- seed=20261108 partition=dominant_85_7.5 central=0.410256 fedavg=0.048718 fedprox=0.048718 -->
<!-- seed=20261109 partition=dominant_85_7.5 central=0.361538 fedavg=0.062821 fedprox=0.030769 -->
<!-- seed=20261110 partition=dominant_85_7.5 central=0.352564 fedavg=0.038462 fedprox=0.033333 -->
<!-- seed=20261108 partition=iid central=0.410256 fedavg=0.226923 fedprox=0.233333 -->
<!-- seed=20261109 partition=iid central=0.361538 fedavg=0.183333 fedprox=0.139744 -->
<!-- seed=20261110 partition=iid central=0.352564 fedavg=0.207692 fedprox=0.180769 -->