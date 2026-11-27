# Pooled centralized, FedAvg, and FedProx comparison

- Paired records: 12 across 3 seeds and 4 partitions.
- Fixed split seed: 20261107; 780 test images per seed.
- Training: 20 federated rounds x 1 local epoch(s); pooled training uses 20 epochs.
- The same pooled CNN baseline per seed is reused across the four farm partitions.
- Reported spread is population SD across three training/partition seeds, conditional on one fixed held-out split.

## Test-set metrics by partition

| Partition | Central accuracy | FedAvg accuracy | FedProx accuracy | Central macro-F1 | FedAvg macro-F1 | FedProx macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.4752 +/- 0.0112 | 0.1175 +/- 0.0076 | 0.0855 +/- 0.0099 | 0.4525 +/- 0.0120 | 0.0737 +/- 0.0082 | 0.0482 +/- 0.0079 |
| dirichlet_alpha_1.0 | 0.4752 +/- 0.0112 | 0.1274 +/- 0.0115 | 0.1081 +/- 0.0214 | 0.4525 +/- 0.0120 | 0.0761 +/- 0.0106 | 0.0637 +/- 0.0156 |
| dominant_85_7.5 | 0.4752 +/- 0.0112 | 0.0889 +/- 0.0085 | 0.0966 +/- 0.0074 | 0.4525 +/- 0.0120 | 0.0493 +/- 0.0080 | 0.0517 +/- 0.0066 |
| iid | 0.4752 +/- 0.0112 | 0.2923 +/- 0.0100 | 0.2842 +/- 0.0294 | 0.4525 +/- 0.0120 | 0.2506 +/- 0.0120 | 0.2371 +/- 0.0318 |

## Paired accuracy differences

Positive central-minus-federated values mean the pooled model scored higher on the same seed/test split.

| Partition | Central - FedAvg | Central - FedProx | FedProx - FedAvg |
|---|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.3577 +/- 0.0118 | 0.3897 +/- 0.0191 | -0.0321 +/- 0.0171 |
| dirichlet_alpha_1.0 | 0.3479 +/- 0.0089 | 0.3671 +/- 0.0228 | -0.0192 +/- 0.0138 |
| dominant_85_7.5 | 0.3863 +/- 0.0153 | 0.3786 +/- 0.0040 | 0.0077 +/- 0.0127 |
| iid | 0.1829 +/- 0.0196 | 0.1910 +/- 0.0300 | -0.0081 +/- 0.0248 |

## Protocol and limitations

Every centralized run uses the complete pooled training manifest; the federated methods train on the same examples split among three simulated farms. All three use the same initial seed, CNN, optimizer, learning rate, and total per-example epoch exposure. Minibatch order/count and optimization trajectories differ by architecture. The split is duplicate-safe and shared; test labels are not used in training or selection.

The 39-class task uses a class-capped subset (100 training, 20 validation, and 20 test images per class), 20 training epochs, and one workstation. Three seeds vary initialization and client allocation, not the fixed holdout. These metrics are preliminary and do not establish field diagnostic performance, external-farm generalization, or privacy. The application must remain a research demonstration until validation and calibration criteria are met.

## Artifacts

`runs.csv` and `summary.json` contain paired metrics. `seed-*/` contains each pooled run, exact manifests, checkpoint, and result JSON; `configs/` and `logs/` preserve execution settings and output.

<!-- seed=20261108 partition=dirichlet_alpha_0.5 central=0.487179 fedavg=0.112821 fedprox=0.085897 -->
<!-- seed=20261109 partition=dirichlet_alpha_0.5 central=0.478205 fedavg=0.128205 fedprox=0.073077 -->
<!-- seed=20261110 partition=dirichlet_alpha_0.5 central=0.460256 fedavg=0.111538 fedprox=0.097436 -->
<!-- seed=20261108 partition=dirichlet_alpha_1.0 central=0.487179 fedavg=0.143590 fedprox=0.130769 -->
<!-- seed=20261109 partition=dirichlet_alpha_1.0 central=0.478205 fedavg=0.117949 fedprox=0.079487 -->
<!-- seed=20261110 partition=dirichlet_alpha_1.0 central=0.460256 fedavg=0.120513 fedprox=0.114103 -->
<!-- seed=20261108 partition=dominant_85_7.5 central=0.487179 fedavg=0.079487 fedprox=0.105128 -->
<!-- seed=20261109 partition=dominant_85_7.5 central=0.478205 fedavg=0.100000 fedprox=0.097436 -->
<!-- seed=20261110 partition=dominant_85_7.5 central=0.460256 fedavg=0.087179 fedprox=0.087179 -->
<!-- seed=20261108 partition=iid central=0.487179 fedavg=0.291026 fedprox=0.315385 -->
<!-- seed=20261109 partition=iid central=0.478205 fedavg=0.280769 fedprox=0.244872 -->
<!-- seed=20261110 partition=iid central=0.460256 fedavg=0.305128 fedprox=0.292308 -->
