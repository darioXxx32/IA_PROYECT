# Repeated-seed experiment summary

Completed 12 of 12 planned partition/seed replicates. 
The split seed is fixed at `20261107`; the farm partition and model seed vary. 
Each replicate pairs FedAvg with FedProx (`mu=0.01`), using 20 rounds and the same held-out examples.

Values are mean +/- sample standard deviation across completed seeds; these are descriptive summaries, not a significance test. Since the held-out split is fixed, spread is conditional on that split and does not measure test-sample or external-farm variation.

## Per-seed paired runs

| Partition | Seed | Method | Accuracy | Macro-F1 | Stability S_delta_accuracy | Rounds |
|---|---:|---|---:|---:|---:|---:|
| dirichlet_alpha_0.5 | 20261108 | fedavg | 11.28% | 0.0685 | 0.01278 | 20 |
| dirichlet_alpha_0.5 | 20261108 | fedprox_mu_0.01 | 8.59% | 0.0498 | 0.01244 | 20 |
| dirichlet_alpha_0.5 | 20261109 | fedavg | 12.82% | 0.0853 | 0.01052 | 20 |
| dirichlet_alpha_0.5 | 20261109 | fedprox_mu_0.01 | 7.31% | 0.0378 | 0.00928 | 20 |
| dirichlet_alpha_0.5 | 20261110 | fedavg | 11.15% | 0.0673 | 0.01172 | 20 |
| dirichlet_alpha_0.5 | 20261110 | fedprox_mu_0.01 | 9.74% | 0.0569 | 0.01056 | 20 |
| dirichlet_alpha_1.0 | 20261108 | fedavg | 14.36% | 0.0883 | 0.00992 | 20 |
| dirichlet_alpha_1.0 | 20261108 | fedprox_mu_0.01 | 13.08% | 0.0782 | 0.01604 | 20 |
| dirichlet_alpha_1.0 | 20261109 | fedavg | 11.79% | 0.0624 | 0.02168 | 20 |
| dirichlet_alpha_1.0 | 20261109 | fedprox_mu_0.01 | 7.95% | 0.0421 | 0.02144 | 20 |
| dirichlet_alpha_1.0 | 20261110 | fedavg | 12.05% | 0.0776 | 0.01216 | 20 |
| dirichlet_alpha_1.0 | 20261110 | fedprox_mu_0.01 | 11.41% | 0.0707 | 0.01305 | 20 |
| dominant_85_7.5 | 20261108 | fedavg | 7.95% | 0.0518 | 0.01141 | 20 |
| dominant_85_7.5 | 20261108 | fedprox_mu_0.01 | 10.51% | 0.0605 | 0.01327 | 20 |
| dominant_85_7.5 | 20261109 | fedavg | 10.00% | 0.0575 | 0.01285 | 20 |
| dominant_85_7.5 | 20261109 | fedprox_mu_0.01 | 9.74% | 0.0447 | 0.01120 | 20 |
| dominant_85_7.5 | 20261110 | fedavg | 8.72% | 0.0384 | 0.01585 | 20 |
| dominant_85_7.5 | 20261110 | fedprox_mu_0.01 | 8.72% | 0.0499 | 0.01110 | 20 |
| iid | 20261108 | fedavg | 29.10% | 0.2405 | 0.01912 | 20 |
| iid | 20261108 | fedprox_mu_0.01 | 31.54% | 0.2679 | 0.01912 | 20 |
| iid | 20261109 | fedavg | 28.08% | 0.2439 | 0.01255 | 20 |
| iid | 20261109 | fedprox_mu_0.01 | 24.49% | 0.1934 | 0.01092 | 20 |
| iid | 20261110 | fedavg | 30.51% | 0.2675 | 0.02292 | 20 |
| iid | 20261110 | fedprox_mu_0.01 | 29.23% | 0.2501 | 0.01683 | 20 |

## Summary across seeds

| Partition | Method | Accuracy | Macro-F1 | Stability S_delta_accuracy |
|---|---|---:|---:|---:|
| dirichlet_alpha_0.5 | fedavg | 11.75% +/- 0.93% | 0.0737 +/- 0.0101 | 0.01167 +/- 0.00113 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | 8.55% +/- 1.22% | 0.0482 +/- 0.0096 | 0.01076 +/- 0.00159 |
| dirichlet_alpha_1.0 | fedavg | 12.74% +/- 1.41% | 0.0761 +/- 0.0130 | 0.01459 +/- 0.00624 |
| dirichlet_alpha_1.0 | fedprox_mu_0.01 | 10.81% +/- 2.62% | 0.0637 +/- 0.0191 | 0.01685 +/- 0.00425 |
| dominant_85_7.5 | fedavg | 8.89% +/- 1.04% | 0.0493 +/- 0.0098 | 0.01337 +/- 0.00227 |
| dominant_85_7.5 | fedprox_mu_0.01 | 9.66% +/- 0.90% | 0.0517 +/- 0.0080 | 0.01186 +/- 0.00122 |
| iid | fedavg | 29.23% +/- 1.22% | 0.2506 +/- 0.0147 | 0.01820 +/- 0.00524 |
| iid | fedprox_mu_0.01 | 28.42% +/- 3.60% | 0.2371 +/- 0.0389 | 0.01562 +/- 0.00423 |

## Paired method differences

FedProx (`mu=0.01`) minus FedAvg, paired by partition and seed.

| Partition | Seeds | Accuracy difference | Macro-F1 difference |
|---|---:|---:|---:|
| iid | 3 | -0.81% +/- 3.04% | -0.0135 +/- 0.0391 |
| dirichlet_alpha_1.0 | 3 | -1.92% +/- 1.70% | -0.0124 +/- 0.0070 |
| dirichlet_alpha_0.5 | 3 | -3.21% +/- 2.10% | -0.0255 +/- 0.0195 |
| dominant_85_7.5 | 3 | 0.77% +/- 1.56% | 0.0025 +/- 0.0133 |

## Per-farm held-out metrics

Farm test subsets follow each partition's training-label allocation; interpret these as local-slice diagnostics, not as a shared test distribution.

| Partition | Method | Farm | Accuracy | Macro-F1 | Mean test samples |
|---|---|---|---:|---:|---:|
| dirichlet_alpha_0.5 | fedavg | farm-1 | 11.49% +/- 2.59% | 0.0814 +/- 0.0209 | 253.3 |
| dirichlet_alpha_0.5 | fedavg | farm-2 | 12.29% +/- 5.62% | 0.0730 +/- 0.0234 | 277.0 |
| dirichlet_alpha_0.5 | fedavg | farm-3 | 11.05% +/- 5.79% | 0.0714 +/- 0.0337 | 249.7 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-1 | 8.35% +/- 1.73% | 0.0525 +/- 0.0167 | 253.3 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-2 | 8.17% +/- 4.42% | 0.0469 +/- 0.0251 | 277.0 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-3 | 8.89% +/- 3.76% | 0.0538 +/- 0.0214 | 249.7 |
| dirichlet_alpha_1.0 | fedavg | farm-1 | 13.63% +/- 3.40% | 0.0746 +/- 0.0163 | 283.7 |
| dirichlet_alpha_1.0 | fedavg | farm-2 | 10.54% +/- 0.17% | 0.0717 +/- 0.0085 | 249.7 |
| dirichlet_alpha_1.0 | fedavg | farm-3 | 13.78% +/- 0.94% | 0.0753 +/- 0.0114 | 246.7 |
| dirichlet_alpha_1.0 | fedprox_mu_0.01 | farm-1 | 12.28% +/- 3.14% | 0.0733 +/- 0.0087 | 283.7 |
| dirichlet_alpha_1.0 | fedprox_mu_0.01 | farm-2 | 8.71% +/- 2.11% | 0.0543 +/- 0.0112 | 249.7 |
| dirichlet_alpha_1.0 | fedprox_mu_0.01 | farm-3 | 11.26% +/- 2.59% | 0.0592 +/- 0.0180 | 246.7 |
| dominant_85_7.5 | fedavg | farm-1 | 10.99% +/- 1.60% | 0.0477 +/- 0.0112 | 273.0 |
| dominant_85_7.5 | fedavg | farm-2 | 9.10% +/- 1.73% | 0.0398 +/- 0.0214 | 260.0 |
| dominant_85_7.5 | fedavg | farm-3 | 6.34% +/- 4.46% | 0.0316 +/- 0.0227 | 247.0 |
| dominant_85_7.5 | fedprox_mu_0.01 | farm-1 | 9.40% +/- 2.44% | 0.0429 +/- 0.0114 | 273.0 |
| dominant_85_7.5 | fedprox_mu_0.01 | farm-2 | 10.64% +/- 1.46% | 0.0461 +/- 0.0179 | 260.0 |
| dominant_85_7.5 | fedprox_mu_0.01 | farm-3 | 8.91% +/- 3.86% | 0.0292 +/- 0.0062 | 247.0 |
| iid | fedavg | farm-1 | 29.30% +/- 2.20% | 0.2469 +/- 0.0183 | 273.0 |
| iid | fedavg | farm-2 | 29.06% +/- 1.12% | 0.2457 +/- 0.0116 | 273.0 |
| iid | fedavg | farm-3 | 29.34% +/- 1.50% | 0.2513 +/- 0.0152 | 234.0 |
| iid | fedprox_mu_0.01 | farm-1 | 29.18% +/- 3.74% | 0.2418 +/- 0.0347 | 273.0 |
| iid | fedprox_mu_0.01 | farm-2 | 28.33% +/- 4.08% | 0.2305 +/- 0.0395 | 273.0 |
| iid | fedprox_mu_0.01 | farm-3 | 27.64% +/- 3.97% | 0.2311 +/- 0.0450 | 234.0 |

## Partition validity diagnostics

Mean pairwise Jensen-Shannon divergence is in bits (0 means identical class distributions). Normalized entropy is 1 for a uniform client label distribution and lower as labels concentrate.

| Partition | Seed | Farm train sizes | Mean pairwise JSD (bits) | Mean normalized client entropy |
|---|---:|---|---:|---:|
| dirichlet_alpha_0.5 | 20261108 | 1389, 1166, 1345 | 0.4803 | 0.8725 |
| dirichlet_alpha_0.5 | 20261109 | 1195, 1564, 1141 | 0.4706 | 0.8729 |
| dirichlet_alpha_0.5 | 20261110 | 1175, 1443, 1282 | 0.4426 | 0.8827 |
| dirichlet_alpha_1.0 | 20261108 | 1532, 1154, 1214 | 0.3312 | 0.9121 |
| dirichlet_alpha_1.0 | 20261109 | 1410, 1228, 1262 | 0.2636 | 0.9332 |
| dirichlet_alpha_1.0 | 20261110 | 1307, 1361, 1232 | 0.3094 | 0.9182 |
| dominant_85_7.5 | 20261108 | 1313, 1300, 1287 | 0.5500 | 0.8438 |
| dominant_85_7.5 | 20261109 | 1313, 1300, 1287 | 0.5500 | 0.8438 |
| dominant_85_7.5 | 20261110 | 1313, 1300, 1287 | 0.5500 | 0.8438 |
| iid | 20261108 | 1326, 1287, 1287 | 0.0000 | 1.0000 |
| iid | 20261109 | 1326, 1287, 1287 | 0.0000 | 1.0000 |
| iid | 20261110 | 1326, 1287, 1287 | 0.0000 | 1.0000 |
