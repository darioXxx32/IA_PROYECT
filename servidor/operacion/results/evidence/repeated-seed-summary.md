# Repeated-seed experiment summary

Completed 12 of 12 planned partition/seed replicates. 
The split seed is fixed at `20261107`; the farm partition and model seed vary. 
Each replicate pairs FedAvg with FedProx (`mu=0.01`), using 20 rounds and the same held-out examples.

Values are mean +/- sample standard deviation across completed seeds; these are descriptive summaries, not a significance test. Since the held-out split is fixed, spread is conditional on that split and does not measure test-sample or external-farm variation.

## Per-seed paired runs

| Partition | Seed | Method | Accuracy | Macro-F1 | Stability S_delta_accuracy | Rounds |
|---|---:|---|---:|---:|---:|---:|
| dirichlet_alpha_0.5 | 20261108 | fedavg | 10.00% | 0.0532 | 0.00880 | 20 |
| dirichlet_alpha_0.5 | 20261108 | fedprox_mu_0.01 | 6.54% | 0.0279 | 0.01258 | 20 |
| dirichlet_alpha_0.5 | 20261109 | fedavg | 4.74% | 0.0113 | 0.01159 | 20 |
| dirichlet_alpha_0.5 | 20261109 | fedprox_mu_0.01 | 4.62% | 0.0076 | 0.01030 | 20 |
| dirichlet_alpha_0.5 | 20261110 | fedavg | 2.56% | 0.0029 | 0.00391 | 20 |
| dirichlet_alpha_0.5 | 20261110 | fedprox_mu_0.01 | 3.21% | 0.0034 | 0.00404 | 20 |
| dirichlet_alpha_1.0 | 20261108 | fedavg | 10.38% | 0.0504 | 0.01056 | 20 |
| dirichlet_alpha_1.0 | 20261108 | fedprox_mu_0.01 | 9.62% | 0.0496 | 0.01578 | 20 |
| dirichlet_alpha_1.0 | 20261109 | fedavg | 9.87% | 0.0522 | 0.01553 | 20 |
| dirichlet_alpha_1.0 | 20261109 | fedprox_mu_0.01 | 7.31% | 0.0194 | 0.01527 | 20 |
| dirichlet_alpha_1.0 | 20261110 | fedavg | 6.28% | 0.0197 | 0.01135 | 20 |
| dirichlet_alpha_1.0 | 20261110 | fedprox_mu_0.01 | 5.26% | 0.0139 | 0.00683 | 20 |
| dominant_85_7.5 | 20261108 | fedavg | 4.87% | 0.0148 | 0.01265 | 20 |
| dominant_85_7.5 | 20261108 | fedprox_mu_0.01 | 4.87% | 0.0191 | 0.00945 | 20 |
| dominant_85_7.5 | 20261109 | fedavg | 6.28% | 0.0319 | 0.00889 | 20 |
| dominant_85_7.5 | 20261109 | fedprox_mu_0.01 | 3.08% | 0.0095 | 0.00449 | 20 |
| dominant_85_7.5 | 20261110 | fedavg | 3.85% | 0.0185 | 0.00813 | 20 |
| dominant_85_7.5 | 20261110 | fedprox_mu_0.01 | 3.33% | 0.0047 | 0.00706 | 20 |
| iid | 20261108 | fedavg | 22.69% | 0.1723 | 0.01800 | 20 |
| iid | 20261108 | fedprox_mu_0.01 | 23.33% | 0.1756 | 0.02073 | 20 |
| iid | 20261109 | fedavg | 18.33% | 0.1394 | 0.01457 | 20 |
| iid | 20261109 | fedprox_mu_0.01 | 13.97% | 0.0984 | 0.00948 | 20 |
| iid | 20261110 | fedavg | 20.77% | 0.1622 | 0.01528 | 20 |
| iid | 20261110 | fedprox_mu_0.01 | 18.08% | 0.1369 | 0.01446 | 20 |

## Summary across seeds

| Partition | Method | Accuracy | Macro-F1 | Stability S_delta_accuracy |
|---|---|---:|---:|---:|
| dirichlet_alpha_0.5 | fedavg | 5.77% +/- 3.82% | 0.0225 +/- 0.0269 | 0.00810 +/- 0.00389 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | 4.79% +/- 1.67% | 0.0129 +/- 0.0131 | 0.00897 +/- 0.00442 |
| dirichlet_alpha_1.0 | fedavg | 8.85% +/- 2.24% | 0.0408 +/- 0.0183 | 0.01248 +/- 0.00267 |
| dirichlet_alpha_1.0 | fedprox_mu_0.01 | 7.39% +/- 2.18% | 0.0276 +/- 0.0192 | 0.01263 +/- 0.00502 |
| dominant_85_7.5 | fedavg | 5.00% +/- 1.22% | 0.0217 +/- 0.0090 | 0.00989 +/- 0.00242 |
| dominant_85_7.5 | fedprox_mu_0.01 | 3.76% +/- 0.97% | 0.0111 +/- 0.0073 | 0.00700 +/- 0.00248 |
| iid | fedavg | 20.60% +/- 2.18% | 0.1580 +/- 0.0168 | 0.01595 +/- 0.00181 |
| iid | fedprox_mu_0.01 | 18.46% +/- 4.69% | 0.1370 +/- 0.0386 | 0.01489 +/- 0.00564 |

## Paired method differences

FedProx (`mu=0.01`) minus FedAvg, paired by partition and seed.

| Partition | Seeds | Accuracy difference | Macro-F1 difference |
|---|---:|---:|---:|
| iid | 3 | -2.14% +/- 2.55% | -0.0210 +/- 0.0224 |
| dirichlet_alpha_1.0 | 3 | -1.45% +/- 0.97% | -0.0131 +/- 0.0172 |
| dirichlet_alpha_0.5 | 3 | -0.98% +/- 2.18% | -0.0095 +/- 0.0138 |
| dominant_85_7.5 | 3 | -1.24% +/- 1.72% | -0.0106 +/- 0.0136 |

## Per-farm held-out metrics

Farm test subsets follow each partition's training-label allocation; interpret these as local-slice diagnostics, not as a shared test distribution.

| Partition | Method | Farm | Accuracy | Macro-F1 | Mean test samples |
|---|---|---|---:|---:|---:|
| dirichlet_alpha_0.5 | fedavg | farm-1 | 5.06% +/- 6.45% | 0.0287 +/- 0.0443 | 230.0 |
| dirichlet_alpha_0.5 | fedavg | farm-2 | 5.77% +/- 4.58% | 0.0247 +/- 0.0260 | 275.0 |
| dirichlet_alpha_0.5 | fedavg | farm-3 | 5.53% +/- 1.55% | 0.0154 +/- 0.0109 | 275.0 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-1 | 3.69% +/- 4.86% | 0.0181 +/- 0.0289 | 230.0 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-2 | 5.72% +/- 1.68% | 0.0138 +/- 0.0107 | 275.0 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-3 | 3.88% +/- 2.74% | 0.0062 +/- 0.0041 | 275.0 |
| dirichlet_alpha_1.0 | fedavg | farm-1 | 8.80% +/- 3.52% | 0.0372 +/- 0.0166 | 262.3 |
| dirichlet_alpha_1.0 | fedavg | farm-2 | 10.44% +/- 3.71% | 0.0503 +/- 0.0248 | 260.3 |
| dirichlet_alpha_1.0 | fedavg | farm-3 | 7.40% +/- 2.87% | 0.0321 +/- 0.0172 | 257.3 |
| dirichlet_alpha_1.0 | fedprox_mu_0.01 | farm-1 | 7.32% +/- 4.44% | 0.0283 +/- 0.0237 | 262.3 |
| dirichlet_alpha_1.0 | fedprox_mu_0.01 | farm-2 | 8.16% +/- 1.68% | 0.0282 +/- 0.0194 | 260.3 |
| dirichlet_alpha_1.0 | fedprox_mu_0.01 | farm-3 | 6.79% +/- 2.46% | 0.0271 +/- 0.0169 | 257.3 |
| dominant_85_7.5 | fedavg | farm-1 | 7.57% +/- 3.52% | 0.0269 +/- 0.0170 | 273.0 |
| dominant_85_7.5 | fedavg | farm-2 | 3.33% +/- 0.22% | 0.0098 +/- 0.0045 | 260.0 |
| dominant_85_7.5 | fedavg | farm-3 | 3.91% +/- 3.04% | 0.0161 +/- 0.0043 | 247.0 |
| dominant_85_7.5 | fedprox_mu_0.01 | farm-1 | 5.49% +/- 1.32% | 0.0118 +/- 0.0036 | 273.0 |
| dominant_85_7.5 | fedprox_mu_0.01 | farm-2 | 2.95% +/- 1.94% | 0.0041 +/- 0.0023 | 260.0 |
| dominant_85_7.5 | fedprox_mu_0.01 | farm-3 | 2.70% +/- 2.70% | 0.0095 +/- 0.0111 | 247.0 |
| iid | fedavg | farm-1 | 20.39% +/- 1.48% | 0.1576 +/- 0.0156 | 273.0 |
| iid | fedavg | farm-2 | 20.15% +/- 2.23% | 0.1525 +/- 0.0150 | 273.0 |
| iid | fedavg | farm-3 | 21.37% +/- 3.70% | 0.1577 +/- 0.0287 | 234.0 |
| iid | fedprox_mu_0.01 | farm-1 | 18.44% +/- 5.68% | 0.1348 +/- 0.0470 | 273.0 |
| iid | fedprox_mu_0.01 | farm-2 | 17.95% +/- 3.66% | 0.1321 +/- 0.0330 | 273.0 |
| iid | fedprox_mu_0.01 | farm-3 | 19.09% +/- 5.27% | 0.1393 +/- 0.0417 | 234.0 |

## Partition validity diagnostics

Mean pairwise Jensen-Shannon divergence is in bits (0 means identical class distributions). Normalized entropy is 1 for a uniform client label distribution and lower as labels concentrate.

| Partition | Seed | Farm train sizes | Mean pairwise JSD (bits) | Mean normalized client entropy |
|---|---:|---|---:|---:|
| dirichlet_alpha_0.5 | 20261108 | 739, 993, 608 | 0.4832 | 0.8660 |
| dirichlet_alpha_0.5 | 20261109 | 682, 608, 1050 | 0.4376 | 0.8822 |
| dirichlet_alpha_0.5 | 20261110 | 638, 877, 825 | 0.4133 | 0.8912 |
| dirichlet_alpha_1.0 | 20261108 | 726, 772, 842 | 0.2174 | 0.9427 |
| dirichlet_alpha_1.0 | 20261109 | 800, 724, 816 | 0.2305 | 0.9397 |
| dirichlet_alpha_1.0 | 20261110 | 834, 855, 651 | 0.2973 | 0.9202 |
| dominant_85_7.5 | 20261108 | 793, 780, 767 | 0.5509 | 0.8436 |
| dominant_85_7.5 | 20261109 | 793, 780, 767 | 0.5509 | 0.8436 |
| dominant_85_7.5 | 20261110 | 793, 780, 767 | 0.5509 | 0.8436 |
| iid | 20261108 | 780, 780, 780 | 0.0000 | 1.0000 |
| iid | 20261109 | 780, 780, 780 | 0.0000 | 1.0000 |
| iid | 20261110 | 780, 780, 780 | 0.0000 | 1.0000 |
