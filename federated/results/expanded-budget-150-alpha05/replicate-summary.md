# Repeated-seed experiment summary

Completed 3 of 3 planned partition/seed replicates. 
The split seed is fixed at `20261107`; the farm partition and model seed vary. 
Each replicate pairs FedAvg with FedProx (`mu=0.01`), using 20 rounds and the same held-out examples.

Values are mean +/- sample standard deviation across completed seeds; these are descriptive summaries, not a significance test. Since the held-out split is fixed, spread is conditional on that split and does not measure test-sample or external-farm variation.

## Per-seed paired runs

| Partition | Seed | Method | Accuracy | Macro-F1 | Stability S_delta_accuracy | Rounds |
|---|---:|---|---:|---:|---:|---:|
| dirichlet_alpha_0.5 | 20261108 | fedavg | 19.49% | 0.1347 | 0.01317 | 20 |
| dirichlet_alpha_0.5 | 20261108 | fedprox_mu_0.01 | 21.54% | 0.1600 | 0.01369 | 20 |
| dirichlet_alpha_0.5 | 20261109 | fedavg | 12.69% | 0.0693 | 0.01543 | 20 |
| dirichlet_alpha_0.5 | 20261109 | fedprox_mu_0.01 | 12.18% | 0.0653 | 0.00970 | 20 |
| dirichlet_alpha_0.5 | 20261110 | fedavg | 12.56% | 0.0696 | 0.00916 | 20 |
| dirichlet_alpha_0.5 | 20261110 | fedprox_mu_0.01 | 13.85% | 0.0808 | 0.01392 | 20 |

## Summary across seeds

| Partition | Method | Accuracy | Macro-F1 | Stability S_delta_accuracy |
|---|---|---:|---:|---:|
| dirichlet_alpha_0.5 | fedavg | 14.91% +/- 3.96% | 0.0912 +/- 0.0377 | 0.01259 +/- 0.00318 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | 15.85% +/- 4.99% | 0.1021 +/- 0.0508 | 0.01244 +/- 0.00237 |

## Paired method differences

FedProx (`mu=0.01`) minus FedAvg, paired by partition and seed.

| Partition | Seeds | Accuracy difference | Macro-F1 difference |
|---|---:|---:|---:|
| dirichlet_alpha_0.5 | 3 | 0.94% +/- 1.32% | 0.0109 +/- 0.0147 |

## Per-farm held-out metrics

Farm test subsets follow each partition's training-label allocation; interpret these as local-slice diagnostics, not as a shared test distribution.

| Partition | Method | Farm | Accuracy | Macro-F1 | Mean test samples |
|---|---|---|---:|---:|---:|
| dirichlet_alpha_0.5 | fedavg | farm-1 | 16.83% +/- 7.37% | 0.1051 +/- 0.0498 | 288.7 |
| dirichlet_alpha_0.5 | fedavg | farm-2 | 13.63% +/- 1.21% | 0.0868 +/- 0.0351 | 241.7 |
| dirichlet_alpha_0.5 | fedavg | farm-3 | 13.28% +/- 4.12% | 0.0769 +/- 0.0284 | 249.7 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-1 | 18.93% +/- 7.95% | 0.1263 +/- 0.0561 | 288.7 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-2 | 12.78% +/- 4.11% | 0.0835 +/- 0.0449 | 241.7 |
| dirichlet_alpha_0.5 | fedprox_mu_0.01 | farm-3 | 15.36% +/- 2.04% | 0.0902 +/- 0.0226 | 249.7 |

## Partition validity diagnostics

Mean pairwise Jensen-Shannon divergence is in bits (0 means identical class distributions). Normalized entropy is 1 for a uniform client label distribution and lower as labels concentrate.

| Partition | Seed | Farm train sizes | Mean pairwise JSD (bits) | Mean normalized client entropy |
|---|---:|---|---:|---:|
| dirichlet_alpha_0.5 | 20261108 | 2220, 1351, 2279 | 0.4064 | 0.8898 |
| dirichlet_alpha_0.5 | 20261109 | 1966, 2155, 1729 | 0.4404 | 0.8813 |
| dirichlet_alpha_0.5 | 20261110 | 2294, 1955, 1601 | 0.4141 | 0.8911 |
