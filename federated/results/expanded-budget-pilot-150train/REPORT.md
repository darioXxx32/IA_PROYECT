# Expanded-budget 150-image pilot

This is a single-seed pilot, not a replicated comparison or a field-quality claim.
- Seed: 20261111; fixed split seed: 20261107; partition: dirichlet_alpha_0.5.
- Data: 5850 training, 780 validation, and 780 test images across 39 classes.
- Centralized, FedAvg, and FedProx use identical duplicate-safe split manifests.
- Federated budget: 20 rounds, one local epoch per farm per round; FedProx mu=0.01.
- Results are exploratory until repeated across seeds and partition regimes.

| Method | Test accuracy | Macro-F1 | Test samples |
|---|---:|---:|---:|
| Centralized | 0.4410 | 0.4224 | 780 |
| fedavg | 0.1628 | 0.1037 | 780 |
| fedprox_mu_0.01 | 0.1026 | 0.0573 | 780 |
