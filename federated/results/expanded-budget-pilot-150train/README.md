# 150-image-per-class pilot artifacts

This directory contains one duplicate-safe pilot, not a repeated-seed result. The run used seed `20261111`, fixed split seed `20261107`, the `dirichlet_alpha_0.5` farm partition, 20 federated rounds, and 150/20/20 train/validation/test images per class. Centralized, FedAvg, and FedProx used the same split manifests.

## Files

- `REPORT.md`: short result table and limits.
- `plan.json`: declared pilot scope and budget.
- `federated-config.json`, `centralized-config.json`: exact run configurations.
- `manifest-hashes.json`: hashes for the shared train/validation/test manifests.
- `pilot-results.json`: complete paired raw results.
- `expanded-budget-pilot-150train.json`: dashboard input; this file labels the run as a one-seed pilot.
- `federated/`, `centralized/`: model outputs, checkpoint histories, results, and the same split manifests.
- `logs/`: preparation and training output, plus the full project unit-test output.
- `dashboard-preview.png`, `dashboard-visual-check.json`: rendered Edge view and browser/API verification.

Run the pilot from the repository root with `python -m federated.experiments.run_expanded_budget_pilot`. The default output path is this directory. Preserve or copy the directory before rerunning if you need to retain this exact result.
