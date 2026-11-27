# Matched fixed-versus-rotating HTTP architecture matrix

- Completed paired runs: 9/9.
- Seeds: 20261118, 20261119, 20261120.
- Partitions: iid, dirichlet_alpha_1.0, dirichlet_alpha_0.5.
- Common budget: 4 rounds, 2 local epoch(s), up to 25 train, 8 validation, and 8 test images per class.
- The image split seed is held fixed from the base configuration; the farm partition and model seed vary by replicate.
- Every pair runs on the same workstation as independent localhost processes.

| Partition | n | Fixed accuracy mean ± SD | Rotating accuracy mean ± SD | Δ accuracy mean ± SD | Fixed macro-F1 mean ± SD | Rotating macro-F1 mean ± SD | Exact final-state pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| iid | 3 | 0.0459 ± 0.0170 | 0.0459 ± 0.0170 | 0.0000 ± 0.0000 | 0.0078 ± 0.0047 | 0.0078 ± 0.0047 | 3/3 |
| dirichlet_alpha_1.0 | 3 | 0.0363 ± 0.0054 | 0.0363 ± 0.0054 | 0.0000 ± 0.0000 | 0.0080 ± 0.0039 | 0.0080 ± 0.0039 | 3/3 |
| dirichlet_alpha_0.5 | 3 | 0.0331 ± 0.0066 | 0.0331 ± 0.0066 | 0.0000 ± 0.0000 | 0.0038 ± 0.0025 | 0.0038 ± 0.0025 | 3/3 |

## Partition checks

The class distributions were read from each generated farm partition. Mean pairwise Jensen-Shannon divergence (JSD) is reported in bits; zero denotes identical client label distributions. Normalized entropy is the mean client label entropy divided by the maximum entropy for 39 classes. These checks confirm that IID and both Dirichlet conditions differ in generated label composition.

| Partition | Mean pairwise JSD (bits) | Mean normalized client entropy | Training examples across farms |
|---|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.4571 | 0.8766 | 975 |
| dirichlet_alpha_1.0 | 0.2540 | 0.9344 | 975 |
| iid | 0.0000 | 1.0000 | 975 |

Per-seed counts, split counts, seeds, and diagnostics are in `partition-diagnostics.csv` and `partition-diagnostics.json`. The validation/test split seed is fixed across the matrix; only farm partition and model seeds vary.

## Interpretation limits

This matrix compares the two implemented message/aggregation paths under matched settings. Its accuracy and macro-F1 describe only the declared local dataset subset, seeds, partitions, and training budget. They are not evidence of field diagnostic quality. Timing is local single-run process timing, not a throughput benchmark. HTTP byte accounting excludes headers and TCP/IP framing; the rotating path has a distinct bootstrap and artifact-retrieval boundary recorded in each paired report.

## Artifacts

Each row in `runs.csv` points to its config, pairwise JSON, and log. Pair folders retain the architecture result JSONs, checkpoints, node journals, and individual reports.

## Extended class, farm, and round diagnostics

The following diagnostics were calculated from the saved JSON records; no models were retrained. Values are mean +/- population SD across three seeds. Farm-local test subsets are generated from the same held-out images using the corresponding training-partition proportions; they are simulated diagnostics, not independent farm datasets.

| Partition | S_delta fixed | S_delta rotating | Exact final states |
|---|---:|---:|---:|
| dirichlet_alpha_0.5 | 0.00138 +/- 0.00107 | 0.00138 +/- 0.00107 | 3/3 per seed pair |
| dirichlet_alpha_1.0 | 0.00700 +/- 0.00225 | 0.00700 +/- 0.00225 | 3/3 per seed pair |
| iid | 0.01060 +/- 0.00672 | 0.01060 +/- 0.00672 | 3/3 per seed pair |

| Partition | Farm | Test samples/seed (range) | Accuracy mean +/- SD | Macro-F1 mean +/- SD |
|---|---|---:|---:|---:|
| dirichlet_alpha_0.5 | farm-1 | 90-113 | 0.0124 +/- 0.0109 | 0.0014 +/- 0.0011 |
| dirichlet_alpha_0.5 | farm-2 | 77-104 | 0.0174 +/- 0.0163 | 0.0044 +/- 0.0032 |
| dirichlet_alpha_0.5 | farm-3 | 95-145 | 0.0595 +/- 0.0169 | 0.0068 +/- 0.0040 |
| dirichlet_alpha_1.0 | farm-1 | 82-121 | 0.0253 +/- 0.0128 | 0.0025 +/- 0.0016 |
| dirichlet_alpha_1.0 | farm-2 | 85-104 | 0.0290 +/- 0.0184 | 0.0049 +/- 0.0044 |
| dirichlet_alpha_1.0 | farm-3 | 106-126 | 0.0514 +/- 0.0038 | 0.0124 +/- 0.0062 |
| iid | farm-1 | 117-117 | 0.0513 +/- 0.0185 | 0.0093 +/- 0.0064 |
| iid | farm-2 | 117-117 | 0.0399 +/- 0.0145 | 0.0053 +/- 0.0031 |
| iid | farm-3 | 78-78 | 0.0470 +/- 0.0218 | 0.0076 +/- 0.0045 |

Per-class recall for all 39 classes and three partitions is in [`per-class-recall.csv`](per-class-recall.csv); its source metrics and stability records are in [`extended-diagnostics.json`](extended-diagnostics.json). Fixed and rotating recall match for every paired run because the final model states match exactly. Each class has only eight test images per seed, so recall increments are coarse and these results are descriptive.
