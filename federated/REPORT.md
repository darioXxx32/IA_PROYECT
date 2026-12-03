# Final implementation: current experimental report

## 1. Project goal and implementation boundary

I implemented a local, reproducible image-classification pipeline for the proposal's three-farm study. It includes an image-folder audit, seeded train/validation/test splits, four controlled client-partition regimes, one shared CNN, a centralized baseline, flat FedAvg, FedProx, an optional semi-centralized hierarchical FedAvg simulation, class and farm metrics, and a RabbitMQ coordinator/worker path that transports actual model tensors. The centralized run is a reference that trains over all training examples. In `run_experiment`, farm trainers work on only their assigned indices but execute sequentially in one process. With RabbitMQ, each farm trainer runs as a separate worker process. Both modes are still on one workstation, not on physically separate farms. The hierarchical mode is locally simulated; RabbitMQ currently runs the flat coordinator-worker topology.

The farm nodes are simulated processes on one workstation. This is not a physical farm deployment, WAN benchmark, privacy guarantee, or field validation. RabbitMQ routes messages; the coordinator owns round state and computes the aggregate. The current coordinator is a single process and has no replicated state or failover.

## 1A. Paired pooled-versus-federated architecture matrix

I added a pooled centralized CNN baseline to the completed fixed/rotating HTTP matrix. For each training seed, I trained the centralized model once on the full pooled training manifest for eight epochs, then paired that same seed's model with IID, Dirichlet alpha=1.0, and Dirichlet alpha=0.5 results. The comparison therefore contains nine seed/partition rows but only three centralized trainings. Before fitting, the runner verifies source comparison JSON metrics and configuration against the matrix CSV; it also copies and SHA-256 checks the common train, validation, and test manifests.

The detailed report, per-seed records, paired deltas, means, and population standard deviations are in [`results/architecture-matrix-20261121/centralized/REPORT.md`](results/architecture-matrix-20261121/centralized/REPORT.md). Centralized accuracy averaged 8.33% (population SD 1.20 percentage points) on the shared 312-example test set. Fixed and rotating HTTP had identical per-seed endpoints in this matrix: mean accuracy was 4.59% on IID, 3.63% on alpha=1.0, and 3.31% on alpha=0.5. This indicates a gap in this short, class-capped pilot; it does not establish a general benefit of centralized training. Macro-F1 remains low, the 39-class task is substantially undertrained, and all farm partitions are simulated from one workstation dataset.

The comparison aligns initialization seed and per-example epoch exposure (eight total epochs), but centralized and federated minibatch counts/order and optimization paths differ. The centralized method has no network transport, so it is not used to claim lower communication cost. The rotating and fixed HTTP implementations agree here because the same synchronous barrier and sample-weighted model update produce the same state; this matrix does not establish resilience or performance across independent machines.

## 1B. Larger-budget pooled, FedAvg, and FedProx comparison

The small HTTP architecture comparison above is a separate systems study. The larger model comparison uses duplicate-safe manifests with 60 training, 20 validation, and 20 test images per class (2,340 / 780 / 780 images total), 20 federated rounds, and three training/partition seeds across IID, Dirichlet alpha=1.0, Dirichlet alpha=0.5, and dominant-farm quantity skew. I trained one pooled centralized model for each predeclared seed for 20 epochs and paired it with the existing FedAvg/FedProx runs in all four partitions. Each pooled result is reused for that seed's four partition rows. Hash checks confirm that the train, validation, and test manifests are identical across those four rows.

| Farm partition | Centralized accuracy | FedAvg accuracy | FedProx accuracy | Centralized macro-F1 | FedAvg macro-F1 | FedProx macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| IID | 37.48% +/- 2.53% | 20.60% +/- 1.78% | 18.46% +/- 3.83% | 0.3452 +/- 0.0221 | 0.1580 +/- 0.0138 | 0.1370 +/- 0.0315 |
| Dirichlet alpha=1.0 | 37.48% +/- 2.53% | 8.85% +/- 1.83% | 7.39% +/- 1.78% | 0.3452 +/- 0.0221 | 0.0408 +/- 0.0149 | 0.0276 +/- 0.0157 |
| Dirichlet alpha=0.5 | 37.48% +/- 2.53% | 5.77% +/- 3.12% | 4.79% +/- 1.37% | 0.3452 +/- 0.0221 | 0.0225 +/- 0.0220 | 0.0129 +/- 0.0107 |
| Dominant farm | 37.48% +/- 2.53% | 5.00% +/- 1.00% | 3.76% +/- 0.79% | 0.3452 +/- 0.0221 | 0.0217 +/- 0.0074 | 0.0111 +/- 0.0060 |

Values are means +/- population standard deviations across three seeds. The seeds vary initialization and farm allocation while the balanced test set remains fixed, so the spread is conditional on one holdout and is not a confidence interval over farms or datasets. Under this configuration, the pooled model scored higher than the federated models, and FedAvg's mean exceeded FedProx's in each tested partition. These observations do not establish general superiority. Farm partitions are simulated from one local dataset; the held-out images are not independent field-farm data. Full per-seed pairs, per-class recall, per-farm metrics, partition checks, model states, and logs are in [`results/repeated-seed/centralized-baseline/`](results/repeated-seed/centralized-baseline/) and [`results/repeated-seed/`](results/repeated-seed/).

The local inference package uses the first seed specified in the run plan, not a checkpoint selected by test score. Temperature scaling was fitted on validation logits only: validation ECE changed from 0.0753 to 0.0462 at temperature 0.9115. This indicates lower calibration error on that validation split; it does not improve accuracy or establish calibration on field images. On the shared test split, the package reports 41.03% accuracy and 0.3763 macro-F1 across 39 classes. The loopback-only photo app processes an upload in memory, does not retain photos or prediction history, and warns that its output is not for diagnosis or treatment. It is a demonstration prototype, not a farmer decision-support release. Package metadata and model checksum are saved in `results/repeated-seed/centralized-baseline/farm-app-package/`.

### 1C. Expanded training-data budget: 100 images per class

To test whether the conclusions from the 60-image cap persisted with a larger training subset, I ran a second, separate duplicate-safe matrix with 100 training images per class. I kept the same split seed, validation and test manifests (20 images per class; 780 examples each), three training/partition seeds, four partitions, 20 federated rounds, one local epoch per round, FedProx `mu=0.01`, and 20 pooled epochs. The training split therefore contains 3,900 images rather than 2,340. I trained 24 federated models (12 paired FedAvg/FedProx replicates) and three pooled models. Each pooled seed is paired with the four corresponding farm-partition rows. This is an expanded-budget follow-up, not a replacement or pooled average with the 60-image matrix.

| Partition | Pooled accuracy | FedAvg accuracy | FedProx accuracy | Pooled macro-F1 | FedAvg macro-F1 | FedProx macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| IID | 47.52% +/- 1.12% | 29.23% +/- 1.00% | 28.42% +/- 2.94% | 0.4525 +/- 0.0120 | 0.2506 +/- 0.0120 | 0.2371 +/- 0.0318 |
| Dirichlet `alpha=1.0` | 47.52% +/- 1.12% | 12.74% +/- 1.15% | 10.81% +/- 2.14% | 0.4525 +/- 0.0120 | 0.0761 +/- 0.0106 | 0.0637 +/- 0.0156 |
| Dirichlet `alpha=0.5` | 47.52% +/- 1.12% | 11.75% +/- 0.76% | 8.55% +/- 0.99% | 0.4525 +/- 0.0120 | 0.0737 +/- 0.0082 | 0.0482 +/- 0.0079 |
| Dominant farm `85/7.5/7.5` | 47.52% +/- 1.12% | 8.89% +/- 0.85% | 9.66% +/- 0.74% | 0.4525 +/- 0.0120 | 0.0493 +/- 0.0080 | 0.0517 +/- 0.0066 |

Entries are means +/- population SD across three seeds on the same 780-image holdout. The pooled baseline is the same for all four partition rows within each seed; repeating it in the table makes the paired comparison explicit. The larger cap's pooled mean exceeded the earlier 60-image-cap mean (37.48% accuracy, 0.3452 macro-F1), while the federated means remained substantially lower under the tested partitions. Because the cap changes the amount of training data and the number of minibatches per epoch, this comparison is descriptive evidence across two declared budgets, not an isolated causal estimate of the effect of one additional image count. Three seeds and one fixed, class-balanced holdout remain limited evidence; neither matrix supports claims about field images, independent farms, or deployment quality.

The complete replicate table, per-farm and per-class results, manifests, checkpoints, logs, and SVG figures are in [`results/repeated-seed-100train/`](results/repeated-seed-100train/). The matched pooled baseline is documented in [`results/repeated-seed-100train/centralized-baseline/REPORT.md`](results/repeated-seed-100train/centralized-baseline/REPORT.md). The dashboard discovers these as a separate historical 100-image-per-class matrix. The farmer-app package remains the separately predeclared checkpoint from `results/repeated-seed/centralized-baseline/`; it was not silently replaced based on the newer test results.

### 1D. Single-seed expanded-budget pilot: 150 images per class

I then checked whether the local inventory could support a larger training cap without shrinking the validation or test holdout. I prepared 150 training, 20 validation, and 20 test images for each of the 39 classes (5,850 / 780 / 780 images). Exact-hash duplicate groups remain confined to one split. Centralized, FedAvg, and FedProx used identical manifests; the federated run used 20 rounds, one local epoch per farm per round, and FedProx `mu=0.01`. This run used one training seed (`20261111`) and the non-IID `dirichlet_alpha_0.5` partition.

| Method | Test accuracy | Test macro-F1 | Test examples |
|---|---:|---:|---:|
| Centralized pooled | 44.10% | 0.4224 | 780 |
| FedAvg | 16.28% | 0.1037 | 780 |
| FedProx, `mu=0.01` | 10.26% | 0.0573 | 780 |

This is a feasibility and training-budget pilot, not another estimate of the 100-image matrix. It has one seed and one partition, so it has no meaningful across-seed spread and cannot isolate the effect of the larger cap from the changed partition/training seed. On this one run, the pooled model scored higher than both federated models; this does not establish a general advantage. The low federated scores also make clear that the 150-image run is not evidence of usable field diagnosis. Artifacts, exact configurations, duplicate-safe manifests, checkpoints, and logs are in [`results/expanded-budget-pilot-150train/`](results/expanded-budget-pilot-150train/); the reproducible entry point is [`run_expanded_budget_pilot.py`](experiments/run_expanded_budget_pilot.py). The dashboard displays it as a one-seed historical pilot, separate from the replicated matrices.

### 1E. Repeated 150-image comparison under stronger label skew

To check whether the single-seed pilot was reproducible, I ran three paired seeds (`20261108`, `20261109`, and `20261110`) for the Dirichlet `alpha=0.5` partition. Each run used 150 training, 20 validation, and 20 test images per class across 39 classes; the fixed split seed and 780-image class-balanced test set match the 100-image matrix. Every seed trained FedAvg and FedProx for 20 rounds, then a pooled CNN for 20 epochs on the same manifests. This is a focused three-seed extension for one non-IID regime, not the complete four-partition 150-image matrix.

| Method | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Pooled centralized | 51.54% +/- 2.20% | 0.4955 +/- 0.0257 |
| FedAvg | 14.91% +/- 3.23% | 0.0912 +/- 0.0307 |
| FedProx (`mu=0.01`) | 15.85% +/- 4.08% | 0.1021 +/- 0.0415 |

Values are means +/- population standard deviations across three seeds on the same fixed holdout. FedProx exceeded FedAvg by 0.94 percentage points in accuracy and 0.0109 macro-F1 on average, but the paired accuracy difference changed sign in one of the three seeds. The small number of seeds and one held-out split do not support a universal method ranking. The pooled score is substantially higher for this setup; that does not establish field performance or the suitability of the app model. Compared with the 100-image `alpha=0.5` results, both federated means are higher in this run, but the larger cap changes the training set and per-round minibatch work, so this is a descriptive budget comparison rather than a causal estimate of the effect of adding 50 examples.

The full configs, duplicate-safe manifests and hashes, 20-round checkpoints, per-seed results, per-class recall, partition diagnostics, SVG figures, and pooled baselines are in [`results/expanded-budget-150-alpha05/`](results/expanded-budget-150-alpha05/). `replicate-summary.md` summarizes the federated pairs; [`centralized-baseline-final/REPORT.md`](results/expanded-budget-150-alpha05/centralized-baseline-final/REPORT.md) contains the matched pooled comparison. The dashboard reads this as a separate historical three-seed matrix. The full four-partition 150-image matrix was not run because of the CPU cost; an incomplete attempt is explicitly excluded in [`results/expanded-budget-150matrix/ABORTED.md`](results/expanded-budget-150matrix/ABORTED.md).

### 1F. External PlantDoc test-set transfer check

I evaluated the three pooled 150-image checkpoints on PlantDoc's official test folder, an external set of internet-sourced natural-background images. The dataset repository declares CC BY 4.0. The downloader pins commit `5467f6012d78d1c446145d5f582da6096f852ae8`, downloads 236 test images across 27 mapped labels, and verifies each downloaded file against its Git blob hash. I did not fine-tune or select thresholds on these external images.

| Metric | Mean +/- population SD over three checkpoints |
|---|---:|
| Top-1 accuracy | 4.10% +/- 0.20% |
| Macro-F1, 27 mapped labels | 0.0272 +/- 0.0005 |
| Macro recall | 0.0368 +/- 0.0014 |
| ECE, 15 bins | 0.5934 +/- 0.0091 |

The low transfer scores and high calibration error show the current models do not generalize to this external benchmark. PlantDoc is not an image collection made by our team, is not an Ecuadorian farm sample, and has small class counts (4--12). Full per-seed/per-class values, class mapping, source commit, license attribution, and hash manifest are documented under [`results/external-validation/plantdoc/`](results/external-validation/plantdoc/) and [`external_validation/README.md`](external_validation/README.md). These results must not be described as field validation or diagnostic utility.

## 2. Local dataset audit

The local `dataset/` directory contains **61,486 image files in 39 class folders**: 61,484 `.JPG`, one `.jpeg`, and one `.png`. The 39 labels consist of the usual 38 PlantVillage disease/healthy labels plus `Background_without_leaves`. The TensorFlow Datasets catalog describes a standardized PlantVillage release with 54,303 images in 38 categories and says that its build excludes the background class; my local inventory therefore does not match that standardized release. I report the observed local inventory and do not claim an exact dataset version or license until the original download source is identified. [TensorFlow Datasets: PlantVillage](https://www.tensorflow.org/datasets/catalog/plant_village)

The original audit opened only a sample from each class. I later ran a full decode and SHA-256 audit of all 61,486 files: every image was readable, no corrupt files were found, and 190 exact-duplicate groups containing 402 files were detected. None of those groups crosses class labels. The complete inventory is [`results/dataset_audit_full.json`](results/dataset_audit_full.json); the earlier sampled inventory remains [`results/dataset_audit.json`](results/dataset_audit.json).

## 3. Reproducible split and client partitions

I used split seed `20261107`, a stratified 80/10/10 split, and a bounded pilot sample of 60 training, 20 validation, and 20 test images per class. This yields 2,340 training, 780 validation, and 780 test images. The pilot is intentionally class-balanced; it does not preserve the original folder-count imbalance. Validation and test images are split before farm partitioning, and the generated manifests are checked for path overlap. The split seed and partition seed are now distinct: a replicate can hold train/validation/test files fixed while changing the farm allocation and training seed.

| Training partition | Farm 1 | Farm 2 | Farm 3 | Definition |
|---|---:|---:|---:|---|
| IID | 780 | 780 | 780 | Uniform allocation within each class. |
| Dirichlet, `a=1.0` | 841 | 791 | 708 | Per-class client proportions sampled from `Dir(1.0)`. |
| Dirichlet, `a=0.5` | 855 | 813 | 672 | Per-class client proportions sampled from `Dir(0.5)`. |
| Dominant-farm `85/7.5/7.5` | 793 | 780 | 767 | For each class, one farm receives 85% and each other farm receives 7.5%; the dominant farm rotates by class. This is not a fully disjoint split. |

These are controlled label-skew partitions, not measured farm distributions. A farm keeps the same training indices for all rounds of a run. To repeat an experiment, I keep the split seed fixed and change both the partition and training seed. FedAvg and FedProx share the manifests within each replicate. I verified this with the local dataset: two partition seeds produced identical train/validation/test files but different alpha=0.5 farm assignments (sample counts 368/419/383 versus 414/407/349). This is a data-generation check only, not a multi-seed model result. The full hash audit then identified four exact-duplicate groups crossing train/validation/test in the earlier capped pilot manifests. That finding motivated the duplicate-safe manifests used in the final experiments. I updated the split generator to assign each exact-hash duplicate group wholly to one split before applying per-class caps, and added a unit test for this rule. The new manifests report zero cross-split duplicate groups. The hierarchical aggregation mode groups farms 1 and 2 at a North gateway and farm 3 at a South gateway before global aggregation. With sample-count weights, this two-stage average should equal the flat weighted average; a unit test checks that invariant.

## 4. Model and measurements

All methods use the same small three-stage CNN, 48×48 RGB inputs, the same global initialization, cross-entropy objective, and the same held-out validation/test manifests. I report accuracy, macro-F1, per-class recall, loss, per-farm test metrics, and validation accuracy by federated round. FedAvg uses sample-count-weighted model averaging. FedProx adds `(µ/2)||w-w_global||²` during each local training step. The run configuration declares `µ=0.01`; optimizer, seed, local epoch budget, and image cap are recorded in the JSON results.

### Paired repeated-seed comparison

I completed a resumable paired matrix with three training/partition seeds across IID, Dirichlet `alpha=1.0`, Dirichlet `alpha=0.5`, and dominant-farm `85/7.5/7.5`. Every replicate compares FedAvg with FedProx at `mu=0.01` for 20 rounds. All methods in a replicate use the same global initialization and farm assignment. The duplicate-safe train/validation/test split is fixed across seeds (2,340/780/780 images; 60/20/20 per class), so the reported variation is conditional on this one held-out set. This matrix covers 12 partition/seed replicates and 24 trained models; it does not cover the other FedProx `mu` values.

| Partition | FedAvg accuracy | FedProx accuracy | FedAvg macro-F1 | FedProx macro-F1 | FedAvg `S_delta_accuracy` | FedProx `S_delta_accuracy` |
|---|---:|---:|---:|---:|---:|---:|
| IID | 20.60% +/- 1.78% | 18.46% +/- 3.83% | 0.1580 +/- 0.0138 | 0.1370 +/- 0.0315 | 0.01595 +/- 0.00148 | 0.01489 +/- 0.00461 |
| Dirichlet `alpha=1.0` | 8.85% +/- 1.83% | 7.39% +/- 1.78% | 0.0408 +/- 0.0149 | 0.0276 +/- 0.0157 | 0.01248 +/- 0.00218 | 0.01263 +/- 0.00410 |
| Dirichlet `alpha=0.5` | 5.77% +/- 3.12% | 4.79% +/- 1.37% | 0.0225 +/- 0.0220 | 0.0129 +/- 0.0107 | 0.00810 +/- 0.00318 | 0.00897 +/- 0.00361 |
| Dominant-farm `85/7.5/7.5` | 5.00% +/- 1.00% | 3.76% +/- 0.79% | 0.0217 +/- 0.0074 | 0.0111 +/- 0.0060 | 0.00989 +/- 0.00198 | 0.00700 +/- 0.00203 |

Entries are mean +/- population standard deviation across three seeds. The paired FedProx-minus-FedAvg accuracy differences were -2.14, -1.45, -0.98, and -1.24 percentage points for IID, `alpha=1.0`, `alpha=0.5`, and dominant-farm, respectively; paired differences are also in the machine-readable summary. In this configuration FedAvg had higher mean accuracy and macro-F1 in all four partitions, but three seeds on one fixed capped split are not enough to establish general superiority. `S_delta_accuracy` is the population standard deviation of consecutive validation-accuracy changes; it measures round-to-round variation and is not a general convergence or robustness guarantee.

I checked that the generated partitions actually differ in label composition. Mean pairwise Jensen–Shannon divergence across the three seeds was 0.0000 bits for IID, 0.2484 bits for Dirichlet `alpha=1.0`, 0.4447 bits for `alpha=0.5`, and 0.5509 bits for dominant-farm. Mean normalized client-label entropy was 1.0000, 0.9342, 0.8798, and 0.8436, respectively. This is a partition-generation check, not a measurement of real farms. Per-seed runs, per-farm slices, all 39 class recalls, and both SVG figures are under [`results/repeated-seed/`](results/repeated-seed/); the generator scripts are [`run_replicates.py`](experiments/run_replicates.py), [`summarize_replicates.py`](analysis/summarize_replicates.py), and [`plot_replicate_summary.py`](analysis/plot_replicate_summary.py).

The earlier 20-round IID and Dirichlet alpha=0.5 comparison was single-seed. The repeated-seed results above now show that, at `mu=0.01`, FedAvg had higher mean test accuracy and macro-F1 in all four evaluated partitions, while the stability metric did not show a uniform method advantage. These results remain conditional on the fixed capped split. The four-value `mu` sensitivity work is incomplete: a reduced 20-configuration, three-round pilot exists, and the separate 48-replicate, 20-round matrix stopped after four replicates. Neither is sufficient for a comparative claim; further training is still needed.

### Centralized and hierarchical topology smoke

I also ran `centralized`, `fedavg`, `hierarchical`, and `fedprox` from the same 468-image training manifest for three rounds, using 12 train and 5 validation/test images per class. The hierarchical simulation first aggregates Farms 1 and 2 at a North gateway and Farm 3 at a South gateway, then combines the regional updates at the coordinator. All four methods produced 2.56% accuracy on the 195-image test set, so this small run checks execution and saved metrics rather than model quality. A unit test separately confirms that this sample-weighted two-stage aggregation matches flat FedAvg when all farms participate. The JSON result and configuration are [`results/topology-validation/experiment_results.json`](results/topology-validation/experiment_results.json) and [`config-topology-validation.json`](configs/config-topology-validation.json). This topology is simulated in one process; only the flat worker path was exercised through RabbitMQ in separate processes.

### Project evidence for communication and aggregation

The local hierarchical test records CNN states combined at two simulated regions. The [configuration](configs/config-topology-validation.json) and [saved results](results/topology-validation/experiment_results.json) document the regional and final reductions. The [aggregation implementation](learning/aggregation.py) weights each region by the total sample count it represents. This yields the same weighted mean as aggregating the same farms directly, up to floating-point rounding.

Independent worker processes exchange CNN weights in the [RabbitMQ validations](results/rabbitmq-worker-validation/rabbitmq/) and the [fixed and rotating HTTP matrix](results/architecture-matrix-20261121/REPORT.md). The HTTP [run index](results/architecture-matrix-20261121/runs.csv) links each pair to its configuration, result JSONs, and timing evidence. The [paired dropout report](results/dropout-comparison-20261121/REPORT.md) records the last model version preserved after Farm 3 failed in the second round.

## 5. RabbitMQ model-update test

I ran five actual FedAvg rounds through the local RabbitMQ broker with `farm-3` omitted and minimum quorum set to two. Farms 1 and 2 each trained locally on their own partition; their model state dictionaries were compressed into NumPy NPZ payloads without Python pickle. The coordinator accepted their updates and continued with a partial quorum in every round.

| Round | Responders | Samples represented | Status | Round time |
|---:|---|---:|---|---:|
| 1 | Farms 1, 2 | 1,668 | Partial quorum | 12.29 s |
| 2 | Farms 1, 2 | 1,668 | Partial quorum | 4.36 s |
| 3 | Farms 1, 2 | 1,668 | Partial quorum | 3.95 s |
| 4 | Farms 1, 2 | 1,668 | Partial quorum | 3.99 s |
| 5 | Farms 1, 2 | 1,668 | Partial quorum | 3.94 s |

The coordinator recorded 1,578,788 bytes of serialized fit instructions and accepted results over five rounds. These figures exclude AMQP framing and retransmissions. Timing includes local training and the local broker path on one workstation; the first round includes cold-start overhead. It is not a WAN or broker-throughput benchmark. The test-set accuracy after these five partial rounds was 2.56%; successful message handling must not be mistaken for a useful trained classifier. The saved run is [`results/rabbitmq/fedavg-dirichlet_alpha_0.5-2591d20963dc.json`](results/rabbitmq/fedavg-dirichlet_alpha_0.5-2591d20963dc.json), and worker logs are in [`results/rabbitmq/logs/`](results/rabbitmq/logs/).

I then tested the final versioned message envelope. A one-round complete-quorum run accepted all three farms (2,340 represented samples), completed in 7.29 seconds, and transferred 473,643 serialized payload bytes. Its test accuracy was 2.56%, again showing that round completion is separate from useful classification. In a second run I omitted Farm 3, required quorum 3, and set a five-second deadline. The coordinator received two updates and aborted with `quorum 3 not met; received 2`; it did not aggregate or advance the model. The expected abort is recorded in [`results/rabbitmq/no-quorum-test.txt`](results/rabbitmq/no-quorum-test.txt). Both tests ran on the same local broker and workstation.

### Process-isolated farm training validation

On 7 November 2026, I started three independent worker processes and a RabbitMQ broker in Docker on the same workstation. Each worker read only its own fixed Dirichlet `alpha=0.5` training indices and trained locally. The sample counts were 129, 182, and 157 (468 total). This capped validation used 12 training images per class and 5 validation/test images per class, giving 195 held-out test images. I ran three rounds of FedAvg, three rounds of FedProx (`mu=0.01`), and a separate FedAvg dropout run with Farm 3 omitted and quorum 2.

| RabbitMQ run | Participants per round | Result | Serialized payload | Mean round time | Result file |
|---|---|---|---:|---:|---|
| FedAvg, full participation | Farms 1, 2, 3; 468 samples | 3/3 complete rounds | 1,421,925 bytes | 1.42 s | `fedavg-dirichlet_alpha_0.5-bbd7ebcea70c.json` |
| FedProx, `mu=0.01` | Farms 1, 2, 3; 468 samples | 3/3 complete rounds | 1,421,819 bytes | 0.73 s | `fedprox-dirichlet_alpha_0.5-b7179a79c268.json` |
| FedAvg, Farm 3 omitted | Farms 1, 2; 311 samples | 3/3 partial-quorum rounds | 947,716 bytes | 0.56 s | `fedavg-dirichlet_alpha_0.5-0893f916a62e.json` |

All three runs scored 5/195 test images (2.56% accuracy, 0.00128 macro-F1), equal to the 1/39 chance baseline at this training cap. This demonstrates local worker training, parameter transport, aggregation, and partial-quorum behavior through separate processes. It does not establish useful classification performance or a speed advantage. Round times are local-host observations, not network benchmarks. Payload counts include serialized fit instructions and accepted updates but exclude AMQP framing and retransmissions. The JSON results, farm/global checkpoints, and worker logs are under [`results/rabbitmq-worker-validation/`](results/rabbitmq-worker-validation/); the run configuration is [`config-worker-validation.json`](configs/config-worker-validation.json).

### Live dashboard integration smoke

To validate the live-monitoring path, I started the RabbitMQ broker in Docker, three independent farm-worker processes, the coordinator, and the local dashboard. The two-round smoke used the duplicate-safe `alpha=0.5` manifests and quorum 3. Both rounds received all three farm updates (855, 813, and 672 training examples; 2,340 total represented samples). The recorded round times were 9.32 s and 5.18 s on this workstation; the serialized payload total was 948,914 bytes. The two-round model scored 9/780 test examples (1.15% accuracy, macro-F1 0.00110), which is too little training to evaluate model quality. This run verifies transport, coordinator aggregation, per-process/RabbitMQ status events, dashboard polling, and persistence of the final result—not model performance or farm-network reliability. Its output is [`results/rabbitmq/live_runs/fedavg-dirichlet_alpha_0.5-d9adcfd8ded0.json`](results/rabbitmq/live_runs/fedavg-dirichlet_alpha_0.5-d9adcfd8ded0.json).

During setup, I found that durable farm queues can retain commands after an interrupted coordinator. The coordinator now purges pending commands at the start of each run, preventing workers from training on stale model versions. This handles queued-message cleanup; it does not recover coordinator state or provide failover.

## 6. Verification and current limits

The final suite passed 79 federated tests, including checks for reports when a worker fails before any model is committed. They cover metric definitions, deterministic and disjoint splits, duplicate isolation, partition preservation, fixed holdouts with changing farm assignments, architecture selection, checkpoints, weighted/equal-client aggregation, safe model-state serialization, round-stability metrics, live-status behavior, HTTP worker endpoints, rotating-leader/version rules, comparison validation, and the extended architecture-diagnostics summary. Current architecture-run logs are in [`results/architecture-comparison/logs/`](results/architecture-comparison/logs/). RabbitMQ complete-quorum, partial-quorum, expected quorum-abort, and worker status-relay scenarios are also recorded.

### Direct HTTP CNN transport smoke

I added a direct HTTP path for serialized CNN model states. Three independent local worker processes load their own farm partition, receive a versioned fit instruction and serialized global tensors, train locally, and return serialized updated tensors. A fixed coordinator validates each response and sample count, aggregates only after all three replies arrive, evaluates the new global state, and saves checkpoints and JSON metrics. The two-round smoke completed with all farms in both rounds; it transmitted 948,599 HTTP entity-body bytes across FitIns/FitRes messages and took 4.11 seconds including local training and request wait. On the 195-image test subset, accuracy was 2.56% and macro-F1 0.0013. These low values reflect a two-round smoke on a tiny class-capped subset and are not evidence of useful diagnosis. The run verifies serialization, worker-local training, direct HTTP transport, fixed-coordinator aggregation, and artifact persistence on one workstation. It does not measure WAN behavior, TLS/authentication, physical farm deployment, quorum, or coordinator failover. Full results and process logs are in [`results/http-validation/REPORT.md`](results/http-validation/REPORT.md).

Remaining before stronger final conclusions:

1. Expand beyond the current 150-image focused comparison. The 61,486-image inventory is audited, but repeated-seed model runs remain class-capped; only the `alpha=0.5` partition has a replicated 150-image comparison.
2. Repeat model-quality evaluation on an independently sourced or field-relevant holdout after dataset provenance and licensing are confirmed.
3. Repeat worker-dropout schedules and evaluate recovery separately. The current paired test already compares fixed and rotating paths on one workstation; it measures abort/commit behavior, not multi-host networking.
4. Record the exact dataset source/version and license. The full local integrity/hash audit is complete, but hashes alone do not establish provenance.
5. Rotating-HTTP live heartbeats remain optional. The dashboard already separates saved training/architecture summaries from current RabbitMQ process heartbeats. The farm-local inference app is implemented as a loopback research prototype; field/device validation and model selection remain future work.

### Semi-decentralized rotating-aggregator comparison

I implemented a direct-HTTP peer protocol in which each farm process can become the temporary aggregator for one round. The roster order is fixed, and the leader is `farms[(round - 1) mod K]`. Each leader trains on its own partition while requesting parallel local training from the other farms, validates all update metadata and tensor shapes, aggregates with the selected parameter rule, evaluates the validation set, and sends an idempotent version/digest commit to every farm. It then hands the new model and next round directly to the next selected leader. The launcher initializes round 1 and collects the final artifact; it does not select or drive subsequent rounds. This remains a synchronous all-farm protocol with no consensus, failover, re-election, or rollback after a partial commit.

I compared this route with the fixed HTTP coordinator using the same seed (`20261118`), fixed split (`20261107`), `dirichlet_alpha_0.5` farm partition, `leaf_cnn`, FedAvg, sample-weighted aggregation, one local epoch, and three rounds. All three farms became leader once, both runs evaluated the same 156 test images, and their final tensor states were exactly equal (maximum absolute difference 0). Accuracy was 2.56% and macro-F1 0.00128 in both runs, which is at the 1/39 chance level for this tiny smoke and cannot support a diagnostic-quality claim. In this recorded run, elapsed time was 4.47 s for the fixed coordinator and 5.68 s for rotation. The measured entity-body counts were 1,423,201 bytes for fixed HTTP and 1,118,794 bytes for rotating peer messages. The rotating count excludes launcher bootstrap, event collection, and final model retrieval; both counts exclude HTTP headers/TCP framing. These are accounting-boundary measurements on one workstation, not proof of lower total network cost or WAN performance. The round-robin path adds a direct leader-handoff request between rounds; these one-run timings are not a robust latency comparison.

The exact comparison, CSV, both run JSON files, model states, worker logs, and checkpoints are under [`results/architecture-comparison/`](results/architecture-comparison/). Reproduce with `python -m federated.experiments.run_architecture_comparison --timeout 180` from the repository root.

The implementation supports all four partition regimes, configurable training, the FedProx mu sweep, and the RabbitMQ worker path. The reduced three-round 20-configuration matrix is a smoke test; the separate 20-round mu matrix is incomplete at four of 48 planned replicates. The three-seed pooled/FedAvg/FedProx matrices at 60 and 100 training images per class are the current model-quality evidence, but both remain class-capped and conditional on one holdout. These findings are preliminary and are not field-model validation.

## 7. Checkpointing, architecture selection, and dashboard

I added a checkpoint format that stores model tensors together with architecture name, round number, farm identifier when local, and run configuration. Each run receives a unique ID, and the centralized/federated runners retain a global checkpoint after each round and a final checkpoint under that ID. Each simulated farm also keeps its local model and Adam optimizer state by farm and algorithm, allowing subsequent rounds in the same run to preserve local optimizer state. One per-round `.ckpt` is used as both history and latest state to avoid duplicate writes. The RabbitMQ worker saves its local model and Adam optimizer state after a round and exposes it as the latest resumable state; the coordinator saves the accepted global model at every committed round. New runs use new checkpoint folders so a restarted experiment cannot accidentally mix old weights or optimizer state into its first round. Full interrupted-run recovery is not yet implemented. Existing `.pt` final-weight files remain available for loading weights only.

The current selectable architectures are `leaf_cnn` and `leaf_cnn_wide`. Farms may choose between them for separate experiments, but all participants in one FedAvg/FedProx run must use the same architecture and class ordering. Standard weighted parameter averaging requires matching tensor names and shapes. Supporting different architectures in one federation would require a different aggregation design, such as a shared subnetwork or distillation, and is outside this implementation.

The HTML/CSS/JavaScript dashboard is served by `dashboard_server.py`. The `/api/live` endpoint reads worker and coordinator heartbeats. The `/api/data` endpoint serves saved metrics, partition manifests, logs, and checkpoint inventories. The [live dashboard guide](LIVE_DASHBOARD.md) covers setup for the broker, dashboard, farms, and coordinator. The [English dashboard screenshot](../PDFs/Informes/informe_final/evidence/dashboard-captures/dashboard-final-en.png) shows a completed Wi-Fi run.

The farmer-facing app is a separate local-inference prototype, not part of the coordinator dashboard. It loads a versioned pooled model package, handles uploaded photos in memory, and retains neither photos nor prediction history. Its current test metrics (41.03% accuracy, 0.3763 macro-F1) are too low and insufficiently validated for agricultural decisions. The package uses temperature scaling fitted on validation data only; release boundaries are documented in [`FARM_APP_PLAN.md`](FARM_APP_PLAN.md).

## 8. Reference project and next experiments

The project at `C:/Users/User/Desktop/8vo/Aprendizaje/grupal` was reviewed as a separate reference. I used only general ideas such as stable client identity, round-boundary reconnection, strict protocol validation, and the difference between model-weight exchange and probability-based distillation. Its shared Fernet key and code are not copied into this project.

The 60- and 100-image four-partition matrices are complete; the focused 150-image `alpha=0.5` matrix is complete for three seeds. Extending all 150-image partitions at 20 rounds was measured as several hours on the available CPU and left an explicitly excluded incomplete run. Each completed matrix saves configs, manifests, logs, checkpoints, per-seed and across-seed metrics, per-farm/per-class diagnostics, and figures. The full 150-image four-partition matrix, complete `mu` grid, uncapped model training, locally collected field data, target-device deployment, real multi-host network, and repeated timing/dropout measurements remain future work.

### Paired aggregation-rule matrix

I added sample-weighted and equal-client model-state averaging as separate coordinator rules. FedAvg/FedProx remain local training methods; FedProx is not an aggregation strategy. I compared the two rules across IID, Dirichlet `alpha=1.0`, Dirichlet `alpha=0.5`, and dominant-farm partitions. The three seeds (`20261108`, `20261109`, `20261110`) share the fixed duplicate-safe split seed `20261107`; every regenerated farm index list was checked against its existing weighted FedAvg baseline before accepting the equal-client result. Each paired run used the same CNN, 20 rounds, and one local epoch per round.

| Partition | Sample-weighted accuracy | Equal-client accuracy | Equal-client minus weighted accuracy | Sample-weighted macro-F1 | Equal-client macro-F1 |
|---|---:|---:|---:|---:|---:|
| IID | 20.60% +/- 2.18% | 20.60% +/- 2.18% | 0.00% +/- 0.00% | 0.1580 +/- 0.0168 | 0.1580 +/- 0.0168 |
| Dirichlet `alpha=1.0` | 8.85% +/- 2.24% | 8.42% +/- 2.74% | -0.43% +/- 0.58% | 0.0408 +/- 0.0183 | 0.0407 +/- 0.0208 |
| Dirichlet `alpha=0.5` | 5.77% +/- 3.82% | 6.54% +/- 2.94% | +0.77% +/- 0.90% | 0.0225 +/- 0.0269 | 0.0298 +/- 0.0187 |
| Dominant farm | 5.00% +/- 1.22% | 5.60% +/- 1.99% | +0.60% +/- 2.15% | 0.0217 +/- 0.0090 | 0.0218 +/- 0.0146 |

Values are means +/- sample standard deviations over three seeds, conditional on the single fixed test split. The rules match exactly on IID because each farm has the same sample count. Under the non-IID conditions, neither rule wins consistently across all settings; differences are small relative to across-seed spread in several metrics. The capped 39-class model remains low-accuracy and these are not field-diagnostic results. Full JSON, per-seed CSV, manifests, configs, logs, checkpoints, report, and SVG chart are in [`results/aggregation-matrix/`](results/aggregation-matrix/); the standalone centralized/FedAvg pilot is in [`results/aggregation-comparison-alpha05/`](results/aggregation-comparison-alpha05/).

### Matched fixed-versus-rotating HTTP architecture matrix

After the three-round protocol smoke, I expanded the architecture comparison to three seeds and three farm partitions. Each pair used the same initial seed, farm assignment, model, local training budget, and evaluation data for the fixed HTTP coordinator and the round-robin farm aggregator. The image split seed stayed fixed at `20261107`; partition/model seeds were `20261118` through `20261120`. Each run used four communication rounds, two local epochs, up to 25 training images per class, eight validation and eight test images per class, and the 39-class `leaf_cnn`. Each test set contained 312 examples. All three farm workers ran as separate localhost processes on the same computer.

| Farm partition | Mean pairwise label JSD (bits) | Mean normalized label entropy | Fixed accuracy (mean +/- population SD) | Fixed macro-F1 (mean +/- population SD) | Fixed/rotating weights identical |
|---|---:|---:|---:|---:|---:|
| IID | 0.0000 | 1.0000 | 4.59% +/- 1.70% | 0.0078 +/- 0.0047 | 3/3 |
| Dirichlet `alpha=1.0` | 0.2540 | 0.9344 | 3.63% +/- 0.54% | 0.0080 +/- 0.0039 | 3/3 |
| Dirichlet `alpha=0.5` | 0.4571 | 0.8766 | 3.31% +/- 0.66% | 0.0038 +/- 0.0025 | 3/3 |

Every paired run produced the same final model tensors, accuracy, and macro-F1 in both architectures. This is evidence that the two paths implement the same declared synchronous weighted FedAvg update under the tested conditions; it is not evidence that rotating aggregation improves model quality. The low accuracies, only four rounds, class-capped local subset, and single fixed test split make these preliminary software/system results, not diagnostic-performance claims. Timing is stored per run but not treated as a robust architecture-speed comparison. HTTP byte counts exclude transport headers/TCP framing, and the rotating accounting separately excludes bootstrap and final artifact retrieval.

I also derived round-stability, per-farm held-out metrics, and per-class recall from all nine saved pairs without retraining. The fixed and rotating paths have identical final states, so their validation curves and class recall are also identical within each pair. `S_delta_accuracy` is the population SD of consecutive validation-accuracy changes; its three-seed means are 0.01060 (IID), 0.00700 (`alpha=1.0`), and 0.00138 (`alpha=0.5`). These values describe this short four-round schedule and do not establish that lower variation means better convergence. The per-farm test subsets are simulated using training-partition proportions over the shared 312-image holdout, not independent farm datasets. Each class has eight test images per seed, so per-class recall is coarse. Tables and all values are in [`results/architecture-matrix-20261121/REPORT.md`](results/architecture-matrix-20261121/REPORT.md), with machine-readable records in [`extended-diagnostics.json`](results/architecture-matrix-20261121/extended-diagnostics.json) and [`per-class-recall.csv`](results/architecture-matrix-20261121/per-class-recall.csv).

### Peer-to-peer ring gossip simulation

I added an optional peer-ring prototype after completing the fixed and rotating architecture tracks. Each of the three farm models trains on its own IID partition, then sends its current state to the next farm in a directed ring. A farm synchronously mixes its own trained weights and the predecessor's received weights at 0.5/0.5; the mixing rule is doubly stochastic and the update loop has no global aggregation server. The implementation uses the same IID seed, fixed split, CNN, four-round budget, and two local epochs as one saved architecture-matrix comparison pair.

The one-run simulation completed four rounds and 12 directed in-memory state transfers. The mean accuracy across the three farm models on the common 312-image test set was 3.42%, with mean macro-F1 0.0140. The raw tensor payload estimate was 1,001,808 bytes, excluding message framing, and mean final neighbor-edge RMS state disagreement was 0.001663. This is protocol/mechanics evidence only: it executes in one Python process, uses no sockets or broker, assumes all nodes are present and on the same round, and has no dropout recovery. The mean of three local-model scores is not directly comparable to the single global-model score in fixed or rotating FedAvg. Results, messages, per-round checkpoints, and the exact config are in [`results/gossip-ring-20261122/REPORT.md`](results/gossip-ring-20261122/REPORT.md).

The dashboard discovers the fixed/rotating HTTP runs, the ring-gossip simulation, and the 60-, 100-, and 150-image pooled/FedAvg/FedProx summaries; it also shows external PlantDoc accuracy, macro-F1, and calibration as a separate benchmark panel. It labels saved records as historical, displays each HTTP round's aggregator and participants, exposes architecture stability diagnostics, and shows per-farm/per-class training metrics. The gossip record is explicitly labeled in-process simulation, and its tensor payload is not presented as network traffic. Simulated farm rows remain slices of a shared holdout, not independent farm tests. RabbitMQ process heartbeats remain distinct from saved results. The API smoke record for the expanded 150-image matrix is in `results/expanded-budget-150-alpha05/dashboard-api-smoke.json`; a PlantDoc API check is in `results/external-validation/plantdoc/dashboard-api-smoke.json`. API and static assets were checked; an interactive-browser visual review was not available. The current federated suite contains 76 tests.

### Planned worker-process dropout: fixed coordinator and rotating aggregator

I ran the same fail-stop schedule through both direct-HTTP CNN architectures. Farm 3 completed round 1, then returned the injected HTTP 503 and stopped when it received the Fit instruction for round 2. In each architecture the round barrier aborted round 2 before aggregation, and the last committed global model remained version 1. The fixed coordinator requires a response from every configured farm in this test; this is not a quorum experiment. The rotating system elected Farm 2 for round 2, but its all-farm fit barrier failed when Farm 3 stopped, so the current leader did not commit a new model or hand the round onward.

This paired result is a protocol test on separate loopback processes on one workstation. It shows the present abort behavior, not fault recovery, retry, leader re-election, consensus, coordinator failover, multi-host networking, or diagnostic quality. The class-capped smoke also reached only 2.56% validation accuracy in the completed first round, so the model should not be presented as a usable classifier. The command, exact JSON summaries, round-one checkpoints/events, and process logs are in [`results/dropout-comparison-20261121/REPORT.md`](results/dropout-comparison-20261121/REPORT.md).


