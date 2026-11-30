# Expanded training and label-skew study

The primary question is how much unequal label shares across farms affect classification when all methods use the same pretrained visual representation. A second question asks whether giving every farm part of each class reduces that effect while holding the global training set fixed. A held-out PlantDoc test measures transfer to another image collection.

## Completed results

| Training path | Internal accuracy | Internal macro-F1 | PlantDoc accuracy |
| --- | ---: | ---: | ---: |
| Pooled | 96.67% | 0.9667 | 15.82% |
| FedAvg, α = 0.5 | 96.46% | 0.9644 | 16.10% |
| FedProx, α = 0.5 | 96.47% | 0.9645 | 15.11% |
| FedAvg, shared class quota | 96.55% | 0.9655 | 17.37% |
| FedProx, shared class quota | 96.63% | 0.9663 | 17.23% |

Each row averages three seeds. All 30 fits reached the patience criterion. The quota reduced mean pairwise JSD from 0.386 to 0.169 bits and brought the lowest farm coverage from 37 to 39 classes. Internal accuracy rose by 0.09 percentage points for FedAvg and 0.16 for FedProx with the quota. The difference between skewed FedAvg and FedProx is about 0.01 points.

### Common-test comparison

Both recipes use the same 2,496 test images and seed 20261130. The two federated methods use the Dirichlet α = 0.5 design within their own training pools.

| Method | LeafCNN, 150 images per class | Frozen encoder, 500 images per class |
| --- | ---: | ---: |
| Pooled | 52.44% | 96.59% |
| FedAvg | 15.63% | 96.39% |
| FedProx | 13.22% | 96.59% |

This single-seed recipe check uses the expanded study's holdout. Appendix A of the paper reports the historical pilot's original 780-image holdout and three seeds. Changes in image count, representation, optimization, and training schedule all contribute to the recipe difference.

[Full metrics](summary.json) · [Per-run records](runs/) · [Tuning selection](tuning/selection.json) · [Exact-image overlap audit](image-overlap-audit.json) · [Matched LeafCNN reference](reference-leafcnn/experiment_results.json)

## Protocol

The historical pilot and the 500-image Experiment 1 use the same federated round structure. Each participant starts from the global model, trains on its assigned rows, and contributes a state to the weighted average. The pilot fits the full LeafCNN using local RGB inputs. The expanded experiment trains the head of a frozen MobileNetV3-Small encoder. It fits a 118,311-parameter head with two local epochs per round. Each farm restarts AdamW every round and FedProx anchors the head to the round's starting parameters. Pooled training fits the same head with all selected training examples and keeps its AdamW state across epochs.

The expanded runner computes the features centrally for the simulation. The farm updates and averaging run in memory in one process. The HTTP and RabbitMQ results in the paper use LeafCNN and come from separate process-level experiments.

- **Fixed internal splits.** The study uses 19,500 training images, 2,496 for validation and 2,496 for test. Those are 500, 64 and 64 per class across 39 labels. The split seed is 20261129. The farm allocation seed is 20261130. Three final seeds change initialization and minibatch order.
- **Exact duplicate control.** The local audit groups byte-identical files. The preparer keeps the lexicographically first path per audited group and excludes the other 212 paths before splitting. The encoder records SHA-256 for each selected file. Before scoring, the runner checks for identical bytes across train, validation, test and PlantDoc. Resizing, recompression and multiple views of a leaf can produce different bytes. The collection lacks verified physical-leaf IDs.
- **Farm assignment.** IID approximates equal class fractions across three farms. Dirichlet generates three shares per class with α = 1 or 0.5. In the shared-core allocation, 70% of the realized α = 0.5 shares is combined with 30% uniform allocation. The same 19,500 examples are still assigned exactly once. Each farm is guaranteed roughly 50 of the 500 examples per class before the skewed share. Diagnostics report class coverage, client size and mean pairwise Jensen–Shannon divergence.
- **Common CNN.** MobileNetV3-Small with ImageNet V1 weights produces frozen 576-element feature vectors from 160 × 160 RGB inputs normalized with the ImageNet channel statistics. The supervised phase trains a classifier head. Each simulated worker's training call receives only its own feature slice.
- **Validation-only selection.** Four candidate head and optimizer settings are scored by the mean of pooled and skewed FedAvg validation macro-F1. All final methods share the selected head and optimizer settings. A validation sweep tests FedProx μ = 0.001, 0.01, 0.05 and 0.1. The final runs use separate seeds. Patience is 14 validation checks without a cumulative improvement greater than 0.0005 in macro-F1. The saved checkpoint has the highest validation macro-F1 observed, with loss used to resolve ties.
- **Budgets and metrics.** The pooled cap is 160 epochs. The federated cap is 80 rounds with two local epochs per round. The caps match nominal passes per image and stopping can shorten any run. Test images are read after checkpoint selection. We report internal and external accuracy and macro-F1, with separate per-class recall and history records.
- **Execution.** These expanded training experiments simulate clients in one Python process. The separate localhost and two-host protocol trials concern the earlier LeafCNN. The recorded training time includes checkpoint writes.

## Reproduction

Run from the repository root. The image directory is supplied locally. The existing downloader prepares the 236-image PlantDoc snapshot if it is absent. The recorded CPU environment uses Python 3.14, PyTorch 2.14.1 and torchvision 0.29.1.

```powershell
$py = '.\venv\Scripts\python.exe'
& $py -m pip install 'torch==2.14.1+cpu' 'torchvision==0.29.1+cpu' --index-url https://download.pytorch.org/whl/cpu
& $py -m federated.external_validation.download_plantdoc_test
& $py -m federated.data_prep.prepare_data --config federated/configs/config-transfer-study.json
& $py -u -m federated.experiments.run_transfer_study
```

The first run obtains ImageNet weights through `torchvision` and caches features. The runner now verifies the original file bytes when loading a cache. Use a separate output directory for a fresh reproduction. The one-seed LeafCNN reference checks both holdout manifests against the expanded study before comparing scores.

```powershell
$root = 'federated/results/transfer-study-20261129'
$config = 'federated/configs/config-transfer-reference-leafcnn.json'
& $py -m federated.data_prep.prepare_data --config $config
foreach ($file in 'validation.json', 'test.json') {
    $expanded = Get-FileHash "$root/data/$file"
    $reference = Get-FileHash "$root/reference-leafcnn/data/$file"
    if ($expanded.Hash -ne $reference.Hash) { throw "Holdout differs for $file" }
}
& $py -m federated.learning.run_experiment --config $config
```

The plan, tuning ledger, partition diagnostics, final summaries and per-run histories are saved here. Feature tensors and checkpoints can be regenerated locally.

## Audit of the federated procedure

The [original LeafCNN runner](../../learning/run_experiment.py) loads training rows from each farm's manifest indices and averages complete CNN states. The [expanded runner](../../experiments/run_transfer_study.py) initializes each local head from the current global weights at the start of a round. It uses the same [sample-weighted aggregation](../../learning/aggregation.py) in its main comparisons. The [encoder](../../learning/transfer.py) computes fixed image features using ImageNet channel normalization and evaluation-mode batch statistics.

- [Full fresh-replay audit](reproduction-audit/full-replay-audit.json) records exact matches across 120 tensors from the 30 reproduced checkpoints. It also independently scores the three same-holdout LeafCNN models and verifies their 40 federated round averages.
- [Checkpoint audit](reproduction-audit/checkpoint-audit.json) independently recalculates the selected validation, internal test and PlantDoc metrics and checks the 30 stopping decisions.
- [Pixel-overlap audit](reproduction-audit/decoded-pixel-overlap.json) checks native-size RGB arrays. It found one identical pair inside training and zero matches between different sets.
- [HTTP FedProx audit](reproduction-audit/http-fedprox-audit.json) verifies two separate-process rounds with fixed and rotating aggregation on LeafCNN. The maximum difference between final weight tensors was zero.
- [Historical evidence audit](reproduction-audit/historical-evidence-audit.json) verifies all 212 S1 hashes and traces the original paper's reported results to their saved records.

The replay configurations are [transfer](reproduction-audit/replay-transfer.json) and [LeafCNN](reproduction-audit/replay-leafcnn.json). For another fresh replay, change each configuration's `output_dir`, prepare its data with `federated.data_prep.prepare_data`, and run the corresponding driver from the repository root. The command below audits the saved replay:

```powershell
$py = '.\venv\Scripts\python.exe'
$replay = 'federated/results/transfer-study-20261129/reproduction-audit'
& $py -m federated.analysis.audit_transfer_study --replay "$replay/replay-transfer" --leafcnn "$replay/replay-leafcnn"
```

## Literature behind the choices

- Hsu et al. use parameterized non-IID image partitions. Karimireddy et al. describe how heterogeneous objectives cause local updates to drift. Here we report how much skew the selected partitions actually produced and evaluate a shared class quota as a sensitivity analysis. [McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html) · [Li et al., 2020](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html) · [Hsu et al., 2019](https://arxiv.org/abs/1909.06335) · [Karimireddy et al., 2020](https://proceedings.mlr.press/v119/karimireddy20a.html)
- Mohanty et al. distinguished controlled imagery from external-image performance and grouped same-leaf photographs where their dataset permitted it. We check exact file overlap and evaluate a separate external collection. The source collection's physical-leaf groups remain unavailable. [Mohanty et al., 2016](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full) · [Singh et al., 2020](https://arxiv.org/abs/1911.10317) · [Kapoor and Narayanan, 2023](https://arxiv.org/abs/2207.07048)
- MobileNetV3 supplies a CPU-oriented visual representation. Prechelt motivates validation-based stopping. The study retains each head configuration, the patience rule and checkpoint selection criteria. [Howard et al., 2019](https://arxiv.org/abs/1905.02244) · [Prechelt, 2012](https://link.springer.com/chapter/10.1007/978-3-642-35289-8_5)
