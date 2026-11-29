# Frozen DINOv2 comparison

This study compares a frozen DINOv2 ViT-S/14 encoder with the previous MobileNetV3-Small baseline on the same 19,500 training images, the same validation and test images, the same PlantDoc holdout, and the same three model seeds. The paired federated comparisons use the same skewed and class-quota assignments. The runner trains the pooled classifier, the weighted FedAvg and FedProx heads under both assignments, and a FedAvg equal-weight control under skew. This produces 18 final fits.

The encoder maps a 140 × 140 input to its 384-element class token concatenated with a 384-element mean patch vector. Only the head is fitted locally and averaged. The head candidates and proximal sweep are ranked by internal validation macro-F1. PlantDoc remains a separate evaluation set, with all 39 output labels eligible under the existing mapping. The comparison changes the encoder, input resolution, and possible learning trajectory jointly.

The runner pins the official source revision and the recorded weights checksum. It caches encoded features on disk. First extraction requires CPU time and downloads the official weights if they are absent. [DINOv2 paper](https://arxiv.org/abs/2304.07193) · [Official code revision](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)

## Completed results

The table reports means across three seeds. Both encoders had the same 2,496-image internal test and 236-image PlantDoc test. PlantDoc predictions could use any of the 39 training labels.

| Method | DINOv2 internal accuracy | MobileNetV3 PlantDoc accuracy | DINOv2 PlantDoc accuracy | DINOv2 PlantDoc macro-F1 |
|---|---:|---:|---:|---:|
| Pooled | 98.70% | 15.82% | 33.62% | 0.3456 |
| FedAvg, α=0.5 | 98.34% | 16.10% | 32.06% | 0.3244 |
| FedProx, α=0.5 | 98.36% | 15.11% | 33.47% | 0.3395 |
| FedAvg, class quota | 98.48% | 17.37% | 33.76% | 0.3385 |
| FedProx, class quota | 98.64% | 17.23% | 33.62% | 0.3368 |
| FedAvg, equal farm weights | 98.26% | 16.24% | 32.20% | 0.3245 |

The [run summary](summary.json) reports dispersion and identifies each run. The [individual run records](runs/) preserve the learning curves. The [checkpoint audit](checkpoint-audit.json) scores the selected heads again. The [paired comparison](../learning-improvements-20261129.json) verifies the same image hashes, manifests and labels for both encoders and gives the PlantDoc accuracy change for each seed.

## Reproduction

Install the [project dependencies](../../../README.md#run-after-cloning) and place the training collection in `dataset/` as described there. The PlantDoc downloader prepares the separate external test.

```powershell
$py = '.\venv\Scripts\python.exe'
$cfg = 'federated/configs/config-dinov2-study.json'
& $py -m federated.external_validation.download_plantdoc_test
& $py -m federated.data_prep.prepare_data --config $cfg
& $py -u -m federated.experiments.run_transfer_study --config $cfg
& $py -m federated.analysis.audit_transfer_study --study federated/results/dinov2-study-20261129 --output federated/results/dinov2-study-20261129/checkpoint-audit.json
& $py -m federated.analysis.summarize_training_improvements
```

The final command expects the completed [MobileNetV3 study](../transfer-study-20261129/) and the [three longer LeafCNN fits](../transfer-study-20261129/leafcnn-extension/).
