# External PlantDoc evaluation

- Source: https://github.com/pratikkayal/PlantDoc-Dataset at commit `5467f6012d78d1c446145d5f582da6096f852ae8`.
- License stated by dataset repository: CC BY 4.0 as stated by the dataset repository.
- Official test split: 236 images in 27 folders.
- This is an internet-sourced in-the-wild benchmark, not a field collection by this project.
- Metrics use a fixed folder-to-label map, 48x48 RGB bilinear preprocessing, and no fitting on test data.

| Model | Top-1 accuracy | Macro-F1 (27 labels) | Macro recall | ECE (15 bins) |
|---|---:|---:|---:|---:|
| seed-20261108 | 4.24% | 0.0269 | 0.0376 | 0.6019 |
| seed-20261109 | 3.81% | 0.0279 | 0.0349 | 0.5976 |
| seed-20261110 | 4.24% | 0.0269 | 0.0380 | 0.5808 |

Across-seed mean +/- population SD (three checkpoints evaluated on the same fixed external set):

- Top-1 accuracy: 4.10% +/- 0.20%.
- Macro-F1 over the 27 mapped classes: 0.0272 +/- 0.0005.
- Macro recall: 0.0368 +/- 0.0014.
- ECE with 15 bins: 0.5934 +/- 0.0091.

## Interpretation limits

This external test checks cross-dataset transfer from the project's controlled PlantVillage-style training data to internet-sourced natural-background images. Category mapping is based on published test-folder labels. Per-class supports are small and unbalanced; report the CSV and supports with any summary. This is not a substitute for independently sourced Ecuadorian farm images, qualified label review, or a device/network test. Do not use the model for crop treatment decisions.

Artifacts: `plantdoc-evaluation.json`, `per-class-metrics.csv`, and the downloaded manifest with per-file hashes.
