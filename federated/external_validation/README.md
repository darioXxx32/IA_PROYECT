# External image-set validation

This folder contains reproducible scripts for a cross-dataset check on the official PlantDoc classification test split. PlantDoc contains natural-background images collected from the internet and is a useful external in-the-wild benchmark, but it is **not** a set of photographs collected by this project from Ecuadorian farms.

The dataset repository states that PlantDoc is released under CC BY 4.0 and describes its labels and collection process. The downloader uses the paper's source revision, `5467f6012d78d1c446145d5f582da6096f852ae8`. It retrieves `test/` and records verified Git blob SHA-1 and SHA-256 values in a local manifest. Raw downloaded images are stored locally. Cite Singh et al. (2020) and preserve the attribution/license when redistributing data.

Run from the repository root in PowerShell:

```powershell
& .\venv\Scripts\python.exe federated\external_validation\download_plantdoc_test.py
& .\venv\Scripts\python.exe -m federated.external_validation.evaluate_plantdoc
```

The evaluator uses the official PlantDoc test folders, maps their 27 labels to the matching labels in the project's 39-class CNN, and applies the same RGB 48-by-48 bilinear preprocessing as the prototype app. It evaluates three 150-image pooled checkpoints. Reproduce those checkpoints first with the [pooled baseline instructions](../../README.md#experiment-entry-points), or use the [archived scores](../results/external-validation/plantdoc/). The evaluator saves aggregate results and per-class metrics in that same results directory.

This is a cross-dataset robustness check. It does not demonstrate local farm generalization, clinical/agronomic validity, or field readiness. Some categories have only a few test examples, so per-class metrics are coarse.
