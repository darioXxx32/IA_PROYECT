# Extended training of the full LeafCNN

This comparison keeps the model, initialization seed, 5,850 training images, validation and test images, and skewed farm assignments from the three-method reference. The original budget was 20 pooled epochs or 20 rounds of one local epoch. The new budget is 96 epochs or rounds. Each federated client keeps its Adam state and updates all LeafCNN weights on its own data. The server combines the states using sample counts. FedProx uses the same proximal coefficient of 0.01.

Training scales pixels to −1 through 1, applies random horizontal flips and small brightness and contrast changes, and decays the learning rate from 0.003. The runner validates at step 1 and every four steps. It stops after six validation checks without a significant macro-F1 gain and keeps the best validation checkpoint. The comparison measures these training changes jointly.

## Completed results

| Method | Original accuracy | Extended accuracy | Extended macro-F1 | Classes with zero recall, original → extended |
|---|---:|---:|---:|---:|
| Pooled | 52.44% | 84.54% | 0.8437 | 0 → 0 |
| FedAvg | 15.63% | 69.19% | 0.6744 | 16 → 1 |
| FedProx | 13.22% | 70.19% | 0.6877 | 22 → 0 |

All three methods completed the 96-step budget. Validation selected step 92 in each case. The [comparison audit](comparison-audit.json) checks the shared manifests and independently scores the three selected checkpoints. It includes the validation trajectories and elapsed training time.

## Reproduction

Run the three commands from the project root in the existing CPU environment. The manifests and the preceding three-method reference live in [the prior reproduction](../reproduction-audit/replay-leafcnn/). The runner saves per-method logs, validation metrics, the best weights, and test results. Specify a different `--output` for a separate reproduction.

```powershell
$py = '.\venv\Scripts\python.exe'
& $py -u -m federated.experiments.run_leafcnn_extension --method pooled --rounds 96 --threads 4
& $py -u -m federated.experiments.run_leafcnn_extension --method fedavg --rounds 96 --threads 4
& $py -u -m federated.experiments.run_leafcnn_extension --method fedprox --rounds 96 --threads 4
```
