# Federated Crop Disease Classification

I developed this project at Yachay Tech University to study how leaf image classification changes when three simulated farms train on different label distributions. I compared a centralized CNN with FedAvg and FedProx. I also tested what happens when the aggregation role rotates or a farm fails to respond.

## Courses

Second semester of 2026 · Yachay Tech University

| Course | Code | Instructor | Project component |
|---|---|---|---|
| Machine Learning | ECMC-COM-1110 | Juan Pablo Astudillo León | Reproducible data partitions, CNN training, and comparisons of federated learning methods and aggregation weights. |
| Distributed Systems | ECMC1019 | Francisco Javier Hidrobo Torres | HTTP and RabbitMQ coordination, rotating aggregation, quorum and failure handling, and tests across Windows and Raspberry Pi. |
| Artificial Intelligence | ECMC1010 | Manuel Eugenio Morocho Cayamcela | Image classification, external evaluation on PlantDoc, and local inference with LeafLab. |

## Deliverables and results

The longer LeafCNN experiment keeps the full CNN, the original skewed allocation, and the same held-out test. Accuracy increased from 15.63% to 69.19% for FedAvg and from 13.22% to 70.19% for FedProx. The pooled comparison reached 84.54% with the same 96-step budget. [Training configuration and checkpoint audit](federated/results/transfer-study-20261129/leafcnn-extension/README.md)

The expanded learning study uses 500 training images per class, validation-based hyperparameter selection, and early stopping. With a shared MobileNetV3 representation, internal accuracy averaged 96.67% pooled, 96.46% for skewed FedAvg, and 96.47% for skewed FedProx over three seeds. The same models averaged 15.82%, 16.10%, and 15.11% on PlantDoc. [Results, protocol, and reproduction commands](federated/results/transfer-study-20261129/README.md)

The paired DINOv2 experiment on the same images and seeds averaged 98.34% and 98.36% internally for skewed FedAvg and FedProx. On PlantDoc, the means were 32.06% and 33.47%. [Results and reproduction commands](federated/results/dinov2-study-20261129/README.md)

- [MDPI paper](documentacion/informe_final/FINAL_RESULTS_REPORT.pdf) · [LaTeX source and resources](documentacion/informe_final/README.md)
- [LaTeX project ZIP for Overleaf](documentacion/informe_final/FINAL_RESULTS_REPORT_Overleaf.zip) · [Bilingual defense guide](documentacion/guia_defensa_bilingue/guia_defensa_bilingue.pdf)
- [Technical guide](documentacion/guia_tecnica/guia_tecnica.pdf) · [Reproduction commands](documentacion/guia_tecnica/REPRODUCIR_EXPERIMENTOS.md)
- [Experiment and results catalog](federated/results/README.md) · [Ten-local-epoch validation records](documentacion/informe_final/evidence/S1/README.md)

| Comparison | Observed result |
|---|---|
| Centralized CNN, FedAvg, and FedProx | With 150 training images per class, three seeds, and a Dirichlet partition with α = 0.5, mean test accuracy was 51.54%, 14.91%, and 15.85%, respectively. |
| Fixed and rotating HTTP coordination | Final model weights matched exactly in all nine pairs. In the worker failure test, both configurations aborted round 2 and retained model version 1. |
| RabbitMQ over Wi-Fi | The Raspberry Pi coordinated eight committed rounds in the ten-local-epoch validation. The startup timeout and round timeout trials each committed zero rounds. |
| PlantDoc and LeafLab | The three models trained with 150 images per class averaged 4.10% accuracy on PlantDoc. In the final validation, LeafLab's median inference time on the Pi was 7.20 ms. |

## Experiment entry points

| Experiment | Entry point | What it does |
|---|---|---|
| FedAvg and FedProx with 60, 100, and 150 images per class | [run_replicates.py](federated/experiments/run_replicates.py) | Prepares matched runs and simulates local training at each farm in sequence. |
| Centralized CNN | [run_pooled_replicate_baseline.py](federated/experiments/run_pooled_replicate_baseline.py) | Trains one CNN per seed on all selected training images and uses the same holdout split. |
| Sample weighting and equal farm weighting | [run_aggregation_matrix.py](federated/experiments/run_aggregation_matrix.py) | Pairs saved sample-weighted FedAvg results with new runs that give each farm equal weight. |
| Fixed and rotating HTTP coordination | [run_architecture_matrix.py](federated/experiments/run_architecture_matrix.py) | Starts independent processes and compares final weights under matched settings. |
| HTTP worker failure | [run_dropout_comparison.py](federated/experiments/run_dropout_comparison.py) | Injects the same failure into both coordination modes and checks which model version remains saved. |
| Local RabbitMQ | [Coordinator](servidor/README.md) and [workers](clientes/README.md) | Starts one coordinator and three farm processes that exchange weights over AMQP. |
| RabbitMQ between Raspberry Pi and Windows | [run_pi_lan_experiment.py](servidor/operacion/run_pi_lan_experiment.py) | Runs the coordinator on the Pi and the workers on Windows, recording quorums, timeouts, and outcomes. |
| Hierarchical aggregation | [prepare_data.py](federated/data_prep/prepare_data.py) and [run_experiment.py](federated/learning/run_experiment.py) | Prepares the data manifests and simulates aggregation first within each region and then globally. |
| Directed ring | [run_gossip_ring.py](federated/experiments/run_gossip_ring.py) | Simulates weight mixing between neighboring farms in memory. |
| External evaluation | [download_plantdoc_test.py](federated/external_validation/download_plantdoc_test.py) and [evaluate_plantdoc.py](federated/external_validation/evaluate_plantdoc.py) | Verifies PlantDoc images and evaluates frozen checkpoints on 236 photos. |
| LeafLab inference | [package_farm_model.py](federated/edge/package_farm_model.py) and [benchmark_farm_device.py](federated/edge/benchmark_farm_device.py) | Packages the model and measures latency for the same inference pipeline on each device. |

## Code organization

| Component | Responsibility |
|---|---|
| [Data preparation](federated/data_prep/) | Audits files using SHA-256, creates the training, validation, and test splits, and writes the farm assignments. |
| [Training](federated/learning/) | Defines LeafCNN, local updates, aggregation rules, metrics, and model checkpoints. |
| [Communication](federated/communication/) | Serializes model tensors and implements RabbitMQ and fixed and rotating HTTP coordination. |
| [Monitoring](federated/monitoring/) | Serves the dashboard for live status and saved results. |
| [Local inference](federated/edge/) | Packages, verifies, and loads the LeafLab model to classify photos locally. |
| [Analysis](federated/analysis/) and [tests](federated/tests/) | Summarize runs, verify comparisons, and test system behavior. |

The [Python file, class, and function reference](documentacion/guia_tecnica/REFERENCIA_PYTHON.md) provides more detail. The [project map](federated/PROJECT_MAP.md) links to the artifacts behind each result.

## Run after cloning

Clone this repository and run the commands from its root. The CPU setup below was verified on Windows with 64-bit Python 3.14. Install PyTorch and torchvision together so the wheel versions match. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/darioXxx32/IA_PROYECT.git
Set-Location IA_PROYECT
python -m venv venv
$py = '.\venv\Scripts\python.exe'
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.8,<3' 'torchvision>=0.23,<1'
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m unittest discover -s federated/tests -v
```

On Linux, create the environment with `python3 -m venv venv`, activate it with `. venv/bin/activate`, and run the same Python commands with `python` in place of `& $py`. On macOS, install directly from `requirements.txt` in the activated environment.

### Run federated training with generated images

This example needs only the installed Python packages. It generates 108 images with colored squares and runs three rounds each with fixed and rotating HTTP coordination. Both setups launch three independent farm processes and train a CNN on farm-local partitions. The generated results are a protocol check. The paper reports research results from leaf images.

```powershell
& $py -m federated.experiments.prepare_quickstart
& $py -m federated.experiments.run_architecture_comparison --config outputs/quickstart/config.json --output-dir outputs/quickstart/http
& $py -m federated.monitoring.dashboard_server --results outputs/quickstart/http --port 8769
```

Open the [quickstart dashboard](http://127.0.0.1:8769/) and select the fixed or rotating run. The comparison files, logs, and model checkpoints are under `outputs/quickstart/http/`. Stop the dashboard with Ctrl+C before starting another one on port 8769.

### View the research results and try LeafLab

Start the [saved results dashboard](http://127.0.0.1:8769/) and [LeafLab](http://127.0.0.1:8780/) in separate terminals from the repository root.

```powershell
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results federated/results --port 8769
& .\venv\Scripts\python.exe -m federated.edge.farm_app
```

The repository includes the LeafLab model package, source code, configurations, data manifests, and reference results. Full reproduction of the paper's PlantVillage-style training requires the original image collection under `dataset/`, with the same class folders and filenames as in the saved manifests. See the [data preparation instructions](federated/README.md). The [external validation instructions](federated/external_validation/README.md) cover downloading PlantDoc. The [RabbitMQ instructions](servidor/README.md) cover Docker, the coordinator, and the three farm terminals. Each new run writes its results and intermediate checkpoints locally.
