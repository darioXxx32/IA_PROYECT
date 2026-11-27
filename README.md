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

- [MDPI paper](documentacion/informe_final/FINAL_RESULTS_REPORT.pdf) · [LaTeX source and resources](documentacion/informe_final/README.md)
- [Final presentation](documentacion/final_slides/presentation.pdf) · [Speaker guide](documentacion/final_slides/README.md)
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

Open PowerShell in the repository root and install the dependencies.

```powershell
python -m venv venv
$py = '.\venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s federated/tests -v
```

Start the [saved results dashboard](http://127.0.0.1:8769/) and [LeafLab](http://127.0.0.1:8780/) in separate terminals.

```powershell
& .\venv\Scripts\python.exe -m federated.monitoring.dashboard_server --results federated/results --port 8769
& .\venv\Scripts\python.exe -m federated.edge.farm_app
```

The repository includes the LeafLab model package, source code, configurations, data manifests, and reference results. To retrain, place your copy of the image collection in `dataset/` and follow the [data preparation instructions](federated/README.md). The [RabbitMQ instructions](servidor/README.md) cover Docker, the coordinator, and the three farm terminals. Each new run writes its results and intermediate checkpoints to the machine where it executes.
