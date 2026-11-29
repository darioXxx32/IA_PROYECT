# Research roadmap: federated learning across farm architectures

## Research focus

The next project phase will study how the **location and selection of the model aggregator** affects collaborative crop-disease learning when farms hold non-IID data. This makes the distributed-systems contribution explicit: we will compare communication and coordination architectures, not only FedAvg and FedProx training behavior.

**Working research question**

> Under non-IID farm data, how do centralized, centralized-federated, and semi-decentralized aggregation architectures differ in model quality, communication cost, round completion, and resilience to worker dropout?

This is an applied systems comparison using established learning methods. It does not claim a new optimizer, a privacy proof, or a new consensus protocol. A fully decentralized peer-to-peer design is an optional extension if the core comparison is complete.

## What is already implemented

| Component | Current evidence | Boundary to preserve in the report |
|---|---|---|
| Dataset and partitions | Local PlantVillage inventory audit; duplicate-safe train/validation/test manifests; IID and non-IID farm partitions; a three-seed 150-image `alpha=0.5` comparison; external PlantDoc test-set check across three pooled checkpoints | Local dataset provenance/license still needs confirmation. PlantDoc is internet-sourced and is not our farm collection. Farm partitions are simulated from one local dataset. |
| Centralized training | Three-seed, 20-epoch pooled CNN baseline is paired with the 20-round FedAvg/FedProx matrix; a separate pooled baseline is paired with the fixed/rotating matrix; duplicate-safe manifests are hash checked | Class-capped local dataset and one shared holdout; metrics are not field diagnostic claims. See [`results/repeated-seed/centralized-baseline/REPORT.md`](results/repeated-seed/centralized-baseline/REPORT.md) and [`results/architecture-matrix-20261121/centralized/REPORT.md`](results/architecture-matrix-20261121/centralized/REPORT.md). |
| Federated model training | FedAvg and FedProx train locally on each farm partition; repeated-seed results exist for four partitions | FedProx changes the local objective. It is not a server-side aggregation rule. |
| Parameter aggregation | Sample-weighted and equal-client averaging are implemented in the local experiment runner and selectable in the RabbitMQ coordinator | A 12-pair, three-seed/four-partition matrix is complete and saved in [`results/aggregation-matrix/REPORT.md`](results/aggregation-matrix/REPORT.md). A separate single-seed centralized comparison is in [`results/aggregation-comparison-alpha05/REPORT.md`](results/aggregation-comparison-alpha05/REPORT.md). Hierarchical weighted aggregation remains an in-process simulation. |
| RabbitMQ transport | Separate worker processes exchange serialized CNN parameters with a fixed coordinator through AMQP; coordinator accepts `--aggregation-rule sample_weighted` or `equal_client` | A later trial placed RabbitMQ and the coordinator on a Raspberry Pi and the three workers on a Windows host over Wi-Fi. [Run evidence](results/raspberry-pi-lan/REPORT.md). |
| Direct HTTP CNN transport | Three worker processes train on farm partitions and exchange serialized CNN tensors with a fixed coordinator; two-round smoke completed and is saved in [`results/http-validation/REPORT.md`](results/http-validation/REPORT.md) | Localhost only; no TLS/authentication, quorum, WAN measurement, or coordinator failover. A failed worker aborts the round. |
| Rotating HTTP aggregator | Every farm process can aggregate its elected round, commit the model version, and hand the next round to the next farm; an earlier three-round smoke is in [`results/architecture-comparison/REPORT.md`](results/architecture-comparison/REPORT.md), and the replicated matrix uses four rounds in [`results/architecture-matrix-20261121/REPORT.md`](results/architecture-matrix-20261121/REPORT.md) | The project evaluation targets separate processes on one workstation. It has a synchronous all-farm barrier and no leader re-election, consensus, or recovery. |
| Peer-to-peer ring gossip | Four-round CNN simulation with three farm-local models, versioned directed transfers, 0.5/0.5 neighbor mixing, checkpoints, and a 12-message record; see [`results/gossip-ring-20261122/REPORT.md`](results/gossip-ring-20261122/REPORT.md) | In-process simulation only. It has no sockets, real network, dropout, or P2P service claim. The mean of node test scores is not a centralized global-model score. |
| Dropout behavior | A matched test stops Farm 3 on Fit round 2 in both fixed and rotating HTTP paths; round 1 committed and version 1 remained current | One paired loopback run on one workstation. No retry, quorum recovery, re-election, coordinator failover, consensus, or multi-host claim. See [`results/dropout-comparison-20261121/REPORT.md`](results/dropout-comparison-20261121/REPORT.md). |
| Dashboard | Local web dashboard reads saved model/architecture summaries, includes the external PlantDoc panel and ring-gossip simulation, and gzip-compresses its large results API response | RabbitMQ heartbeats are live process status. Training and external summaries are historical; the dashboard does not start or control training. Checked in Chrome at 800 × 480 and captured on the Pi's HDMI output. |
| Farmer application | A loopback-only inference prototype loads a checksum-verified pooled CNN, applies temperature scaling fitted on validation data, and returns top-three scores without persisting photos | The packaged checkpoint scored 41.03% on the controlled holdout. The archived pooled checkpoints averaged 4.10% on PlantDoc. The Raspberry Pi benchmark measured local inference on fixed images. LeafLab remains a research prototype. |

The completed repeated-seed FedAvg/FedProx matrix and its three-seed pooled baseline expand the training evidence, but remain class-capped and use one fixed holdout. The partial `mu` sweep (4 of 48 replicates) is incomplete and must not be described as a result.

## Planned comparison

| Track | Architecture | Aggregation/coordination | Status |
|---|---|---|---|
| A. Centralized baseline | One trainer uses pooled training data | No distributed aggregation | Implemented and measured: one pooled run per seed, paired with all three partition regimes; report at [`results/architecture-matrix-20261121/centralized/REPORT.md`](results/architecture-matrix-20261121/centralized/REPORT.md). |
| B. Centralized federated | Farm workers train locally and send model updates to one coordinator | Compare sample-weighted FedAvg with equal-client averaging | Implemented and measured in a paired 3-seed x 4-partition CNN matrix. RabbitMQ supports both coordinator rules; direct HTTP now has a two-round, three-process CNN smoke test. |
| C. Semi-decentralized | No permanent aggregation server; farms take turns aggregating and handing off the round model | Deterministic round-robin aggregator, versioned rounds, all-farm commit barrier and explicit abort behavior | Implemented and evaluated in nine matched localhost pairs. Leader election and recovery remain outside the experiment. |
| D. Peer-to-peer extension (optional) | Farms exchange model state with neighbors in a ring | Versioned neighbor-to-neighbor gossip with synchronous mixing | Implemented as a four-round in-process simulation; no network, dropout, or P2P deployment claim. |

FedAvg and FedProx may be included as **local training methods** within an architecture, but they must not be presented as two aggregation strategies. For the required aggregation comparison, use at least two actual server/aggregator rules. A useful pair is sample-count-weighted mean versus equal-client mean. Since current partitions can have similar farm sizes, include a declared quantity-skew condition or report that the weighting-rule contrast is weak when sample counts are nearly equal.

## Ordered work remaining

### 1. Freeze a comparable experiment protocol

- [ ] Confirm the local dataset download provenance/license. Full audit, duplicate-safe manifests, exact subset hashes, and the external PlantDoc source commit are recorded; local dataset rights are not established.
- [x] Choose duplicate-safe train/validation/test splits and preserve them within each matched experiment track; 60-, 100-, and 150-image tracks remain separate.
- [x] Define IID, Dirichlet label-skew, and dominant-farm quantity-skew conditions and save partition counts/distributions.
- [x] Fix and record architecture, initialization seed, local epochs, optimizer settings, rounds, and evaluation code within each comparable matrix.
- [x] Specify and report model-quality metrics separately from systems metrics: accuracy/macro-F1/recall versus runtime, serialized bytes, messages, round completion, and dropout outcome.

### 2. Complete the centralized and centralized-federated comparison

- [x] Run a pooled centralized baseline for each of the three training seeds; verify exact train/validation/test manifests, model settings, test counts, and source matrix metrics before pairing. One central result per seed is reused for the three partition rows.
- [x] Add equal-client averaging alongside the existing sample-weighted averaging. Store the aggregation rule in every worker instruction and run result.
- [x] Execute the single-seed `config-aggregation-comparison.json` pilot and retain manifests, config, logs, metrics, plots, and checkpoints.
- [x] Complete 12 paired runs across three seeds and IID, two Dirichlet label-skew regimes, and dominant-farm quantity skew. The runner reuses matching weighted baselines only after checking config and exact partition indices.
- [x] Summarize when the rules agree and differ in `results/aggregation-matrix/REPORT.md`; results are descriptive and conditional on the fixed holdout.
- [x] Keep FedAvg/FedProx as local-optimization methods, separate from sample-weighted/equal-client aggregation. A full factorial across every architecture is outside the available compute budget.

### 3. Implement semi-decentralized round-robin aggregation

- [x] Preserve the [three-worker direct HTTP run](results/http-validation/REPORT.md) and its logs as evidence of CNN tensor exchange and local training.
- [x] Use direct HTTP message passing for rotating-aggregator commands, CNN tensor payloads, version commits, and round handoff.
- [x] Select the temporary aggregator deterministically as `farms[(round - 1) mod K]`.
- [x] Define the versioned round protocol: local training, update collection, validation, aggregation, commit, and direct handoff to the next aggregator.
- [x] Specify current failure behavior: a timeout/invalid reply aborts the handoff; there is no automatic re-election, consensus, or recovery after a partial commit.
- [x] Keep raw farm images local to each worker process; messages carry model tensors and protocol metadata.

### 4. Measure dropout and communication behavior

- [x] Inject a worker-process dropout at a declared round: Farm 3 returned HTTP 503 on Fit round 2 after a successful round 1. Both paths ran as separate local processes on one workstation.
- [x] Record responders, aborted round, last committed model version, error detail, process logs, and round-one payload; the fixed HTTP path has an all-farms barrier, not a quorum. The aborted round is not charged as an aggregated payload.
- [x] Run the same failure scenario against the fixed-coordinator and rotating-aggregator architectures; both aborted round 2 and retained model version 1.
- [x] Repeat model-quality and fixed/rotating architecture runs across declared seeds and report the one-workstation setup. The dropout test is one paired scenario only; no WAN inference is made.
- [x] State that quorum is a coordinator policy, not consensus, and that the prototype has no coordinator failover or Byzantine tolerance.

### 5. Build the evidence matrix and analyze it

- [x] Run a matched nine-pair fixed/rotating HTTP matrix across three seeds, IID, and two non-IID regimes, with four rounds and two local epochs; result: [`results/architecture-matrix-20261121/REPORT.md`](results/architecture-matrix-20261121/REPORT.md).
- [x] Add the pooled centralized baseline and paired three-architecture summary (accuracy and macro-F1 mean +/- population SD): [`results/architecture-matrix-20261121/centralized/REPORT.md`](results/architecture-matrix-20261121/centralized/REPORT.md).
- [x] Increase the training budget to 60 train / 20 validation / 20 test images per class, 20 federated rounds, and three seeds; add a pooled baseline trained for 20 epochs per seed. The evidence is paired on a shared duplicate-safe holdout.
- [x] Run a separate expanded-budget matrix with 100 train / 20 validation / 20 test images per class, 12 paired FedAvg/FedProx replicates and three matched pooled baselines. Keep it separate from the 60-image matrix; see [`results/repeated-seed-100train/centralized-baseline/REPORT.md`](results/repeated-seed-100train/centralized-baseline/REPORT.md).
- [x] Verify that the dataset supports a larger cap; prepare and train one duplicate-safe 150 train / 20 validation / 20 test images-per-class pilot, comparing centralized, FedAvg, and FedProx on identical manifests. Results and artifacts are in [`results/expanded-budget-pilot-150train/REPORT.md`](results/expanded-budget-pilot-150train/REPORT.md).
- [x] Repeat the 150-image comparison across three seeds for the stronger non-IID `alpha=0.5` partition, with matched pooled baselines; see [`results/expanded-budget-150-alpha05/centralized-baseline-final/REPORT.md`](results/expanded-budget-150-alpha05/centralized-baseline-final/REPORT.md).
- [x] Close the 150-image extension as a focused `alpha=0.5` study: the other three regimes were started but not completed, so their partial runs are excluded. The complete 60- and 100-image matrices remain the four-partition repeated-seed evaluations; no larger-budget completion is claimed.
- [x] Add per-class recall, per-farm performance, and the declared accuracy-stability metric from the nine saved architecture pairs: [`results/architecture-matrix-20261121/REPORT.md`](results/architecture-matrix-20261121/REPORT.md), [`results/architecture-matrix-20261121/extended-diagnostics.json`](results/architecture-matrix-20261121/extended-diagnostics.json), and [`results/architecture-matrix-20261121/per-class-recall.csv`](results/architecture-matrix-20261121/per-class-recall.csv). The dashboard exposes them as historical diagnostics; farm test subsets remain simulated.
- [x] Separate model quality from systems measurements: accuracy/F1 are not latency, and smaller payload does not automatically mean better learning.
- [x] Keep every architecture-matrix run's config, split/partition manifest, logs, JSON metrics, and model version together.
- [x] Keep the partial `mu` sweep labeled incomplete and out of conclusions; it is a secondary study and not required for the architecture comparison.

### 6. Optional peer-to-peer extension

- [x] Implement a versioned directed-ring CNN gossip simulation with no central aggregator in the training loop; artifacts and exact configuration are in [`results/gossip-ring-20261122/REPORT.md`](results/gossip-ring-20261122/REPORT.md).
- [x] Define the simulation's synchronous round barrier, neighbor mixing, message count, state payload estimate, and edge disagreement metric.
- [x] Compare its recorded mechanics and model scores descriptively with centralized and rotating runs; explicitly state that the score is a mean across local farm models, not one global model.
- [x] Label this as an in-process simulation. Actual network messaging, stale-message handling, node departure, and asynchronous completion are not implemented or tested.

### 7. Finish the dashboard, report, and farmer-facing app

- [x] Add fixed/rotating architecture results, round aggregator, model version, outcome, HTTP body counters, archived planned-dropout outcomes, and the paired centralized/federated summary to the dashboard from saved artifacts. These are labeled historical, not live process state.
- [x] Show the architecture matrix's round-stability, simulated per-farm metrics, and 39-class recall in the dashboard from its saved diagnostics JSON. The pooled/FedAvg/FedProx summaries also show per-farm accuracy/macro-F1 and per-class recall across seeds; their farm rows are slices of the shared holdout.
- [x] Present the stored leader and round history for rotating HTTP. The live defense uses RabbitMQ heartbeats.
- [x] Keep the dashboard read-only: saved training/architecture summaries and live process heartbeats are separate, and no run-control action is exposed.
- [x] Expose the external PlantDoc results as a separate, clearly labeled benchmark panel in the dashboard API and interface.
- [x] Update the report with the 150-image pilot, its metrics, protocol, artifacts, and single-seed limitation. The pilot is not presented as a replicated result.
- [x] Compile the [final paper](../documentacion/informe_final/FINAL_RESULTS_REPORT.pdf) for the defense and prepare its [Overleaf source ZIP](../documentacion/informe_final/FINAL_RESULTS_REPORT_Overleaf.zip). The [classroom walkthrough](../documentacion/guia_tecnica/REPRODUCIR_EXPERIMENTOS.md) gives the launch sequence.
- [x] Implement a loopback-only farm-local photo inference research prototype using the predeclared first-seed pooled model; photo bytes are processed in memory and not stored. It explicitly warns against diagnosis/treatment use.
- [x] Measure the local inference path on a Raspberry Pi 4 and document cross-dataset failure with PlantDoc. The scope covers an inference prototype and the existing test images.
- [x] Add a project map and result catalog that distinguish current evidence, historical smoke runs, partial experiments, and future work.
- [x] Generate a SHA-256 release manifest for source, documentation, dashboard, report, and selected evidence artifacts; large checkpoints and raw image datasets are excluded and listed as external/large artifacts.

## Claims we can and cannot make

- We can report what these implementations did under the declared data splits, hardware, and failure schedule.
- We can describe RabbitMQ as the message broker in the current centralized-federated prototype; the coordinator remains the authority for round completion and model version.
- We can describe the current hierarchical calculation as a local simulation and the current worker dropout as a process-level experiment on one workstation.
- We cannot claim independent real farms, WAN readiness, privacy guarantees from federated learning alone, coordinator failover, consensus, Byzantine robustness, or field-level diagnostic benefit from the current evidence.
- The project's distinct contribution should be framed as a reproducible, cross-layer comparison of learning architecture and distributed behavior for non-IID farm partitions—not as the first use of federated learning or a new optimization algorithm.

## Immediate next milestone

The [submission checklist](../documentacion/CHECKLIST_ENTREGA.md) maps the final defense and paper to the rubric. The [S1 supplement](../documentacion/informe_final/evidence/S1/README.md) includes the ten-local-epoch protocol and its checksums. The [November 24 release manifest](FINAL_RELEASE_MANIFEST.json) documents the earlier snapshot. The current scope uses the datasets already available. The local dataset's original release and redistribution terms remain unverified. Fault recovery, consensus, field-level validity and WAN performance are future evaluation questions. The partial `mu` sweep is excluded from conclusions.
