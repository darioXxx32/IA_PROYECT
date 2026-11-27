# External validation plan for the farm prototype

The final course study uses the datasets already available. It includes a Raspberry Pi inference benchmark and a two-host residential Wi-Fi experiment. The field and deployment evaluations below describe future work.

## 1. Field-image evaluation

The current dataset is a local PlantVillage-style collection. Its 61,486 readable files are useful for controlled experiments, but they are not independent photographs collected at farms. A field evaluation should begin only after image provenance, consent, and class labels are documented.

For each image, retain only the metadata needed for evaluation: confirmed crop/disease label, capture date or batch, and a pseudonymous farm/plot identifier. Do not put farmer names, GPS coordinates, or other identifying metadata into the training manifests. Have a qualified reviewer confirm labels and mark uncertain cases rather than forcing a class.

Before training, define the split by source group (farm, plot, plant, or capture session), not by randomly splitting adjacent images. Keep all views of the same leaf or plant in one split. Run exact-hash and perceptual near-duplicate checks across train, validation, and test. Freeze the field test set before selecting a checkpoint or tuning confidence thresholds.

Report overall accuracy, macro-F1, per-class recall, a confusion matrix, calibration (ECE and NLL), and the fraction of images rejected as low quality or unsupported. Include sample counts and uncertainty intervals. A field result must be reported separately from PlantVillage results; do not merge the two test sets into one headline score.

## 2. Farm-device validation

The photo app is a loopback research prototype. I measured a packaged checkpoint on a Raspberry Pi 4 and recorded the environment, model checksum, inference times, and peak process memory. [Device protocol and measurements](results/raspberry-pi-lan/REPORT.md#leaflab-inference-on-the-same-pi)

Use the same frozen model package and preprocessing as the workstation baseline. Measure cold model-load time separately. After a declared warm-up, run the same fixed image set at least 100 times and report median and 95th-percentile inference latency, peak resident memory, and errors. Repeat while offline and after restarting the app. Do not claim a latency target until it has been measured on the named device.

Before a farm-facing trial, add and validate image-quality checks and an abstain/unsupported-image path. A top-three softmax list is not an uncertainty guarantee. The prototype must not recommend pesticide treatment; that requires separate agronomic review.

## 3. Multi-host network validation

The RabbitMQ experiment connected a Pi coordinator and broker with three worker processes on a Windows computer over residential Wi-Fi. Fixed and rotating HTTP comparisons remain localhost experiments. [Two-host protocol and measurements](results/raspberry-pi-lan/REPORT.md)

Record the topology, host roles, broker location, network interface, operating systems, clock synchronization, and whether traffic crosses Wi-Fi, LAN, or WAN. Use the same model/configuration and run identifier across hosts. Measure serialized bytes, message counts, round duration, timeout behavior, and committed model version. Repeat the declared worker-disconnect scenario and distinguish an aborted round from a committed one. Report network limits and failures without extrapolating loopback timing to rural WAN conditions.

Before exposing a broker or app beyond loopback, configure credentials, least-privilege accounts, firewall rules, and transport security. The current prototype does not claim coordinator failover, consensus, Byzantine tolerance, or a formal privacy guarantee.

## Evidence status

| Evidence | Current status | Required next evidence |
|---|---|---|
| Controlled image experiments | Local, class-capped PlantVillage-style subset; complete 60- and 100-image four-partition matrices and a three-seed 150-image `alpha=0.5` matrix | Extend 150-image runs to the other partitions; identify the dataset source/license |
| Peer-to-peer update mechanics | Four-round, three-farm in-process ring-gossip simulation; 12 versioned directed tensor-state transfers; synchronous 0.5/0.5 mixing | Implement sockets/transport, stale-message rejection, node dropout and recovery only if real P2P networking is in scope; current artifact is explicitly a simulation |
| External image transfer | Evaluated three 150-image pooled checkpoints on 236 official PlantDoc test images across 27 mapped classes; mean top-1 accuracy 4.10%, macro-F1 0.0272, ECE 0.5934 | Treat only as a small internet-sourced benchmark; collect an independently sourced, reviewed, group-split local farm set |
| Local field images | Not collected or evaluated | Independently sourced, reviewed, group-split field set |
| Farm device | Raspberry Pi 4, 100 timed LeafLab calls and peak process memory | Browser-to-result latency and longer offline trials on intended devices |
| Distributed network | Two-host RabbitMQ Wi-Fi trial, complete and partial quorums plus two timeout modes | Independent farm hosts, WAN conditions, and recovery if extending the deployment |
| Farmer app | Loopback inference prototype; not for diagnosis or treatment | Field validation, abstention, usability and agronomic review |

