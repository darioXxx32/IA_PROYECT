
# Raspberry Pi coordinator over Wi-Fi

I ran this systems experiment on November 23, 2026, to check whether our fixed RabbitMQ coordinator could train a shared CNN across two physical hosts and handle a missing farm without committing an incomplete model.

The Raspberry Pi 4 Model B, running Debian 13 ARM64, hosted the broker, coordinator, and HDMI dashboard. A Windows 11 computer with an Intel Core i7-1255U ran three isolated farm processes. Both computers used the same residential Wi-Fi LAN. No Ethernet connection was active on the Pi. The Windows processes read their own training partitions. The Pi had the manifests and the 195 held-out test images. I checked that the configuration, train/test manifests, and farm-partition manifest had identical hashes on both computers.

I kept the Dirichlet partition (`alpha=0.5`), CNN architecture (`leaf_cnn`), initialization seed (20261111), and sample-weighted FedAvg rule fixed. Each success case used two fresh runs of two rounds, with one local epoch per farm per round. For the planned partial-quorum case, I omitted Farm 3 from the invitations. In the two timeout cases, I kept quorum at three and started only Farms 1 and 2. I used the startup barrier in one timeout case and immediate dispatch in the other.

## Observed outcomes

| Case | Run ID | Rounds committed | Accepted samples per round | Application bytes per run | Round durations |
|---|---|---:|---:|---:|---|
| Full 3/3, trial 1 | `2fe03f91747c` | 2 | 468 | 949,110 | 4.455 s, 0.668 s |
| Full 3/3, trial 2 | `8c7a79d52e9f` | 2 | 468 | 949,110 | 2.325 s, 0.668 s |
| Partial 2/3, trial 1 | `9a4ad48ee90e` | 2 | 316 | 632,753 | 2.677 s, 0.670 s |
| Partial 2/3, trial 2 | `b7131512f813` | 2 | 316 | 632,753 | 2.316 s, 0.506 s |
| Startup timeout | `cb580aa61264` | 0 | — | — | Two ready workers at the 20 s startup deadline, before dispatch |
| Round timeout | `5f33d9709850` | 0 | — | — | Two updates received by the 12 s round deadline, with quorum three |

In the full trials, each round included Farms 1, 2, and 3. In the partial trials, each included Farms 1 and 2. Each successful trial wrote a final model and checkpoints on the Pi. Both unsuccessful trials exited with status 1 and wrote zero checkpoints and zero final models. Keeping the startup and collection deadlines separate lets the coordinator report whether a round began and how many valid updates reached it.

The partial case accounted for 316,357 fewer application bytes per two-round run. It dispatched to and accepted replies from two farms, so this reduction reflects fewer participants. The counter includes serialized instructions and accepted replies and excludes AMQP framing and retransmissions. Round times include training, queuing, aggregation, and checkpoint writes. I use them as observations from this run budget and network. Accuracy was 6/195 (3.08%) for each full-quorum trial and 5/195 (2.56%) for each partial-quorum trial. These very short runs test the distributed protocol and say little about diagnosis or comparative model quality.

The Pi served the dashboard on its 800 × 480 HDMI display. The [full-quorum screenshot](pi-lan-20261123T230448Z/full-1/dashboard.png) shows the committed second round. The [raw summary](pi-lan-20261123T230448Z/summary.json) includes the manifest hashes, per-round participants and losses, result metrics, and final model SHA-256 hashes. The accompanying trial folders hold the coordinator output, worker logs, exact commands, and sampled dashboard states. The complete model files stay on the Pi for reproducibility.

This check extends the distributed-systems evaluation to two physical hosts. The three farm processes still share a Windows computer. The experiment did not exercise WAN links, interruption during an already successful round, broker failover, or rotating HTTP over Wi-Fi. The rotating comparison retains its original localhost scope.

## LeafLab inference on the same Pi

I timed the packaged checkpoint on the Raspberry Pi 4 with PyTorch CPU and two threads. I used one held-out image from each of the 39 classes, ten warm-up calls, and 100 timed calls. Median inference-path latency was **7.26 ms**, p95 was **8.01 ms**, one package load with its checksum took **15.91 ms**, and peak process memory was **247.97 MiB**. Each timed call includes decoding in-memory image bytes, resizing, computing CNN outputs, and returning three calibrated scores. Disk reads, HTTP, and browser rendering are outside the timer.

[Per-image times and environment](device-benchmark.json) · [Benchmark source](../../edge/benchmark_farm_device.py)

On the Pi, run from the project root:

```bash
.venv/bin/python -m federated.edge.benchmark_farm_device --output verification/leaflab-device.json
```

## Reproduce

Prepare the same Pi deployment and matching manifests on the Windows project. Confirm the Pi broker is active and that the defense coordinator is idle. The runner temporarily stops that waiting coordinator, performs the trials one at a time, and restores it afterwards. It prompts for the Pi's SSH password, validates its host key, and reads the protected broker settings from the Pi. Worker state is temporary on Windows. The Pi stores outputs under `federated/results/rabbitmq/<run-set>/` in its defense installation.

```powershell
& .\venv\Scripts\python.exe -m pip install paramiko
& .\venv\Scripts\python.exe servidor/operacion/run_pi_lan_experiment.py --host 192.168.1.25
```
