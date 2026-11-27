# Farm-local inference app: prototype and release plan

## Architecture decision

The future farmer-facing application should run at each farm (or on a field gateway controlled by that farm). It should load a versioned global model supplied by the coordinator, accept a leaf image locally, and perform inference on the farm device. The raw image and prediction history remain under that farm's control by default. The central dashboard remains a separate coordinator-side monitor for experiment rounds, worker status, model versions, and aggregate metrics; it is not the farmer's diagnostic interface.

```text
Coordinator/model registry
        | versioned global model + metadata
        v
Farm A app       Farm B app       Farm C app
local photo      local photo      local photo
local inference  local inference  local inference
local history    local history    local history
        \             |             /
         optional aggregate feedback only
```

RabbitMQ remains the training and coordination middleware. The inference application should not need to publish images to RabbitMQ. If farms later share operational feedback, the protocol should send only explicitly approved aggregate counts or model-quality metrics, tagged with the model version. A prediction must not be presented as treatment advice until the model and advice have separate agronomic validation.

Keeping photos local limits direct image sharing; federated parameter updates alone are not a formal privacy guarantee. Any privacy claim would require a separate threat model and evaluation of protections such as secure aggregation or differential privacy.

Each farm should retain its last-known model package. If disconnected, its app can continue local inference and mark the model version and last synchronization time; it cannot join a new training round until it reconnects and synchronizes. This keeps the inference availability boundary distinct from the coordinator's authority to commit a new global version.

## Implemented local research prototype

The current prototype is in `farm_app.py` with its browser UI in `farm_app_web/`. It accepts an image through a loopback-only HTTP endpoint, applies the same RGB resize and `[0,1]` preprocessing as training, displays the top three class outputs, and keeps the request in memory. It does not persist the photo, history, or advice. `package_farm_model.py` packages the first predeclared pooled seed with class order, preprocessing, checksum, training metadata, held-out metrics, and a temperature fitted from validation logits only.

The currently packaged checkpoint comes from the separate 60-image-per-class experiment; its held-out test score is 41.03% accuracy and 0.3763 macro-F1 over 39 classes. A later 100-image-per-class matrix is reported separately and has not been substituted into the app. Validation ECE for the packaged checkpoint decreased from 0.0753 to 0.0462 after temperature scaling. This result is shown in the app as a limitation; it is not a validation for field diagnosis. Temperature scaling adjusts confidence calibration, not classification accuracy. A final local HTTP smoke loaded the checksum-verified package, served the UI and metadata endpoints, and returned three known class labels for one held-out image; the photo is handled in memory and the handler creates no prediction-history file. This verifies endpoint behavior, not predictive quality. The record is [`app-smoke-check.json`](results/repeated-seed/centralized-baseline/farm-app-package/app-smoke-check.json).

Run from the repository root:

```powershell
.\venv\Scripts\python.exe -m federated.edge.package_farm_model
.\venv\Scripts\python.exe -m federated.edge.farm_app
```

Open `http://127.0.0.1:8780`. The app intentionally binds to loopback. Do not use `--allow-network` for field deployment; that would require authentication, transport protection, and a deployment threat model.

## Remaining implementation and release gates

The paired three-seed, four-partition FedAvg/FedProx comparison and the architecture diagnostics are complete for the declared capped dataset. The separate four-value proximal-strength matrix remains incomplete and is not part of the current conclusions.

1. Confirm the dataset source and license, then freeze the class mapping and held-out test set before selecting a deployment candidate.
2. Temperature scaling and validation ECE are implemented for the demo checkpoint. For a final model, repeat calibration across predeclared candidate seeds, report ECE/NLL, and keep the test set out of calibration and model selection.
3. Select a candidate using a predeclared validation criterion across seeds; do not select by test score. The current package is a fixed-seed demo, not a selected final model.
4. Expand independent evaluation with class-wise recall, external/field images, and out-of-distribution rejection. The current top-three output does not reliably detect unsupported images.
5. Retest package loading and inference on the intended farm device/gateway, including offline operation, latency, memory, and model update/reversion.
6. Evaluate usability with representative users before adding any disease-treatment recommendations.

The [Raspberry Pi report](results/raspberry-pi-lan/REPORT.md#leaflab-inference-on-the-same-pi) records the completed inference-path benchmark. The [validation plan](VALIDATION_PLAN.md) describes future field and deployment work.

## Scope boundary

The browser interface is implemented as a local research prototype, while deployment and diagnosis remain unevaluated. The responsive dashboard monitors training and saved results; it is not the farmer-facing app. Current model metrics do not support field deployment or treatment decisions.
