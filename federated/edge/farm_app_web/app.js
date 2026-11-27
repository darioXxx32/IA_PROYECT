const byId = (id) => document.getElementById(id);
const input = byId("image-input");
const analyze = byId("predict-button");
const sample = byId("sample-button");
const clear = byId("clear-image");
const dropzone = byId("dropzone");
const types = { jpg: "image/jpeg", jpeg: "image/jpeg", png: "image/png", webp: "image/webp" };
const maxImageBytes = 8 * 1024 * 1024;
let modelReady = false;
let reading = false;
let predicting = false;
let imageData = null;

const formattedPercent = (value) => Number.isFinite(value) ? (value * 100).toFixed(1) + "%" : "—";
const formattedDecimal = (value) => Number.isFinite(value) ? value.toFixed(3) : "—";
const classLabel = (name) => name.replaceAll("___", " · ").replaceAll("_", " ");

function syncControls() {
  const canSelect = modelReady && !reading && !predicting;
  input.disabled = sample.disabled = clear.disabled = !canSelect;
  analyze.disabled = !canSelect || !imageData;
  analyze.firstChild.textContent = predicting ? "Analyzing… " : "Analyze image ";
}

function setMessage(id, message) {
  const element = byId(id);
  element.textContent = message;
  element.hidden = !message;
}

function showEmpty(message = "Analyze an image to see its ranked classes.") {
  byId("result").hidden = true;
  byId("empty-state").hidden = false;
  byId("empty-message").textContent = message;
  setMessage("prediction-error", "");
}

function clearSelection() {
  imageData = null;
  input.value = "";
  byId("preview").hidden = true;
  byId("preview").removeAttribute("src");
  byId("drop-prompt").hidden = false;
  byId("file-details").hidden = true;
  setMessage("input-error", "");
  showEmpty();
  syncControls();
}

function showSetup(isFile) {
  byId("model-status").dataset.state = "offline";
  byId("model-version").textContent = isFile ? "Local server required" : "Model unavailable";
  byId("setup").hidden = false;
  byId("open-local").hidden = !isFile;
  byId("retry-status").hidden = isFile;
  byId("setup-message").textContent = isFile
    ? "You opened the HTML file directly. Run this command from the project folder, then open the local app."
    : "Could not connect to the model. Start the service from the project folder and check the connection.";
  showEmpty("Connect to the local model to analyze a photo.");
}

async function loadStatus() {
  modelReady = false;
  syncControls();
  const retry = byId("retry-status");
  retry.disabled = true;
  try {
    const response = await fetch("./api/status", { cache: "no-store", signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw new Error("Model status unavailable");
    const status = await response.json();
    if (!status.model_version || !(status.class_count > 0)) throw new Error("Model package unavailable");
    modelReady = true;
    byId("model-status").dataset.state = "ready";
    byId("model-version").textContent = "Model ready";
    byId("model-id").textContent = "Model version: " + status.model_version;
    byId("model-id").hidden = false;
    byId("test-accuracy").textContent = formattedPercent(status.test_metrics?.accuracy);
    byId("test-f1").textContent = formattedDecimal(status.test_metrics?.macro_f1);
    const calibration = status.validation_calibration || {};
    byId("validation-ece").textContent =
      formattedDecimal(calibration.ece_before) + " → " + formattedDecimal(calibration.ece_after);
    byId("class-count").textContent = status.class_count;
    byId("setup").hidden = true;
    showEmpty();
  } catch {
    showSetup(false);
  } finally {
    retry.disabled = false;
    syncControls();
  }
}

function readImage(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read the photo."));
    reader.readAsDataURL(blob);
  });
}

async function selectPhoto(loadFile) {
  if (!modelReady || reading || predicting) return;
  clearSelection();
  reading = true;
  syncControls();
  try {
    const file = await loadFile();
    const type = file.type || types[file.name.split(".").at(-1).toLowerCase()];
    if (!Object.values(types).includes(type)) throw new Error("Choose a JPEG, PNG or WebP photo.");
    if (!file.size || file.size > maxImageBytes) throw new Error("Choose a nonempty photo no larger than 8 MB.");
    const url = await readImage(file.type ? file : new Blob([file], { type }));
    const preview = new Image();
    preview.src = url;
    try {
      await preview.decode();
    } catch {
      throw new Error("This photo could not be decoded. Choose a different image.");
    }
    imageData = url;
    byId("preview").src = url;
    byId("preview").hidden = false;
    byId("drop-prompt").hidden = true;
    byId("file-label").textContent = file.name + " · " + Math.ceil(file.size / 1024) + " KB";
    byId("file-details").hidden = false;
    showEmpty("Image ready. Select Analyze image to run the model.");
  } catch (error) {
    setMessage("input-error", error.message);
  } finally {
    reading = false;
    syncControls();
  }
}

function rankedItem(item, index) {
  const row = document.createElement("li");
  const line = document.createElement("div");
  const number = document.createElement("span");
  const label = document.createElement("span");
  const score = document.createElement("strong");
  line.className = "rank-line";
  number.className = "rank-index";
  number.textContent = String(index + 1).padStart(2, "0");
  label.textContent = classLabel(item.class_name);
  score.textContent = formattedPercent(item.probability);
  line.append(number, label, score);
  const track = document.createElement("div");
  const fill = document.createElement("span");
  track.className = "rank-bar";
  track.setAttribute("aria-hidden", "true");
  fill.style.width = formattedPercent(Math.min(1, Math.max(0, item.probability)));
  track.append(fill);
  row.append(line, track);
  return row;
}

async function predict() {
  if (!imageData || !modelReady || predicting || reading) return;
  predicting = true;
  syncControls();
  showEmpty("Running the model locally…");
  try {
    const response = await fetch("./api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_data_url: imageData }),
      signal: AbortSignal.timeout(30000),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The model could not process this photo.");
    byId("prediction-name").textContent = classLabel(data.prediction);
    byId("confidence").textContent = formattedPercent(data.confidence);
    byId("top-predictions").replaceChildren(...data.top_predictions.map(rankedItem));
    byId("empty-state").hidden = true;
    byId("result").hidden = false;
    const heading = byId("prediction-heading");
    if (heading.getBoundingClientRect().top >= window.innerHeight) {
      heading.scrollIntoView({ block: "start" });
    }
  } catch (error) {
    showEmpty("The model could not finish this request.");
    setMessage("prediction-error", error.name === "TimeoutError" ? "The model timed out. Try again." : error.message);
  } finally {
    predicting = false;
    syncControls();
  }
}

input.addEventListener("change", () => {
  const file = input.files[0];
  if (file) selectPhoto(() => file);
});
clear.addEventListener("click", () => { clearSelection(); input.focus(); });
sample.addEventListener("click", () => selectPhoto(async () => {
  const response = await fetch("./sample-leaf.jpg", { signal: AbortSignal.timeout(5000) });
  if (!response.ok) throw new Error("Could not load the sample photo.");
  return new File([await response.blob()], "sample-leaf.jpg", { type: "image/jpeg" });
}));
analyze.addEventListener("click", predict);
byId("retry-status").addEventListener("click", loadStatus);

dropzone.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  if (!input.disabled) dropzone.setAttribute("data-dragging", "");
});
dropzone.addEventListener("dragleave", (event) => {
  if (!dropzone.contains(event.relatedTarget)) dropzone.removeAttribute("data-dragging");
});
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.removeAttribute("data-dragging");
  const file = event.dataTransfer.files[0];
  if (file) selectPhoto(() => file);
});

if (location.protocol === "file:") showSetup(true);
else loadStatus();
