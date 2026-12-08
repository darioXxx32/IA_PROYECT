const el = (id) => document.getElementById(id);
const escapeHtml = (value) => String(value ?? "—").replace(/[&<>"']/g, (ch) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[ch]));
const labels = { running: "Running", complete: "Saved", failed: "Failed", stopped: "Stopped", interrupted: "Interrupted" };
const baseCommand = "& .\\venv\\Scripts\\python.exe -m federated.experiments.run_catalog";
let selected = new URLSearchParams(location.search).get("id");
let lastCards = null;
let polling = false;

function renderTable(title, report) {
  const rows = report.rows.map((row) => `<tr>${row.map((value) => {
    const str = String(value ?? "—");
    const width = /^\d+(\.\d+)?%$/.test(str) ? Math.max(0, Math.min(100, Number.parseFloat(str))) : null;
    return `<td>${escapeHtml(str)}${width == null ? "" : `<div class="experiment-bar" aria-hidden="true"><i style="width:${width}%"></i></div>`}</td>`;
  }).join("")}</tr>`).join("");
  return `<section class="experiment-table"><h3>${title}</h3><p class="subtle">${escapeHtml(report.note)}</p><div class="table-scroll"><table><thead><tr>${report.headers.map((header) => `<th>${escapeHtml(header)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div></section>`;
}

function render(cards) {
  const card = cards.find((row) => row.key === selected) || cards.find((row) => row.latest.status === "running") || cards[0];
  if (!card) return;
  const nav = el("experiment-list");
  const focused = nav.contains(document.activeElement) ? document.activeElement.dataset.experiment : null;
  const options = cards.map((item, index) => `<button type="button" data-experiment="${item.key}" aria-pressed="${item.key === card.key}"><span>${String(index + 1).padStart(2, "0")}</span><strong>${escapeHtml(item.title)}</strong><small>${labels[item.latest.status] || "Reference"}</small></button>`).join("");
  if (nav.innerHTML !== options) {
    nav.innerHTML = options;
    if (focused) nav.querySelector(`[data-experiment="${focused}"]`)?.focus({ preventScroll: true });
  }
  el("experiment-title").textContent = card.title;
  el("experiment-subtitle").textContent = card.subtitle;
  el("experiment-mode").textContent = card.execution;
  const status = el("experiment-status");
  status.dataset.status = card.latest.status || "reference";
  const stateText = card.latest.status
    ? [labels[card.latest.status], card.latest.phase, card.latest.parameters, card.latest.detail, card.latest.artifact].filter(Boolean).join(" · ")
    : "Reference results available. Run the command in PowerShell to add a new result.";
  if (status.textContent !== stateText) status.textContent = stateText;
  const manualOptions = "--manual-farms --dirichlet-alpha 0.5 --local-epochs 10";
  const commands = { training: `${manualOptions} --rounds 2 --federated-only`, aggregation: `${manualOptions} --rounds 20`,
    topology: "--rounds 3 --local-epochs 10", dropout: "--rounds 3 --local-epochs 10",
    rabbitmq: "--rounds 2 --local-epochs 10", simulation: "--rounds 4 --local-epochs 10" };
  el("experiment-command").textContent = [baseCommand, card.key, commands[card.key]].filter(Boolean).join(" ");
  const manual = 'Run this command in the coordinator terminal. Copy the three printed farm commands into separate terminals. Add <code>--local-epochs 12</code> to a farm command to override the coordinator for that farm. Follow rounds in the <a href="/">live dashboard</a>.';
  const extras = {
    training: manual + " Use <code>--dirichlet-alpha 0.1</code> for a different partition in the short run. <code>--full</code> runs the three-seed 150-image study.",
    aggregation: manual + " Use <code>--dirichlet-alpha 0.1</code> to compare both rules on a different partition.",
    rabbitmq: "Start the local demo broker before running. Add <code>--pi-host 192.168.1.25</code> to run the Wi-Fi suite with SSH authentication.",
    leaflab: 'Add <code>--pi-host 192.168.1.25</code> to benchmark on the Pi. Start the app with <code>&amp; .\\venv\\Scripts\\python.exe -m federated.edge.farm_app</code>, then <a href="http://127.0.0.1:8780/">open LeafLab ↗</a>.',
  };
  el("experiment-extra").innerHTML = extras[card.key] || "";
  const baseline = card.baseline;
  const baselineStatus = baseline?.state.status;
  const baselineText = baselineStatus ? [labels[baselineStatus], baseline.state.phase, baseline.state.parameters].filter(Boolean).join(" · ")
    : "Ready to launch standalone pooled training.";
  const baselinePanel = baseline ? `<section class="experiment-table"><h3>Standalone centralized CNN</h3>
    <p class="subtle" role="status">${escapeHtml(baselineText)}</p>
    <div class="experiment-command"><code>${escapeHtml(`${baseCommand} centralized --epochs 20`)}</code></div></section>` : "";
  el("experiment-tables").innerHTML = [card.report.rows.length && card.latest.status ? renderTable("Latest run", card.report) : "",
    baselinePanel, baseline?.report.rows.length ? renderTable("Centralized CNN results", baseline.report) : "",
    card.other?.rows.length ? renderTable(card.key === "plantdoc" ? "Additional checkpoint evaluation" : "Other environment", card.other) : "",
    card.reference.rows.length ? renderTable("Research reference", card.reference) : ""].join("");
}

async function updateCatalog() {
  if (polling) return;
  polling = true;
  try {
    const response = await fetch("/api/experiments", { cache: "no-store", signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw new Error("Catalog unavailable");
    const cards = await response.json();
    const changed = JSON.stringify(cards) !== JSON.stringify(lastCards);
    lastCards = cards;
    el("catalog-health").textContent = "Updates from local result files";
    if (changed) render(cards);
  } catch (_) {
    el("catalog-health").textContent = "Catalog unavailable. Reconnecting…";
  } finally {
    polling = false;
  }
}

el("experiment-list").addEventListener("click", (event) => {
  const option = event.target.closest("[data-experiment]");
  if (!option || !lastCards) return;
  selected = option.dataset.experiment;
  history.replaceState(null, "", `?id=${encodeURIComponent(selected)}`);
  render(lastCards);
});
el("experiment-copy").addEventListener("click", async () => {
  const command = el("experiment-command");
  try {
    await navigator.clipboard.writeText(command.textContent);
    el("experiment-copy").textContent = "Copied";
  } catch (_) {
    const range = document.createRange();
    range.selectNodeContents(command);
    window.getSelection()?.removeAllRanges();
    window.getSelection()?.addRange(range);
    el("experiment-copy").textContent = "Selected";
  }
  setTimeout(() => { el("experiment-copy").textContent = "Copy"; }, 1200);
});
updateCatalog();
setInterval(updateCatalog, 2000);
