const COLORS = ["#57a8ff", "#35d59c", "#ffbd58", "#a996ff", "#fa7186", "#41c4d8"];
const PAGES = {
  overview: ["OVERVIEW", "Federated Learning Monitor"],
  farms: ["PARTICIPATING NODES", "Farms and partitions"],
  training: ["RECORDED METRICS", "Training by round"],
  models: ["MODEL STATES AND EVALUATION", "Global models"],
  settings: ["SETTINGS AND SOURCE", "Data provenance"],
};

let dashboardData = null;
let currentRun = null;
let archivedRun = null;
let activeRun = null;
let activeRunSignature = null;
let currentPage = "overview";
let lastSyncedLiveRunId = null;
let livePollPending = false;
let lastPlotKey = null;

const byId = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "—").replace(/[&<>"']/g, (ch) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[ch]));
const percent = (value, digits = 1) => Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(digits)}%` : "—";
const number = (value) => Number.isFinite(Number(value)) ? Number(value).toLocaleString("en-US") : "—";
const shortNumber = (value) => {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)} MB`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)} kB`;
  return `${number(n)} B`;
};
const farmName = (id) => ({ "farm-1": "Farm A", "farm-2": "Farm B", "farm-3": "Farm C" }[id] || id);
const ruleName = (rule) => ({ sample_weighted: "Sample-weighted", equal_client: "Equal farm weight" }[rule] || "");
const methodName = (name) => String(name || "Method").replace("fedprox_mu_", "FedProx μ=").replace("fedavg", "FedAvg").replace("fedprox", "FedProx").replace("hierarchical", "Hierarchical FedAvg").replace("centralized", "Centralized");
const runMethod = (run) => run.algorithm === "fedprox" && run.config?.fedprox_mu != null
  ? `${methodName(run.algorithm)} μ=${run.config.fedprox_mu}` : methodName(run.algorithm);

async function loadArtifacts() {
  setLoading(true);
  try {
    const response = await fetch("/api/data", { cache: "no-store" });
    if (!response.ok) throw new Error(`Server response: ${response.status}`);
    dashboardData = await response.json();
    const runs = dashboardData.runs || [];
    runs.sort((a, b) => (Date.parse(b.artifactUpdatedAt) || 0) - (Date.parse(a.artifactUpdatedAt) || 0));
    archivedRun = runs.find((run) => run.id === archivedRun?.id) || null;
    byId("footer-generated").textContent = `Updated ${new Date(dashboardData.generatedAt).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit" })} · local data`;
    byId("loading").classList.add("hidden");
    byId("error-state").classList.add("hidden");
    renderRunPicker();
    showSelectedRun();
  } catch (error) {
    byId("loading").classList.add("hidden");
    byId("error-state").classList.remove("hidden");
    if (!activeRun) document.querySelectorAll(".page-content").forEach((page) => page.classList.add("hidden"));
    byId("error-message").textContent = error.message;
  }
}

function renderRunPicker() {
  const select = byId("run-select");
  const runs = dashboardData?.runs || [];
  const liveLabel = activeRun ? ["Live", activeRun.coordination || runMethod(activeRun),
    activeRun.type === "rabbitmq" ? ruleName(activeRun.aggregationRule) : "", activeRun.partition].filter(Boolean).join(" · ")
    : "Live · waiting for an experiment";
  const archive = runs.length ? `<optgroup label="Saved experiments">${runs.map((run, i) => `<option value="${i}">${esc(run.label)}</option>`).join("")}</optgroup>` : "";
  select.innerHTML = `<option value="live">${esc(liveLabel)}</option>${archive}`;
  select.value = archivedRun ? String(runs.indexOf(archivedRun)) : "live";
}

function showSelectedRun() {
  currentRun = archivedRun || activeRun;
  byId("no-runs").classList.toggle("hidden", Boolean(currentRun) || !dashboardData);
  byId("download-button").disabled = !currentRun || currentRun.isLive;
  if (currentRun) renderAll();
  else {
    byId("source-notice").textContent = "Live view is ready for the next experiment. Choose a saved run under Experiment to review its results.";
    document.querySelectorAll(".page-content").forEach((page) => page.classList.add("hidden"));
  }
  renderRoundMetrics();
}

function setLoading(isLoading) {
  byId("loading").classList.toggle("hidden", !isLoading);
  if (isLoading) {
    byId("error-state").classList.add("hidden");
    byId("no-runs").classList.add("hidden");
  }
}

function renderAll() {
  if (!currentRun) return;
  byId("page-eyebrow").textContent = PAGES[currentPage][0];
  byId("page-title").textContent = PAGES[currentPage][1];
  byId("run-heading").textContent = currentRun.type === "rabbitmq" ? `${runMethod(currentRun)} · ${currentRun.partition}` : currentRun.label;
  const progress = currentRun.isLive ? `${currentRun.roundCount}/${currentRun.plannedRounds} rounds committed` : `${currentRun.roundCount || 0} rounds recorded`;
  byId("run-subheading").textContent = [currentRun.runName, progress, currentRun.coordination || `architecture ${currentRun.architecture || "leaf_cnn"}`, currentRun.locality].filter(Boolean).join(" · ");
  const gossipRun = currentRun.coordination === "Peer-to-peer ring gossip simulation";
  byId("run-type-label").textContent = gossipRun ? "GOSSIP · SAVED SIMULATION" : currentRun.summaryType === "centralized_federated_matrix"
    ? currentRun.summaryScope === "expanded_budget_pilot" ? "PILOT · 150 IMAGES PER CLASS · 1 SEED"
      : currentRun.summaryScope === "optimizer_comparison" ? "TRAINING COMPARISON · SUMMARY" : "ARCHITECTURE COMPARISON · SUMMARY"
    : currentRun.type === "rabbitmq" ? (currentRun.isLive ? "RABBITMQ · LIVE RUN" : "RABBITMQ · SAVED RUN") : currentRun.type === "architecture" ? (currentRun.isLive ? "HTTP · LIVE RUN" : "HTTP · SAVED RUN") : "TRAINING · SAVED RUN";
  const baseNotice = currentRun.isLive ? "Live run. After completion, select the saved experiment to review its final metrics." : currentRun.type === "rabbitmq"
    ? "Historical view. These farm states and metrics come from the saved run."
    : currentRun.type === "architecture"
      ? currentRun.summaryType === "centralized_federated_matrix"
        ? currentRun.summaryScope === "expanded_budget_pilot"
          ? "Saved single-seed pilot. Centralized training, FedAvg, and FedProx share a test set."
          : currentRun.summaryScope === "optimizer_comparison"
          ? "Saved summary. The pooled CNN, FedAvg, and FedProx use matching data splits and seeds."
          : "Saved summary. The pooled baseline and federated HTTP runs are averaged over matching seeds."
        : `Historical view: ${currentRun.coordination} · this view describes a saved run on one computer.`
      : "Historical view. Metrics come from saved results.";
  const dropoutNotice = currentRun.status === "aborted"
    ? ` Worker dropout test. Round ${currentRun.failedRound} was aborted. Last committed version: ${currentRun.lastCommittedModelVersion}.` : "";
  const splitWarning = currentRun.duplicateStatus?.groupsAcrossSplits > 0
    ? ` This run has ${currentRun.duplicateStatus.groupsAcrossSplits} groups of identical images across splits. Use the deduplicated run to assess model quality.`
    : "";
  byId("source-notice").textContent = baseNotice + dropoutNotice + splitWarning;
  byId("nav-farm-count").textContent = currentRun.farms.length;
  renderOverview();
  renderExternalValidation();
  renderFarms();
  renderTraining();
  renderModels();
  renderModelSpreadLabels();
  renderSettings();
  setPage(currentPage);
}

function renderExternalValidation() {
  const panel = byId("external-validation-panel");
  const content = byId("external-validation-content");
  const result = dashboardData?.externalValidation;
  if (!result || result.status !== "complete") {
    panel.classList.add("hidden");
    return;
  }
  panel.classList.remove("hidden");
  const summary = result.acrossSeedSummary || {};
  const metric = (key, digits = 1, percentValue = false) => {
    const item = summary[key];
    if (!item || !Number.isFinite(Number(item.mean))) return "—";
    const scale = percentValue ? 100 : 1;
    const mean = (Number(item.mean) * scale).toFixed(digits);
    const sd = Number.isFinite(Number(item.population_sd))
      ? (Number(item.population_sd) * scale).toFixed(digits) : "—";
    return `${mean}${percentValue ? "%" : ""} ± ${sd}${percentValue ? "%" : ""}`;
  };
  const rows = result.models.map((model) => `<tr><td>${esc(model.name)}</td><td>${percent(model.accuracy, 2)}</td><td>${Number(model.macroF1).toFixed(4)}</td><td>${Number(model.ece).toFixed(4)}</td></tr>`).join("");
  content.innerHTML = `<div class="external-validation-summary"><div><span>Top-1 accuracy · 3 seeds</span><strong>${metric("accuracy_top1", 2, true)}</strong></div><div><span>Macro-F1 · 27 labels</span><strong>${metric("macro_f1_27_classes", 4)}</strong></div><div><span>ECE · 15 bins</span><strong>${metric("ece_top1_15_bins", 4)}</strong></div></div><div class="table-scroll"><table><thead><tr><th>Checkpoint</th><th>Accuracy</th><th>Macro-F1</th><th>ECE</th></tr></thead><tbody>${rows}</tbody></table></div><p class="external-validation-caveat">${number(result.imageCount)} external images · ${number(result.categoryCount)} mapped labels. ${esc(result.scopeNote)} These internet-sourced benchmark images are not a farm collection from our project.</p>`;
}

function latestParticipants() {
  if (currentRun.summaryType === "centralized_federated_matrix") return [];
  if (currentRun.type === "rabbitmq") return currentRun.rounds.at(-1)?.participants || [];
  if (currentRun.status === "aborted") return currentRun.rounds.at(-1)?.participants || [];
  return currentRun.farms.map((farm) => farm.id);
}

function renderKpis() {
  const participants = latestParticipants();
  const totalFarms = Math.max(currentRun.farms.length, 3);
  const test = currentRun.test || {};
  const lastRound = currentRun.rounds.at(-1);
  const duration = lastRound?.round_seconds;
  const gossipRun = currentRun.coordination === "Peer-to-peer ring gossip simulation";
  if (currentRun.summaryType === "centralized_federated_matrix") {
    const centralModel = currentRun.models.find((model) => model.name === "Centralized pooled") || {};
    const pilot = currentRun.summaryScope === "expanded_budget_pilot";
    const cards = [
      { label: pilot ? "Pilot seeds" : "Paired seeds", value: number(currentRun.seedCount), note: pilot ? "exploratory result" : `${number(currentRun.pairedRows)} seed and partition pairs`, icon: "↔", color: "#35d59c" },
      { label: "Federated rounds", value: number(currentRun.roundCount), note: currentRun.summaryScope === "optimizer_comparison" || pilot ? "per FedAvg or FedProx run" : "per HTTP run", icon: "↻", color: "#41c4d8" },
      { label: "Centralized test accuracy", value: percent(centralModel.accuracy), note: pilot ? "single run" : `mean · SD ${percent(centralModel.accuracySd)}`, icon: "⌁", color: "#6da7ff" },
      { label: "Methods compared", value: number(currentRun.models.length), note: currentRun.summaryScope === "optimizer_comparison" || pilot ? "centralized, FedAvg, and FedProx" : "centralized, fixed, and rotating", icon: "⇄", color: "#a996ff" },
    ];
    byId("kpi-grid").innerHTML = cards.map((card) => `<article class="kpi-card" style="--accent:${card.color}"><div class="kpi-top"><span>${esc(card.label)}</span><span class="kpi-icon">${card.icon}</span></div><div class="kpi-value">${esc(card.value)}</div><div class="kpi-note">${esc(card.note)}</div></article>`).join("");
    return;
  }
  const cards = [
    { label: currentRun.isLive ? "Farms online" : "Participating farms", value: `${currentRun.isLive ? currentRun.farms.filter((farm) => farm.online).length : participants.length} / ${totalFarms}`, note: currentRun.isLive ? "current process status" : currentRun.type === "rabbitmq" || currentRun.type === "architecture" ? "in the last saved round" : "in the saved sequential run", icon: "♧", color: "#35d59c" },
    { label: "Recorded rounds", value: number(currentRun.roundCount), note: currentRun.type === "rabbitmq" ? `${currentRun.rounds.filter((r) => r.status === "partial_quorum").length} rounds with partial quorum` : "local model updates", icon: "↻", color: "#41c4d8" },
    { label: currentRun.isLive ? "Validation accuracy" : "Test accuracy", value: percent(currentRun.isLive ? lastRound?.validation?.accuracy : test.accuracy), note: currentRun.isLive ? (lastRound?.validation ? "on the last committed round" : "waiting for a measured round") : `${number(test.samples)} samples · 39 classes`, icon: "⌁", color: "#6da7ff" },
    { label: gossipRun ? "Estimated model payload" : ["rabbitmq", "architecture"].includes(currentRun.type) ? "Communication payload" : "Saved checkpoints", value: ["rabbitmq", "architecture"].includes(currentRun.type) ? shortNumber(currentRun.payloadBytes) : number(currentRun.checkpoints.count), note: gossipRun ? "in-memory tensors only" : currentRun.type === "architecture" ? "measured HTTP body bytes" : currentRun.type === "rabbitmq" ? "serialized instructions and replies" : "local and global model states", icon: ["rabbitmq", "architecture"].includes(currentRun.type) ? "⇄" : "⎔", color: "#a996ff" },
  ];
  byId("kpi-grid").innerHTML = cards.map((card) => `<article class="kpi-card" style="--accent:${card.color}"><div class="kpi-top"><span>${esc(card.label)}</span><span class="kpi-icon">${card.icon}</span></div><div class="kpi-value">${esc(card.value)}</div><div class="kpi-note">${esc(card.note)}</div></article>`).join("");
}

function classSummary(farm) {
  const sorted = Object.entries(farm.classCounts || {}).sort((a, b) => b[1] - a[1]);
  const known = sorted.length;
  const total = farm.samples || sorted.reduce((sum, row) => sum + row[1], 0);
  return { sorted, known, total };
}

function miniLine(points, valueKey = "loss") {
  const values = (points || []).map((point) => Number(point[valueKey])).filter(Number.isFinite);
  if (values.length < 2) return `<div class="mini-empty">No saved local curve</div>`;
  const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const coords = values.map((value, i) => [4 + (i * 92 / (values.length - 1)), 25 - ((value - min) / span) * 18]);
  return `<svg class="mini-chart" viewBox="0 0 100 31" preserveAspectRatio="none" aria-label="Saved trend"><path d="${coords.map(([x,y],i) => `${i ? "L" : "M"}${x},${y}`).join(" ")}"/>${coords.map(([x,y])=>`<circle cx="${x}" cy="${y}" r="1.3"/>`).join("")}</svg>`;
}

function renderFarmCards(targetId, detail = false) {
  if (currentRun.summaryType === "centralized_federated_matrix") {
    byId(targetId).innerHTML = `<div class="no-data">This summary compares pooled and federated results by partition. Farm-level metrics are available in the diagnostics when recorded.</div>`;
    return;
  }
  const farms = currentRun.farms;
  const template = farms.map((farm, index) => {
    const summary = classSummary(farm);
    const tested = farm.test;
    const responded = currentRun.isLive ? farm.online : latestParticipants().includes(farm.id);
    const topClasses = summary.sorted.slice(0, 4);
    const strip = topClasses.map(([name, count]) => `<i title="${esc(name)}: ${number(count)}" style="width:${summary.total ? count / summary.total * 100 : 0}%"></i>`).join("");
    const testLabel = currentRun.type === "rabbitmq" ? "Global model · farm test slice" : "Local test accuracy";
    const testLine = tested ? `<div class="farm-stat-row" title="${number(tested.samples)} held-out images"><span>${testLabel}</span><strong>${percent(tested.accuracy)}</strong></div>` : `<div class="farm-stat-row"><span>Farm test data</span><strong>${currentRun.isLive ? "Available after final evaluation" : "Missing from this run"}</strong></div>`;
    const classesLine = `<div class="farm-stat-row"><span>Classes represented</span><strong>${number(summary.known)} / 39</strong></div>`;
    return `<article class="panel ${detail ? "farm-detail-card" : "farm-card"}">
      <div class="farm-title-row"><div class="farm-title"><span class="farm-glyph">${index === 0 ? "♧" : index === 1 ? "●" : "◉"}</span>${esc(farmName(farm.id))}</div><span class="micro-label">${esc(farm.id)}</span></div>
      <div class="farm-status ${responded ? "" : "offline"}"><i></i>${esc(farm.status || (responded ? "Participated in the run" : "No recorded response"))}</div>
      <div class="farm-stat-row"><span>Local training samples</span><strong>${number(farm.samples)}</strong></div>
      ${classesLine}${testLine}
      <div class="class-strip" aria-label="Local class distribution">${strip || "<i style='width:100%;opacity:.2'></i>"}</div>
      ${miniLine(farm.losses)}
      ${!detail ? `<button class="link-button" data-goto="farms">View details <span>→</span></button>` : `<div class="farm-stat-row"><span>Most recent local loss</span><strong>${farm.losses?.length ? Number(farm.losses.at(-1).loss).toFixed(4) : "No data"}</strong></div>`}
    </article>`;
  }).join("");
  byId(targetId).innerHTML = template || `<div class="no-data">No farm assignments are available for this run.</div>`;
}

function drawChart(targetId, legendId, series, valueKey, isPercent, caption) {
  const target = byId(targetId);
  const validSeries = (series || []).map((item) => ({ ...item, points: (item.points || []).filter((p) => Number.isFinite(Number(p[valueKey]))) })).filter((item) => item.points.length);
  byId(legendId).innerHTML = validSeries.map((item, i) => `<span class="legend-item"><i class="legend-swatch" style="background:${COLORS[i % COLORS.length]}"></i>${esc(methodName(item.name))}</span>`).join("");
  byId(targetId === "training-chart" ? "chart-caption" : "training-page-caption").textContent = caption;
  if (!validSeries.length) {
    target.innerHTML = `<div class="no-data">No training curve was saved for this run.</div>`;
    return;
  }
  const all = validSeries.flatMap((item) => item.points.map((p) => Number(p[valueKey])));
  let min = Math.min(...all), max = Math.max(...all);
  if (isPercent) { min = Math.min(0, min); max = Math.max(1, max); }
  else { const margin = (max - min || Math.abs(max) * .04 || .1) * .13; min -= margin; max += margin; }
  if (max === min) max += 1;
  const width = 760, height = targetId === "training-chart" ? 210 : 280;
  const pad = { l: 47, r: 15, t: 14, b: 29 }, innerW = width - pad.l - pad.r, innerH = height - pad.t - pad.b;
  const maxRound = Math.max(1, ...validSeries.flatMap((item) => item.points.map((p) => Number(p.round) || 0)));
  const x = (round) => pad.l + ((Number(round) - 1) / Math.max(1, maxRound - 1)) * innerW;
  const y = (value) => pad.t + ((max - value) / (max - min)) * innerH;
  const ticks = 4;
  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(caption)}">`;
  for (let i = 0; i <= ticks; i++) {
    const value = min + (max - min) * i / ticks, yy = y(value);
    svg += `<line class="chart-grid-line" x1="${pad.l}" x2="${width-pad.r}" y1="${yy}" y2="${yy}"/><text class="chart-axis" x="${pad.l-8}" y="${yy+3}" text-anchor="end">${isPercent ? `${Math.round(value*100)}%` : value.toFixed(2)}</text>`;
  }
  const rounds = [...new Set(validSeries.flatMap((item) => item.points.map((p) => Number(p.round))))].sort((a,b)=>a-b);
  rounds.forEach((round) => { const xx = x(round); svg += `<text class="chart-axis" x="${xx}" y="${height-7}" text-anchor="middle">${round}</text>`; });
  validSeries.forEach((item, i) => {
    const color = COLORS[i % COLORS.length];
    const coords = item.points.map((p) => [x(p.round), y(Number(p[valueKey]))]);
    svg += `<path class="chart-line" stroke="${color}" d="${coords.map(([xx,yy],j)=>`${j ? "L" : "M"}${xx},${yy}`).join(" ")}"/>`;
    svg += coords.map(([xx,yy])=>`<circle class="chart-point" cx="${xx}" cy="${yy}" r="3.2" fill="${color}"/>`).join("");
  });
  svg += `<text class="chart-axis" x="${width/2}" y="${height-1}" text-anchor="middle">Round</text></svg>`;
  target.innerHTML = svg;
}

function renderEvents() {
  byId("events-kicker").textContent = currentRun.isLive ? "LIVE ACTIVITY" : "SAVED ACTIVITY";
  byId("events-mode").textContent = currentRun.isLive ? "LIVE" : "ARCHIVE";
  byId("events-footnote").textContent = currentRun.isLive ? "Coordinator events update as each round progresses." : "These logs record events from the saved run.";
  let events = currentRun.events || [];
  if (!events.length && currentRun.rounds.length) {
    events = currentRun.rounds.map((round) => ({
      farm: "Coordinator",
      message: `Round ${round.round}: ${round.status || "recorded"}. ${round.participants?.length || round.client_training?.length || 0} farms and ${number(round.sample_count || 0)} accepted samples.`,
    }));
  }
  byId("event-list").innerHTML = events.length ? [...events].reverse().map((event, index) => `<div class="event-item"><span class="event-icon">${index === 0 ? "↗" : "·"}</span><div class="event-copy"><strong>${esc(event.message)}</strong><small>${esc(farmName(event.farm))}</small></div></div>`).join("") : `<div class="no-data">No worker events are available for this run.</div>`;
}

function renderClassDistribution() {
  const entries = Object.entries(currentRun.classCounts || {}).sort((a,b)=>b[1]-a[1]);
  if (!entries.length) {
    byId("class-distribution").innerHTML = `<div class="no-data">This run has no saved global class distribution.</div>`;
    return;
  }
  const total = entries.reduce((sum, row)=>sum+row[1],0);
  const visible = entries.length > 4
    ? [...entries.slice(0,3), [`Other ${entries.length - 3} classes`, entries.slice(3).reduce((sum,row)=>sum+row[1],0)]]
    : entries;
  const colors = ["#35d59c", "#6da7ff", "#ffbd58", "#fb7185"];
  let cumulative = 0;
  const stops = visible.map(([,count],i)=>{const start=cumulative/total*100;cumulative+=count;return `${colors[i]} ${start}% ${cumulative/total*100}%`;});
  byId("class-distribution").innerHTML = `<div class="donut" style="background:conic-gradient(${stops.join(",")})"><div class="donut-label"><strong>${number(total)}</strong><span>samples</span></div></div><div class="distribution-legend">${visible.map(([name,count],i)=>`<div class="dist-item"><i style="--dist-color:${colors[i]}"></i><span title="${esc(name)}">${esc(name.replaceAll("___", " · ").replaceAll("_", " "))}</span><strong>${(count/total*100).toFixed(1)}%</strong></div>`).join("")}<div class="panel-footnote">${number(entries.length)} of 39 classes represented</div></div>`;
}

function renderModelTable() {
  const pairedSummary = currentRun.summaryType === "centralized_federated_matrix";
  byId("model-table").innerHTML = currentRun.models.map((model,i)=>{
    const hasSpread = (value) => value !== null && value !== undefined && Number.isFinite(Number(value));
    const accuracy = pairedSummary && hasSpread(model.accuracySd)
      ? `${percent(model.accuracy)} +/- ${percent(model.accuracySd)}` : percent(model.accuracy);
    const macroF1 = Number.isFinite(Number(model.macroF1)) ? Number(model.macroF1).toFixed(4) : "-";
    const macroF1Value = pairedSummary && hasSpread(model.macroF1Sd) ? `${macroF1} +/- ${Number(model.macroF1Sd).toFixed(4)}` : macroF1;
    const stability = model.stability !== null && model.stability !== undefined
      && Number.isFinite(Number(model.stability))
      ? `${Number(model.stability).toFixed(5)} +/- ${model.stabilitySd !== null && model.stabilitySd !== undefined && Number.isFinite(Number(model.stabilitySd)) ? Number(model.stabilitySd).toFixed(5) : "n/a"}` : "-";
    return `<tr><td><span class="method-cell"><i class="method-dot" style="--method-color:${COLORS[i%COLORS.length]}"></i>${esc(methodName(model.name))}</span></td><td class="accuracy-cell">${accuracy}</td><td>${macroF1Value}</td><td>${number(model.samples)}</td><td>${stability}</td></tr>`;
  }).join("") || `<tr><td colspan="5">No saved model metrics.</td></tr>`;
}

function renderArchitectureDiagnostics() {
  const panel = byId("architecture-diagnostics");
  const optimizerSummary = currentRun.summaryType === "centralized_federated_matrix"
    && currentRun.summaryScope === "optimizer_comparison";
  const architectureSummary = currentRun.summaryType === "centralized_federated_matrix"
    && !optimizerSummary;
  const farms = currentRun.perFarmTest || [];
  const classes = currentRun.perClassRecall || [];
  panel.classList.toggle("hidden", !(optimizerSummary || architectureSummary)
    || (!farms.length && !classes.length));
  if (panel.classList.contains("hidden")) return;

  byId("diagnostics-heading").textContent = optimizerSummary
    ? "Farm and class results: FedAvg vs. FedProx"
    : "Stability and farm metrics";
  byId("farm-diagnostics-head").innerHTML = optimizerSummary
    ? "<tr><th>Farm</th><th>Mean test samples</th><th>FedAvg accuracy / macro-F1</th><th>FedProx accuracy / macro-F1</th></tr>"
    : "<tr><th>Farm</th><th>Samples per seed</th><th>Accuracy</th><th>Macro-F1</th></tr>";
  byId("class-diagnostics-head").innerHTML = optimizerSummary
    ? "<tr><th>Class</th><th>Mean test samples</th><th>FedAvg recall</th><th>FedProx recall</th></tr>"
    : "<tr><th>Class</th><th>Test samples per seed</th><th>Fixed recall</th><th>Rotating recall</th></tr>";
  byId("class-diagnostics-table").closest("details").querySelector("summary").textContent =
    `View per-class recall (${classes.length} classes)`;
  byId("diagnostics-seed-count").textContent = `${number(currentRun.seedCount)} seeds`;
  byId("diagnostics-definition").textContent = optimizerSummary
    ? `Farm and class metrics show the mean and sample SD across ${number(currentRun.seedCount)} seeds. The global comparison uses population SD. Farm metrics use subsets of a fixed, shared test set.`
    : currentRun.stabilityDefinition
      ? `SΔacc is the population standard deviation of round-to-round changes in validation accuracy. Results summarize the recorded seeds for ${currentRun.partition}.`
      : "No stability diagnostics were saved for this comparison.";
  const support = classes.find((row) => row.test_support_per_seed !== null
    && row.test_support_per_seed !== undefined)?.test_support_per_seed;
  byId("diagnostics-footnote").textContent = optimizerSummary
    ? `Farm metrics use subsets of the shared test set. Per-class recall uses an average of ${number(support)} examples per class and seed.`
    : `Farm metrics use subsets of the shared test set based on simulated partitions. Per-class recall uses ${number(support)} examples per class and seed.`;

  const formatMetric = (value, sd, percentValue, digits) => {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return "n/a";
    const scale = percentValue ? 100 : 1;
    const suffix = percentValue ? "%" : "";
    const spread = sd !== null && sd !== undefined && Number.isFinite(Number(sd))
      ? (Number(sd) * scale).toFixed(digits) : "n/a";
    return `${(Number(value) * scale).toFixed(digits)}${suffix} ± ${spread}${suffix}`;
  };
  byId("farm-diagnostics-table").innerHTML = farms.map((farm) => {
    if (optimizerSummary) {
      const avg = farm.models?.FedAvg || {};
      const prox = farm.models?.FedProx || {};
      return `<tr><td>${esc(farmName(farm.id))}</td><td>${number(farm.samplesMean)}</td><td>${formatMetric(avg.accuracy, avg.accuracySd, true, 2)} / ${formatMetric(avg.macroF1, avg.macroF1Sd, false, 4)}</td><td>${formatMetric(prox.accuracy, prox.accuracySd, true, 2)} / ${formatMetric(prox.macroF1, prox.macroF1Sd, false, 4)}</td></tr>`;
    }
    return `<tr><td>${esc(farmName(farm.id))}</td><td>${number(farm.samplesMin)}–${number(farm.samplesMax)}</td><td>${percent(farm.accuracy)} ± ${percent(farm.accuracySd)}</td><td>${Number(farm.macroF1).toFixed(4)} ± ${Number(farm.macroF1Sd).toFixed(4)}</td></tr>`;
  }).join("") || `<tr><td colspan="4">No farm metrics are available.</td></tr>`;

  byId("class-diagnostics-table").innerHTML = classes.map((row) => {
    const label = esc(row.class_name.replaceAll("___", " · ").replaceAll("_", " "));
    if (optimizerSummary) {
      const recall = (metric) => metric && metric.mean !== null && metric.mean !== undefined
        && Number.isFinite(Number(metric.mean))
        ? `${Number(metric.mean).toFixed(3)} ± ${metric.sample_sd !== null && metric.sample_sd !== undefined && Number.isFinite(Number(metric.sample_sd)) ? Number(metric.sample_sd).toFixed(3) : "n/a"}`
        : "n/a";
      return `<tr><td title="${esc(row.class_name)}">${label}</td><td>${number(row.test_support_per_seed)}</td><td>${recall(row.FedAvg)}</td><td>${recall(row.FedProx)}</td></tr>`;
    }
    return `<tr><td title="${esc(row.class_name)}">${label}</td><td>${number(row.test_support_per_seed)}</td><td>${Number(row.fixed.mean).toFixed(3)} ± ${Number(row.fixed.population_sd).toFixed(3)}</td><td>${Number(row.rotating.mean).toFixed(3)} ± ${Number(row.rotating.population_sd).toFixed(3)}</td></tr>`;
  }).join("") || `<tr><td colspan="4">No per-class recall was saved.</td></tr>`;
}
function renderOverview() {
  renderKpis();
  const aggregateSummary = currentRun.summaryType === "centralized_federated_matrix";
  byId("overview-grid").classList.toggle("aggregate-summary", aggregateSummary);
  byId("farm-overview-panel").classList.toggle("hidden", aggregateSummary);
  byId("class-distribution-panel").classList.toggle("hidden", aggregateSummary);
  byId("events-panel").classList.toggle("hidden", aggregateSummary);
  byId("chart-panel").classList.toggle("hidden", aggregateSummary);
  byId("model-panel").classList.toggle("hidden", aggregateSummary);
  byId("method-comparison-panel").classList.toggle("hidden", Boolean(currentRun.isLive));
  renderFarmCards("overview-farms");
  renderEvents();
  renderClassDistribution();
  renderModelTable();
  renderArchitectureDiagnostics();
  const metric = currentRun.type === "rabbitmq" ? "loss" : "accuracy";
  const series = currentRun.series;
  const caption = currentRun.type === "rabbitmq"
    ? "Local training loss reported by each worker."
    : "Validation accuracy by round from the saved JSON metrics.";
  byId("chart-title").textContent = currentRun.type === "rabbitmq" ? "Local loss by worker" : "Global validation accuracy";
  drawChart("training-chart", "chart-legend", series, metric, currentRun.type !== "rabbitmq", caption);
  const last = currentRun.rounds.at(-1);
  const accuracy = currentRun.test?.accuracy;
  const chance = currentRun.test?.samples && currentRun.test?.correct !== undefined ? ` · ${number(currentRun.test.correct)} correct test predictions` : "";
  byId("model-summary").innerHTML = [
    ["Algorithm", currentRun.type === "rabbitmq" ? runMethod(currentRun) : "Local comparison"],
    ...(currentRun.aggregationRule ? [["Aggregation", currentRun.aggregationRule === "equal_client" ? "Equal weight per farm" : "Sample-weighted"]] : []),
    [currentRun.isLive ? "Committed rounds" : "Saved round", last ? number(last.round) : number(currentRun.roundCount)],
    [currentRun.isLive ? "Validation accuracy" : "Test accuracy", percent(currentRun.isLive ? last?.validation?.accuracy : accuracy)],
    ["Model architecture", currentRun.architecture],
    ...(currentRun.coordination ? [["Coordination", currentRun.coordination]] : []),
    ["Model weights size", currentRun.modelBytes ? `${(currentRun.modelBytes/1048576).toFixed(2)} MB` : currentRun.isLive ? "Available after the run" : "Not available"],
    [currentRun.isLive ? "Global checkpoints" : "Checkpoints", number(currentRun.checkpoints.count)],
  ].map(([label,value])=>`<div class="model-info-row"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`).join("");
}

function renderFarms() {
  const aggregateSummary = currentRun.summaryType === "centralized_federated_matrix";
  if (aggregateSummary) {
    byId("farm-detail-grid").innerHTML = `<div class="no-data">The farm comparison uses subsets of the shared test set. See the diagnostics table on the Overview page.</div>`;
    byId("farm-class-caption").textContent = "Shared test set ? simulated partitions";
    byId("farm-heatmap").innerHTML = `<div class="no-data">Farm training distributions are available for individual runs.</div>`;
    return;
  }
  renderFarmCards("farm-detail-grid", true);
  const entries = Object.entries(currentRun.classCounts || {}).sort((a,b)=>a[0].localeCompare(b[0]));
  const max = Math.max(1,...currentRun.farms.flatMap((farm)=>Object.values(farm.classCounts || {})));
  byId("farm-class-caption").textContent = `${entries.length} classes · color scaled by sample count`;
  if (!entries.length) { byId("farm-heatmap").innerHTML = `<div class="no-data">This run has no saved class manifest.</div>`; return; }
  const farms = currentRun.farms;
  let html = `<div class="heatmap"><div class="heatmap-cell heatmap-head">Class</div>${farms.map(f=>`<div class="heatmap-cell heatmap-head">${esc(farmName(f.id))}</div>`).join("")}`;
  entries.forEach(([label])=>{
    html += `<div class="heatmap-cell heatmap-label" title="${esc(label)}">${esc(label.replaceAll("___"," · ").replaceAll("_"," "))}</div>`;
    farms.forEach((farm)=>{
      const count = farm.classCounts?.[label] || 0;
      const intensity = count / max;
      html += `<div class="heatmap-cell" title="${esc(farmName(farm.id))}: ${number(count)} images" style="background:rgba(53,212,155,${.07+intensity*.35})">${number(count)}</div>`;
    });
  });
  html += `</div>`;
  byId("farm-heatmap").innerHTML = html;
}

function renderTraining() {
  if (currentRun.summaryType === "centralized_federated_matrix") {
    const optimizerSummary = currentRun.summaryScope === "optimizer_comparison";
    byId("training-page-chart-title").textContent = optimizerSummary ? "Final metrics by method" : "Final metrics by architecture";
    byId("training-description").textContent = "The table and cards show the mean and population SD across paired seeds.";
    byId("chart-caption").textContent = "Training curves are available for individual runs.";
    byId("training-page-caption").textContent = "Metrics are averaged across saved paired runs.";
    byId("training-chart").innerHTML = `<div class="no-data">Training curves are available for individual runs.</div>`;
    byId("training-page-chart").innerHTML = `<div class="no-data">Training curves are available for individual runs.</div>`;
    byId("chart-legend").innerHTML = "";
    byId("training-page-legend").innerHTML = "";
    byId("round-table").innerHTML = `<tr><td colspan="7">See the model cards for means and standard deviations.</td></tr>`;
    return;
  }
  const metric = currentRun.type === "rabbitmq" ? "loss" : "accuracy";
  const caption = currentRun.type === "rabbitmq"
    ? "Local training losses recorded by the coordinator for the selected run."
    : "Validation accuracy at the recorded rounds for each model.";
  byId("training-page-chart-title").textContent = currentRun.type === "rabbitmq" ? "Local loss by farm" : "Validation accuracy by method";
  byId("training-description").textContent = currentRun.type === "rabbitmq"
    ? "The coordinator logs the rounds and losses. Durations were measured on one computer."
    : "Training curves come from this run's saved JSON results.";
  drawChart("training-page-chart", "training-page-legend", currentRun.series, metric, currentRun.type !== "rabbitmq", caption);
  byId("round-table").innerHTML = currentRun.rounds.length ? currentRun.rounds.map((row)=>{
    const participants = row.participants || (row.client_training || []).map((client)=>client.client_id);
    const status = row.status || "recorded";
    const aggregator = row.aggregator_id ? farmName(row.aggregator_id) : currentRun.coordination === "Fixed HTTP coordinator" ? "Fixed coordinator" : currentRun.type === "rabbitmq" ? "Coordinator" : "—";
    const roundBytes = row.estimated_payload_bytes ?? row.network_entity_body_bytes_total ?? row.http_entity_body_bytes;
    const payload = roundBytes ? shortNumber(roundBytes) : "—";
    const stateLabel = status === "partial_quorum" ? "Partial quorum" : status === "complete" ? "Complete" : status === "committed" ? "Committed" : status === "aborted" ? `Aborted${row.failed_farm ? ` · ${farmName(row.failed_farm)}` : ""}` : status;
    return `<tr><td>${number(row.round)}</td><td>${esc(aggregator)}</td><td>${esc(participants.map(farmName).join(", ") || "—")}</td><td>${number(row.sample_count || (row.client_training || []).reduce((s,c)=>s+(c.samples||0),0))}</td><td><span class="status-chip ${status === "partial_quorum" ? "partial" : status === "aborted" ? "failed" : ""}">${esc(stateLabel)}</span></td><td>${Number.isFinite(Number(row.round_seconds)) ? `${Number(row.round_seconds).toFixed(2)} s` : "—"}</td><td>${payload}</td></tr>`;
  }).join("") : `<tr><td colspan="7">No round details were saved for this run.</td></tr>`;
}

function renderModels() {
  byId("model-card-grid").innerHTML = currentRun.models.map((model,i)=>`<article class="panel model-card"><div class="panel-heading"><div><p class="section-kicker">${currentRun.type === "rabbitmq" ? "WORKER AGGREGATE" : "EVALUATED MODEL"}</p><h3>${esc(methodName(model.name))}</h3></div><span class="model-icon" style="color:${COLORS[i%COLORS.length]}">⎔</span></div><div class="model-card-metrics"><div><span>Test accuracy</span><strong>${percent(model.accuracy)}</strong></div><div><span>Macro-F1</span><strong>${Number.isFinite(Number(model.macroF1))?Number(model.macroF1).toFixed(4):"—"}</strong></div><div><span>Samples</span><strong>${number(model.samples)}</strong></div><div><span>Rounds</span><strong>${number(currentRun.roundCount)}</strong></div></div></article>`).join("") || `<div class="no-data">No model evaluation was saved.</div>`;
  byId("checkpoint-count").textContent = `${number(currentRun.checkpoints.count)} FILES`;
  byId("checkpoint-summary").innerHTML = [
    ["Round checkpoints", `${number(currentRun.checkpoints.count)} .ckpt files`],
    ["Total size", currentRun.checkpoints.bytes ? `${(currentRun.checkpoints.bytes / 1048576).toFixed(2)} MB` : "No files"],
    ["Exported weights", currentRun.modelBytes ? `${(currentRun.modelBytes / 1048576).toFixed(2)} MB` : "Not found"],
  ].map(([label,value])=>`<div class="checkpoint-tile"><strong>${esc(label)}</strong><small>${esc(value)}</small></div>`).join("");
}

function renderModelSpreadLabels() {
  if (currentRun.summaryType !== "centralized_federated_matrix") return;
  const cards = byId("model-card-grid").querySelectorAll(".model-card");
  currentRun.models.forEach((model, index) => {
    const card = cards[index];
    if (!card) return;
    const metricRows = card.querySelectorAll(".model-card-metrics > div");
    const accuracy = metricRows[0]?.querySelector("strong");
    const accuracyLabel = metricRows[0]?.querySelector("span");
    const macroF1 = metricRows[1]?.querySelector("strong");
    const macroF1Label = metricRows[1]?.querySelector("span");
    if (accuracy && accuracyLabel) {
      accuracy.textContent = `${percent(model.accuracy)} ± ${percent(model.accuracySd)}`;
      accuracyLabel.textContent = "Test accuracy · mean ± SD";
    }
    if (macroF1 && macroF1Label) {
      macroF1.textContent = `${Number(model.macroF1).toFixed(4)} ± ${Number(model.macroF1Sd).toFixed(4)}`;
      macroF1Label.textContent = "Macro-F1 · mean ± SD";
    }
  });
}

function renderSettings() {
  const config = currentRun.config || {};
  const farms = currentRun.farms.length;
  const audit = dashboardData?.datasetAudit || {};
  const items = [
    ["Algorithm", ["rabbitmq", "architecture"].includes(currentRun.type) ? methodName(currentRun.algorithm) : "Algorithms in the results file"],
    ["Partition", currentRun.partition],
    ["Architecture", currentRun.architecture],
    ["Configured farms", config.num_clients || farms],
    ["Rounds", config.rounds || currentRun.roundCount],
    ["Local epochs", config.local_epochs ?? "Missing from this run"],
    ["Input size", config.image_size ? `${config.image_size} × ${config.image_size} RGB` : "Missing from this run"],
    ["Optimizer", config.optimizer || "Missing from this run"],
    ["Learning rate", config.learning_rate ?? "Missing from this run"],
    ["FedProx μ", config.fedprox_mu ?? "Not applicable or missing"],
    ["Training limit", config.max_train_per_class ? `${config.max_train_per_class} per class` : "Missing from this run"],
    ["Seed", config.seed ?? "Missing from this run"],
    ["Local dataset", audit.image_count ? `${number(audit.image_count)} images · ${number(audit.class_count)} classes` : "Inventory not found"],
    ["Readable images (full audit)", audit.readable_image_count != null ? `${number(audit.readable_image_count)} / ${number(audit.image_count)}` : "Partial audit"],
    ["Exact duplicate groups", number(currentRun.duplicateStatus?.groupsInDataset)],
    ["Duplicate groups across splits", currentRun.duplicateStatus?.groupsAcrossSplits == null ? "Cannot calculate" : number(currentRun.duplicateStatus.groupsAcrossSplits)],
    ["Duplicate-safe splitting", currentRun.duplicateStatus?.groupedBeforeSplit ? "Yes · each group stays in one split" : currentRun.isLive ? "See dataset audit after the run" : "No · use the deduplicated run"],
    ["Execution environment", currentRun.type === "rabbitmq" ? "Separate worker processes on one computer" : "Local sequential run"],
    ["Dashboard broker connection", "None · read-only monitoring"],
  ];
  byId("config-grid").innerHTML = items.map(([label,value])=>`<div class="config-item"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`).join("");
  byId("source-path").textContent = currentRun.source;
}

function setPage(page) {
  if (!currentRun) return;
  currentPage = page;
  document.querySelectorAll(".page-content").forEach((section)=>section.classList.toggle("hidden", section.id !== `page-${page}`));
  document.querySelectorAll(".nav-item").forEach((button)=>button.classList.toggle("active", button.dataset.page === page));
  byId("page-eyebrow").textContent = PAGES[page][0];
  byId("page-title").textContent = PAGES[page][1];
}

const LIVE_LABELS = {
  starting: "starting", connecting: "connecting to the broker", waiting_for_workers: "waiting for farms",
  waiting_for_round: "ready · waiting for a round", broadcasting: "sending instructions",
  collecting_updates: "collecting updates", collecting: "collecting updates", training: "training locally",
  publishing: "sending weights", aggregating: "aggregating models", finished: "run finished",
  failed: "error", stopped: "stopped", not_started: "not started", ready: "ready",
  reported: "update ready", accepted: "update accepted", dropped: "disconnected (HTTP 503)",
  committed: "round committed",
  online: "process online",
};

function drawRoundMetric(id, series, format, bars = false, plannedRounds = 0) {
  const target = byId(id);
  const available = series.flatMap(({ points }) => points);
  if (!available.length) {
    target.innerHTML = '<div class="no-data">No measurements for this run.</div>';
    return;
  }
  const width = 490, height = 170, left = 44, right = 473, top = 12, bottom = 137;
  const firstRound = plannedRounds > 0 ? 1 : Math.min(...available.map((point) => point.round));
  const lastRound = Math.max(plannedRounds, ...available.map((point) => point.round));
  const range = lastRound - firstRound + 1;
  const step = (right - left) / range;
  const x = (round) => left + (round - firstRound + .5) * step;
  const peak = Math.max(...available.map((point) => point.value), .01);
  const order = 10 ** Math.floor(Math.log10(peak));
  const max = Math.ceil(peak * 1.08 / order * 2) * order / 2;
  const y = (value) => bottom - (bottom - top) * value / max;
  const title = target.previousElementSibling.textContent;
  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(title)} by round"><title>${esc(title)}</title>`;
  for (let i = 0; i <= 4; i++) {
    const value = max * i / 4, yy = y(value);
    svg += `<line class="chart-grid-line" x1="${left}" x2="${right}" y1="${yy}" y2="${yy}"/>`;
    svg += `<text class="chart-axis" x="${left - 7}" y="${yy + 3}" text-anchor="end">${format(value)}</text>`;
  }
  const tickStep = Math.max(1, Math.ceil(range / 10));
  for (let round = firstRound; round <= lastRound; round++) {
    if ((round - firstRound) % tickStep === 0 || round === lastRound) {
      svg += `<text class="chart-axis" x="${x(round)}" y="152" text-anchor="middle">${round}</text>`;
    }
  }
  for (const { points, color, name, dashed } of series) {
    if (bars) {
      const barWidth = Math.min(30, step * .68);
      svg += points.map(({ round, value }) => `<rect x="${x(round) - barWidth / 2}" y="${y(value)}" width="${barWidth}" height="${bottom - y(value)}" rx="2" fill="${color}"><title>Round ${round}: ${format(value)}</title></rect>`).join("");
      continue;
    }
    const path = points.map(({ round, value }, i) => `${i && points[i - 1].round === round - 1 ? "L" : "M"}${x(round)},${y(value)}`).join(" ");
    svg += `<path class="chart-line" stroke="${color}" ${dashed ? 'stroke-dasharray="6 4"' : ""} d="${path}"/>`;
    svg += points.map(({ round, value }) => `<circle class="chart-point" cx="${x(round)}" cy="${y(value)}" r="4" fill="${color}"><title>${esc(name)} · round ${round}: ${format(value)}</title></circle>`).join("");
  }
  svg += `<text class="chart-axis" x="${(left + right) / 2}" y="167" text-anchor="middle">Round</text></svg>`;
  const legend = series.length > 1 ? `<div class="chart-legend">${series.filter(({ points }) => points.length).map(({ name, color }) => `<span class="legend-item"><i class="legend-swatch" style="background:${color}"></i>${esc(name)}</span>`).join("")}</div>` : "";
  target.innerHTML = svg + legend;
}

function renderRoundMetrics() {
  const run = currentRun && ["rabbitmq", "architecture"].includes(currentRun.type) && !currentRun.summaryType
    ? currentRun : null;
  const rows = run?.rounds || [];
  const reference = run?.referenceRounds || [];
  const http = run?.type === "architecture";
  const key = JSON.stringify([run?.id, Boolean(run?.isLive), rows.length, reference.length]);
  if (key === lastPlotKey) return;
  lastPlotKey = key;
  byId("live-metrics-panel").classList.toggle("hidden", !run);
  if (!run) {
    for (const metric of ["global-accuracy", "global-loss", "farm-accuracy", "duration"]) {
      byId(`round-${metric}`).innerHTML = "";
    }
    byId("round-accuracy-current").textContent = "";
    byId("round-loss-current").textContent = "";
    return;
  }
  const planned = run.plannedRounds || 0;
  const points = (records, read) => records.map((row) => ({ round: row.round, value: read(row) }))
    .filter(({ round, value }) => Number.isFinite(round) && Number.isFinite(value));
  const series = (name, color, read) => ({ name, color, points: points(rows, read) });
  const rule = http ? "" : ruleName(run.aggregationRule);
  const globalSeries = (read, color) => [
    ...(reference.length ? [{ name: "Sample-weighted (completed)", color: "#a996ff", points: points(reference, read), dashed: true }] : []),
    series(rule || "Global", color, read),
  ];
  const accuracy = (row) => row.validation?.accuracy;
  const loss = (row) => row.validation?.loss;
  const accuracyPoints = points(rows, accuracy);
  const lastAccuracy = accuracyPoints.at(-1);
  const previousAccuracy = accuracyPoints.at(-2);
  const lastLoss = points(rows, loss).at(-1);
  const delta = lastAccuracy && previousAccuracy ? (lastAccuracy.value - previousAccuracy.value) * 100 : null;
  const change = delta == null ? "" : ` · ${delta > 0 ? "+" : ""}${delta.toFixed(2)} pp vs. previous round`;
  const progress = planned ? `${rows.length}/${planned}` : String(rows.length);
  byId("live-metrics-title").textContent = http ? "HTTP training by round" : "RabbitMQ training by round";
  byId("round-farm-title").textContent = http ? "Farm training loss" : "Farm training accuracy";
  byId("live-metrics-context").textContent = [run.isLive ? "Live run" : "Saved run", rule, `${progress} committed rounds`].filter(Boolean).join(" · ");
  byId("round-accuracy-current").textContent = lastAccuracy ? `Round ${lastAccuracy.round} · ${percent(lastAccuracy.value, 2)}${change}` : "Waiting for validation";
  byId("round-loss-current").textContent = lastLoss ? `Round ${lastLoss.round} · ${lastLoss.value.toFixed(4)}` : "Waiting for validation";
  drawRoundMetric("round-global-accuracy", globalSeries(accuracy, COLORS[0]), (value) => percent(value), false, planned);
  drawRoundMetric("round-global-loss", globalSeries(loss, COLORS[4]), (value) => value.toFixed(2), false, planned);
  drawRoundMetric("round-farm-accuracy", ["farm-1", "farm-2", "farm-3"].map((farm, i) =>
    series(farmName(farm), COLORS[i], (row) => http ? row.accepted_client_losses?.[farm] : row.accepted_client_accuracy?.[farm])),
    http ? (value) => value.toFixed(2) : (value) => percent(value), false, planned);
  drawRoundMetric("round-duration", [series("Duration", COLORS[3], (row) => row.round_seconds)], (value) => `${value.toFixed(1)} s`, true, planned);
}

function renderLiveNetwork(coordinator, workers) {
  const http = coordinator.transport === "http";
  const rotating = coordinator.stage === "rotating";
  const hub = byId("network-hub");
  byId("live-network").classList.toggle("http-network", http);
  hub.classList.toggle("hidden", !http);
  if (http) {
    const leader = coordinator.aggregator_id;
    const version = coordinator.last_committed_version ?? 0;
    const next = coordinator.round_metrics?.at(-1)?.next_aggregator_id;
    const handoff = coordinator.run_active && coordinator.phase === "committed" && next;
    const role = rotating ? (leader ? `${farmName(leader)} leads this round` : "Waiting for the first aggregator")
      : "Fixed coordinator";
    const phase = rotating ? (handoff ? `Passing v${version} to ${farmName(next)}` : "Peer-to-peer HTTP")
      : "Dedicated server process";
    hub.innerHTML = `<div class="network-controller ${rotating ? "network-peer-role" : ""}">
      <div class="network-machine" aria-hidden="true"></div><div><strong>${esc(role)}</strong><small>${esc(phase)}</small></div>
      <span class="network-version" aria-label="Model version">${version ? `Committed v${version}` : "Initial v0"}</span></div>`;
  }

  const markup = workers.map((worker) => {
    const online = worker.process_alive && !["finished", "stopped", "failed"].includes(worker.status);
    const busy = online && ["training", "publishing"].includes(worker.phase);
    const dropped = worker.phase === "dropped";
    const failed = dropped || worker.phase === "failed";
    const accepted = worker.phase === "accepted";
    const leader = worker.farm_id === coordinator.aggregator_id;
    const state = (online || failed || (http && accepted)) ? (LIVE_LABELS[worker.phase || worker.status] || worker.status) :
      { failed: "Connection error", stopped: "Stopped", finished: "Run finished" }[worker.status] || "No active process";
    const round = worker.round ? ` · round ${number(worker.round)}` :
      worker.last_completed_round ? ` · last completed round ${number(worker.last_completed_round)}` : "";
    const text = worker.event || `${state}${round}`;
    const epoch = http && !failed && Number.isInteger(worker.epoch) && Number.isInteger(worker.local_epochs) && worker.local_epochs > 0;
    const progress = epoch ? `<span class="network-epoch">Epoch ${worker.epoch}/${worker.local_epochs}</span>
      <progress aria-label="Completed local epochs for ${esc(farmName(worker.farm_id))}" value="${worker.epoch}" max="${worker.local_epochs}"></progress>` : "";
    const name = farmName(worker.farm_id);
    const heading = http ? `${name}${leader ? " · Aggregator" : ""}` : `${name} · ${state}`;
    const card = `<div class="live-worker ${online ? "online" : failed || worker.status === "stopped" ? "offline" : ""} ${busy ? "busy" : ""} ${leader ? "leader" : ""}"><i></i><div class="live-worker-copy"><strong>${esc(heading)}</strong><span title="${esc(text)}">${esc(http ? state : text)}</span>${progress}</div></div>`;
    if (!http) return card;
    const returned = accepted || worker.phase === "reported";
    const flow = failed ? "interrupted" : returned ? "returned" : busy ? "instructed" : "idle";
    const message = failed ? (dropped ? "HTTP 503" : "Link failed")
      : leader ? "Local fit" : accepted ? "↑ FitRes accepted" : returned ? "↑ FitRes ready"
        : busy ? "↓ FitIns delivered" : "↕ HTTP";
    return `<div class="network-lane"><div class="network-wire ${flow}"><span>${esc(message)}</span></div>${card}</div>`;
  }).join("");
  const list = byId("live-workers");
  if (list.innerHTML !== markup) list.innerHTML = markup;
}

async function refreshLiveStatus() {
  if (livePollPending) return;
  livePollPending = true;
  try {
    const response = await fetch("/api/live", { cache: "no-store", signal: AbortSignal.timeout(4000) });
    if (!response.ok) throw new Error("Live status unavailable");
    const data = await response.json();
    const recordedCoordinator = data.coordinator || {};
    const coordinator = recordedCoordinator.run_active ? recordedCoordinator : {};
    const isOnline = (worker) => Boolean(worker.process_alive) && !["finished", "stopped", "failed"].includes(worker.status);
    const liveWorkers = data.workers || [];
    const workers = coordinator.run_active ? liveWorkers : liveWorkers.map((worker) => ({
      farm_id: worker.farm_id,
      process_alive: isOnline(worker),
      phase: isOnline(worker) ? "online" : "offline",
      event: isOnline(worker) ? "Worker heartbeat received" : "Waiting for a farm process",
    }));
    const nextActiveRun = data.active_run || null;
    const changedRun = nextActiveRun?.runId !== activeRun?.runId;
    if (changedRun && nextActiveRun) archivedRun = null;
    activeRun = nextActiveRun;
    if (changedRun) renderRunPicker();
    const signature = JSON.stringify(activeRun);
    if (signature !== activeRunSignature) {
      activeRunSignature = signature;
      if (!archivedRun) showSelectedRun();
    }
    byId("connection-label").textContent = "Local status and results";
    const activeWorkers = workers.filter(isOnline).length;
    const waitingForFarms = coordinator.run_active && coordinator.phase === "waiting_for_workers";
    const http = coordinator.transport === "http";
    byId("live-title").textContent = http ? `${coordinator.experiment === "dropout" ? "HTTP farm dropout" : "HTTP topology comparison"} · ${coordinator.coordination}` : "Live status";
    byId("live-coordinator-label").textContent = http ? "Phase" : "Coordinator";
    const pill = byId("live-pill");
    pill.classList.toggle("full", workers.length > 0 && activeWorkers === workers.length);
    pill.classList.toggle("warning", activeWorkers < workers.length);
    pill.querySelector("span").textContent = `${activeWorkers}/${workers.length || 3} farms online`;
    const phase = http && coordinator.phase === "failed" ? "round aborted"
      : LIVE_LABELS[coordinator.phase] || "Waiting for an experiment";
    byId("live-coordinator").textContent = phase;
    byId("live-round-label").textContent = waitingForFarms ? "Planned rounds" : "Current round";
    byId("live-quorum-label").textContent = waitingForFarms ? "Ready farms" : http ? "Updates accepted" : "Current quorum";
    byId("live-round").textContent = waitingForFarms ? number(coordinator.total_rounds) : coordinator.run_id
      ? `${number(coordinator.round || 0)} / ${number(coordinator.total_rounds || 0)}` : "—";
    byId("live-quorum").textContent = waitingForFarms
      ? `${(coordinator.ready_farms || []).length} / ${number(coordinator.quorum)}` : coordinator.run_id
      ? `${(coordinator.accepted_farms || []).length} / ${number(coordinator.quorum || 0)}` : "—";
    const event = byId("live-event");
    event.textContent = (coordinator.event || "Waiting for an experiment.") + (http && coordinator.phase === "failed"
      ? ` · Last committed version ${coordinator.last_committed_version}` : "");
    event.title = event.textContent;
    renderLiveNetwork(coordinator, workers);
    const directory = data.results_root ? ` · Watching ${data.results_root}` : "";
    byId("live-updated").textContent = `Checked ${new Date(data.generated_at).toLocaleTimeString("en-US")}${directory}`;
    const savedNewRun = recordedCoordinator.results_saved
      || (recordedCoordinator.phase === "finished" && recordedCoordinator.result_file);
    if (savedNewRun && recordedCoordinator.run_id && recordedCoordinator.run_id !== lastSyncedLiveRunId) {
      lastSyncedLiveRunId = recordedCoordinator.run_id;
      await loadArtifacts();
    }
  } catch (_) {
    byId("live-updated").textContent = "Live status unavailable. Reconnecting…";
  } finally {
    livePollPending = false;
  }
}

function wireInteractions() {
  document.querySelectorAll(".nav-item").forEach((button)=>button.addEventListener("click",()=>setPage(button.dataset.page)));
  document.addEventListener("click",(event)=>{
    const target = event.target.closest("[data-goto]");
    if (target) setPage(target.dataset.goto);
  });
  byId("run-select").addEventListener("change",(event)=>{
    archivedRun = event.target.value === "live" ? null : dashboardData?.runs?.[Number(event.target.value)] || null;
    showSelectedRun();
  });
  byId("refresh-button").addEventListener("click", () => loadArtifacts());
  byId("retry-button").addEventListener("click", () => loadArtifacts());
  byId("download-button").addEventListener("click",()=>{
    if (!currentRun || currentRun.isLive) return;
    const blob = new Blob([JSON.stringify(currentRun,null,2)],{type:"application/json"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `${currentRun.type}-${currentRun.runId || "experiment"}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  });
}

wireInteractions();
loadArtifacts();
refreshLiveStatus();
window.setInterval(refreshLiveStatus, 1000);
