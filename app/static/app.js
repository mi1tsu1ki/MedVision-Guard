const state = {
  models: [],
  selectedFile: null,
  selectedSampleId: null,
};

const els = {
  gpuPill: document.getElementById("gpu-pill"),
  ollamaPill: document.getElementById("ollama-pill"),
  modelSelect: document.getElementById("model-select"),
  modelMeta: document.getElementById("model-meta"),
  thresholdSlider: document.getElementById("threshold-slider"),
  thresholdVal: document.getElementById("threshold-val"),
  mcSlider: document.getElementById("mc-slider"),
  mcVal: document.getElementById("mc-val"),
  vlmToggle: document.getElementById("vlm-toggle"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  pickFileBtn: document.getElementById("pick-file-btn"),
  fileName: document.getElementById("file-name"),
  samplesGrid: document.getElementById("samples-grid"),
  refreshSamplesBtn: document.getElementById("refresh-samples-btn"),
  runBtn: document.getElementById("run-btn"),
  emptyState: document.getElementById("empty-state"),
  resultContent: document.getElementById("result-content"),
  decisionBanner: document.getElementById("decision-banner"),
  decisionTag: document.getElementById("decision-tag"),
  decisionTitle: document.getElementById("decision-title"),
  predLabelZh: document.getElementById("pred-label-zh"),
  gtBadge: document.getElementById("gt-badge"),
  mConf: document.getElementById("m-conf"),
  mUnc: document.getElementById("m-unc"),
  mEnt: document.getElementById("m-ent"),
  mBald: document.getElementById("m-bald"),
  imgInput: document.getElementById("img-input"),
  imgCam: document.getElementById("img-cam"),
  camStats: document.getElementById("cam-stats"),
  probsBars: document.getElementById("probs-bars"),
  vlmSection: document.getElementById("vlm-section"),
  vlmMeta: document.getElementById("vlm-meta"),
  vlmText: document.getElementById("vlm-text"),
};

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "benchmark") {
        loadBenchmarks();
      }
    });
  });
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    els.gpuPill.textContent = data.device === "cuda" ? `GPU: ${data.gpu_name}` : "运行设备: CPU";
    els.gpuPill.className = `pill ${data.device === "cuda" ? "pill-ok" : "pill-muted"}`;

    if (data.ollama && data.ollama.available && data.ollama.vlm_ready) {
      els.ollamaPill.textContent = `VLM 就绪: ${data.ollama.selected_vlm}`;
      els.ollamaPill.className = "pill pill-ok";
    } else if (data.ollama && data.ollama.available) {
      els.ollamaPill.textContent = "Ollama 在线 (未检测到 Qwen2.5-VL)";
      els.ollamaPill.className = "pill pill-muted";
    } else {
      els.ollamaPill.textContent = "Ollama 离线 (可独立运行纯视觉筛查)";
      els.ollamaPill.className = "pill pill-muted";
    }
  } catch (err) {
    els.gpuPill.textContent = "服务状态未知";
  }
}

async function loadModels() {
  const res = await fetch("/api/models");
  const data = await res.json();
  state.models = data.models || [];
  els.modelSelect.innerHTML = "";

  if (state.models.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "尚未发现训练好的模型权重";
    els.modelSelect.appendChild(opt);
    els.modelMeta.textContent = "请先运行 scripts/run_experiments.py 训练模型。";
    return;
  }

  state.models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.run_name;
    const f1Text = m.macro_f1 != null ? ` | F1 ${(m.macro_f1 * 100).toFixed(1)}%` : "";
    opt.textContent = `${m.dataset || ""} · ${m.arch || m.run_name}${f1Text}`;
    els.modelSelect.appendChild(opt);
  });

  const preferred = state.models.find((m) => m.run_name.includes("dermamnist_convnext_tiny"));
  if (preferred) {
    els.modelSelect.value = preferred.run_name;
  }
  onModelChange();
}

function onModelChange() {
  const selected = state.models.find((m) => m.run_name === els.modelSelect.value);
  if (!selected) return;

  if (selected.recommended_threshold != null) {
    const tau = Number(selected.recommended_threshold).toFixed(2);
    els.thresholdSlider.value = tau;
    els.thresholdVal.textContent = tau;
  }

  const acc = selected.accuracy != null ? `${(selected.accuracy * 100).toFixed(2)}%` : "-";
  const f1 = selected.macro_f1 != null ? `${(selected.macro_f1 * 100).toFixed(2)}%` : "-";
  const ece = selected.ece_after != null ? `${selected.ece_after.toFixed(4)}` : "-";
  const temp = selected.temperature != null ? `${selected.temperature.toFixed(3)}` : "-";
  els.modelMeta.textContent = `测试集 Acc: ${acc} | Macro-F1: ${f1} | 校准 ECE: ${ece} (T=${temp})`;
  loadSamples(selected.dataset);
}

async function loadSamples(dataset) {
  const query = dataset ? `?dataset=${encodeURIComponent(dataset)}` : "";
  const res = await fetch(`/api/samples${query}`);
  const data = await res.json();
  const samples = data.samples || [];
  els.samplesGrid.innerHTML = "";

  if (samples.length === 0) {
    els.samplesGrid.innerHTML = "<small style='grid-column:1/-1;color:#607086'>暂无内置示例，可直接拖拽上传图片。</small>";
    return;
  }

  samples.forEach((s) => {
    const tile = document.createElement("div");
    tile.className = "sample-tile";
    tile.title = `${s.label_zh}`;
    const img = document.createElement("img");
    img.src = `/api/sample-image/${encodeURIComponent(s.id)}`;
    img.alt = s.id;
    const cap = document.createElement("span");
    cap.textContent = s.label_zh.split("(")[0].trim();
    tile.appendChild(img);
    tile.appendChild(cap);

    tile.addEventListener("click", () => {
      document.querySelectorAll(".sample-tile").forEach((t) => t.classList.remove("selected"));
      tile.classList.add("selected");
      state.selectedSampleId = s.id;
      state.selectedFile = null;
      els.fileName.textContent = `已选内置样本: ${s.id}`;
      els.runBtn.disabled = false;
      runScreening();
    });

    els.samplesGrid.appendChild(tile);
  });
}

function setupInputs() {
  els.modelSelect.addEventListener("change", onModelChange);
  els.thresholdSlider.addEventListener("input", () => {
    els.thresholdVal.textContent = Number(els.thresholdSlider.value).toFixed(2);
  });
  els.mcSlider.addEventListener("input", () => {
    els.mcVal.textContent = els.mcSlider.value;
  });
  els.pickFileBtn.addEventListener("click", () => els.fileInput.click());

  els.fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) selectUploadedFile(file);
  });

  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) selectUploadedFile(file);
  });

  els.refreshSamplesBtn.addEventListener("click", () => {
    const selected = state.models.find((m) => m.run_name === els.modelSelect.value);
    loadSamples(selected ? selected.dataset : null);
  });

  els.runBtn.addEventListener("click", runScreening);
}

function selectUploadedFile(file) {
  document.querySelectorAll(".sample-tile").forEach((t) => t.classList.remove("selected"));
  state.selectedFile = file;
  state.selectedSampleId = null;
  els.fileName.textContent = `已上传: ${file.name}`;
  els.runBtn.disabled = false;
}

async function runScreening() {
  if (!state.selectedFile && !state.selectedSampleId) return;
  els.runBtn.disabled = true;
  els.runBtn.textContent = "正在计算不确定性与 Grad-CAM...";

  const form = new FormData();
  if (state.selectedFile) {
    form.append("file", state.selectedFile);
  } else {
    form.append("sample_id", state.selectedSampleId);
  }
  if (els.modelSelect.value) {
    form.append("run_name", els.modelSelect.value);
  }
  form.append("uncertainty_threshold", els.thresholdSlider.value);
  form.append("mc_passes", els.mcSlider.value);
  form.append("with_vlm", els.vlmToggle.checked ? "true" : "false");

  try {
    const res = await fetch("/api/screen", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json();
      alert(err.detail || "分析失败");
      return;
    }
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    alert(`请求失败: ${err}`);
  } finally {
    els.runBtn.disabled = false;
    els.runBtn.textContent = "执行不确定性筛查与热力图分析";
  }
}

function renderResult(data) {
  els.emptyState.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  els.decisionBanner.className = "decision-banner";
  if (data.decision_status === "CLINICIAN_REVIEW") {
    els.decisionBanner.classList.add("danger");
  } else if (data.decision_status === "HIGH_RISK_ALERT") {
    els.decisionBanner.classList.add("warn");
  } else {
    els.decisionBanner.classList.add("ok");
  }

  els.decisionTag.textContent = data.decision_status;
  els.decisionTitle.textContent = data.decision_text_zh;
  els.predLabelZh.textContent = data.predicted_label_zh;

  if (data.ground_truth) {
    const correct = data.ground_truth.index === data.predicted_index;
    els.gtBadge.classList.remove("hidden");
    els.gtBadge.textContent = `真实标注: ${data.ground_truth.label_zh} (${correct ? "✓ 命中" : "✗ 偏差"})`;
  } else {
    els.gtBadge.classList.add("hidden");
  }

  els.mConf.textContent = `${(data.confidence * 100).toFixed(1)}%`;
  els.mUnc.textContent = `${data.combined_uncertainty.toFixed(3)} / τ=${data.uncertainty_threshold.toFixed(2)}`;
  els.mEnt.textContent = data.entropy_norm.toFixed(3);
  els.mBald.textContent = data.bald_mi.toFixed(4);

  els.imgInput.src = `data:image/png;base64,${data.input_preview_b64}`;
  els.imgCam.src = `data:image/png;base64,${data.gradcam_overlay_b64}`;
  const area = (data.gradcam_stats.high_attention_area_ratio * 100).toFixed(1);
  const peak = data.gradcam_stats.peak_xy;
  els.camStats.textContent = `高关注占比 ${area}% · 峰值 (${peak[0]}, ${peak[1]})`;

  els.probsBars.innerHTML = "";
  data.probabilities.forEach((p) => {
    const item = document.createElement("div");
    item.className = "prob-item";
    const pct = (p.probability * 100).toFixed(2);
    const riskBadge = p.is_high_risk ? '<span class="risk-tag">[高危关注]</span>' : "";
    item.innerHTML = `
      <div class="prob-label">
        <span>${p.label_zh}${riskBadge}</span>
        <strong>${pct}%</strong>
      </div>
      <div class="prob-track">
        <div class="prob-fill ${p.is_high_risk ? "high-risk" : ""}" style="width: ${pct}%"></div>
      </div>
    `;
    els.probsBars.appendChild(item);
  });

  if (data.vlm_report) {
    els.vlmSection.classList.remove("hidden");
    if (data.vlm_report.ok) {
      els.vlmMeta.textContent = `模型: ${data.vlm_report.model} · 耗时 ${data.vlm_report.elapsed_seconds.toFixed(1)}s`;
      els.vlmText.textContent = data.vlm_report.report;
    } else {
      els.vlmMeta.textContent = `模型: ${data.vlm_report.model} (降级状态)`;
      els.vlmText.textContent = data.vlm_report.error;
    }
  } else {
    els.vlmSection.classList.add("hidden");
  }
}

async function loadBenchmarks() {
  const res = await fetch("/api/metrics");
  const data = await res.json();

  const runsBody = document.querySelector("#runs-table tbody");
  runsBody.innerHTML = "";
  (data.runs || []).forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><code>${r.run_name}</code></td>
      <td>${r.dataset}</td>
      <td>${(r.calibrated.accuracy * 100).toFixed(2)}%</td>
      <td>${(r.calibrated.macro_f1 * 100).toFixed(2)}%</td>
      <td>${r.calibrated.roc_auc.toFixed(4)}</td>
      <td>${r.ece_before.toFixed(4)} → <strong>${r.ece_after.toFixed(4)}</strong></td>
      <td>${r.selective.aurc.toFixed(4)}</td>
      <td><strong>${(r.selective.accuracy_at_15pct_rejection * 100).toFixed(2)}%</strong></td>
    `;
    runsBody.appendChild(tr);
  });

  const vlmBody = document.querySelector("#vlm-table tbody");
  vlmBody.innerHTML = "";
  (data.vlm_benchmarks || []).forEach((v) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${v.dataset}</td>
      <td>${v.subset_size}</td>
      <td>${v.domain_model.arch}</td>
      <td>${(v.domain_model.accuracy * 100).toFixed(1)}% / ${(v.domain_model.macro_f1 * 100).toFixed(1)}%</td>
      <td>${v.vlm_model.model_name}</td>
      <td>${(v.vlm_model.accuracy * 100).toFixed(1)}% / ${(v.vlm_model.macro_f1_valid * 100).toFixed(1)}%</td>
      <td>${(v.domain_model.mean_latency_seconds * 1000).toFixed(1)}ms vs ${v.vlm_model.mean_latency_seconds.toFixed(2)}s</td>
    `;
    vlmBody.appendChild(tr);
  });
}

setupTabs();
setupInputs();
loadHealth();
loadModels();
