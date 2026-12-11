const HIGH_RISK_HINTS = ["光化性角化", "基底细胞癌", "黑色素瘤", "肺炎"];
const ARCH_SHORT = {
  resnet50: "ResNet50",
  densenet121: "DenseNet121",
  convnext_tiny: "ConvNeXt",
};
const LOSS_SHORT = {
  ce: "CE",
  weighted_ce: "WCE",
  focal: "Focal",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const state = {
  models: [],
  currentDataset: null,
  selectedVlm: "qwen2.5vl:7b",
  selectedFile: null,
  selectedSampleId: null,
  recommendedTau: 0.287,
  autoBooted: false,
  history: [],
  activeHistoryId: null,
  lastResult: null,
  currentLabel: "",
  screenSeq: 0,
  samplesSeq: 0,
  activeScreenController: null,
};

const els = {
  gpuPill: document.getElementById("gpu-pill"),
  ollamaPill: document.getElementById("ollama-pill"),
  hardwareBanner: document.getElementById("hardware-banner"),
  vlmToggleDesc: document.getElementById("vlm-toggle-desc"),
  modelSelect: document.getElementById("model-select"),
  modelMeta: document.getElementById("model-meta"),
  thresholdSlider: document.getElementById("threshold-slider"),
  thresholdVal: document.getElementById("threshold-val"),
  resetTauBtn: document.getElementById("reset-tau-btn"),
  mcSlider: document.getElementById("mc-slider"),
  mcVal: document.getElementById("mc-val"),
  vlmToggle: document.getElementById("vlm-toggle"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  pickFileBtn: document.getElementById("pick-file-btn"),
  fileName: document.getElementById("file-name"),
  samplesCount: document.getElementById("samples-count"),
  samplesGrid: document.getElementById("samples-grid"),
  refreshSamplesBtn: document.getElementById("refresh-samples-btn"),
  runBtn: document.getElementById("run-btn"),
  historyBar: document.getElementById("history-bar"),
  historyStrip: document.getElementById("history-strip"),
  emptyState: document.getElementById("empty-state"),
  resultContent: document.getElementById("result-content"),
  decisionBanner: document.getElementById("decision-banner"),
  decisionIcon: document.getElementById("decision-icon"),
  decisionTag: document.getElementById("decision-tag"),
  latencyBadge: document.getElementById("latency-badge"),
  decisionTitle: document.getElementById("decision-title"),
  predLabelZh: document.getElementById("pred-label-zh"),
  gtBadge: document.getElementById("gt-badge"),
  mConf: document.getElementById("m-conf"),
  mUnc: document.getElementById("m-unc"),
  mEnt: document.getElementById("m-ent"),
  mBald: document.getElementById("m-bald"),
  gateGaugeSummary: document.getElementById("gate-gauge-summary"),
  gateAcceptZone: document.getElementById("gate-accept-zone"),
  gateTauMarker: document.getElementById("gate-tau-marker"),
  gateTauLabel: document.getElementById("gate-tau-label"),
  gateUPin: document.getElementById("gate-u-pin"),
  imgInput: document.getElementById("img-input"),
  imgCamBase: document.getElementById("img-cam-base"),
  imgCam: document.getElementById("img-cam"),
  camTitle: document.getElementById("cam-title"),
  camStats: document.getElementById("cam-stats"),
  camOpacitySlider: document.getElementById("cam-opacity-slider"),
  camOpacityVal: document.getElementById("cam-opacity-val"),
  probsBars: document.getElementById("probs-bars"),
  vlmInvite: document.getElementById("vlm-invite"),
  vlmInviteModel: document.getElementById("vlm-invite-model"),
  triggerVlmBtn: document.getElementById("trigger-vlm-btn"),
  vlmSection: document.getElementById("vlm-section"),
  vlmMeta: document.getElementById("vlm-meta"),
  vlmText: document.getElementById("vlm-text"),
  benchKpiRow: document.getElementById("bench-kpi-row"),
  multiseedCard: document.getElementById("multiseed-card"),
  multiseedSubtitle: document.getElementById("multiseed-subtitle"),
  figuresCard: document.getElementById("figures-card"),
  figuresGallery: document.getElementById("figures-gallery"),
  lightbox: document.getElementById("lightbox"),
  lightboxTitle: document.getElementById("lightbox-title"),
  lightboxImg: document.getElementById("lightbox-img"),
  lightboxClose: document.getElementById("lightbox-close"),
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
    const hw = data.hardware || {};
    if (data.device === "cuda") {
      const vramGb = hw.vram_total_mb ? ` (${(hw.vram_total_mb / 1024).toFixed(1)} GB)` : "";
      els.gpuPill.textContent = `GPU: ${data.gpu_name}${vramGb}`;
      els.gpuPill.className = "pill pill-ok";
    } else if (data.device === "mps") {
      const ramGb = hw.unified_memory_mb ? ` (${Math.round(hw.unified_memory_mb / 1024)} GB)` : "";
      els.gpuPill.textContent = `Apple MPS: ${data.gpu_name}${ramGb}`;
      els.gpuPill.className = "pill pill-ok";
    } else {
      els.gpuPill.textContent = `运行设备: ${data.gpu_name || "CPU"} (${hw.cpu_count || "-"} 线程)`;
      els.gpuPill.className = "pill pill-muted";
    }

    if (hw.reason_zh && els.hardwareBanner) {
      els.hardwareBanner.textContent = `硬件自适应：${hw.reason_zh}`;
    }
    if (hw.recommended_mc_passes) {
      els.mcSlider.value = hw.recommended_mc_passes;
      els.mcVal.textContent = String(hw.recommended_mc_passes);
    }

    if (data.ollama && data.ollama.selected_vlm) {
      state.selectedVlm = data.ollama.selected_vlm;
    }
    if (els.vlmInviteModel) {
      els.vlmInviteModel.textContent = state.selectedVlm;
    }

    if (data.ollama && data.ollama.available && data.ollama.vlm_ready) {
      els.ollamaPill.textContent = `VLM 自动匹配: ${data.ollama.selected_vlm}`;
      els.ollamaPill.className = "pill pill-ok";
      if (els.vlmToggleDesc && data.ollama.match_reason_zh) {
        els.vlmToggleDesc.textContent = data.ollama.match_reason_zh;
      }
    } else if (data.ollama && data.ollama.available) {
      els.ollamaPill.textContent = "Ollama 在线 (未检测到视觉模型)";
      els.ollamaPill.className = "pill pill-muted";
      if (els.vlmToggleDesc && data.ollama.match_reason_zh) {
        els.vlmToggleDesc.textContent = data.ollama.match_reason_zh;
      }
    } else {
      els.ollamaPill.textContent = "Ollama 离线 (纯视觉独立可用)";
      els.ollamaPill.className = "pill pill-muted";
      if (els.vlmToggleDesc) {
        els.vlmToggleDesc.textContent = "未检测到本地 Ollama 服务，开启时将自动优雅降级";
      }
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
    els.modelMeta.innerHTML = `<div class="spec-chip" style="grid-column:1/-1"><span>提示</span><strong>请下载 Release 权重或运行训练脚本</strong></div>`;
    els.emptyState.innerHTML = `
      <div class="empty-icon">↓</div>
      <h3>尚未检测到模型权重 (.pt)</h3>
      <p style="max-width:560px;margin:0 auto 14px;">仓库默认不追踪大体积权重文件。可在终端运行 <code>python scripts/download_weights.py</code> 从 GitHub Release (v0.1.0) 一键拉取预训练权重，或执行 <code>python -m medvision_guard.cli train</code> 训练模型后刷新页面。</p>
      <button id="empty-goto-bench" type="button" class="secondary-btn">免权重查看模型消融与实验看板</button>
    `;
    document.getElementById("empty-goto-bench")?.addEventListener("click", () => {
      document.querySelector('.tab-btn[data-tab="benchmark"]')?.click();
    });
    loadSamples(null, false);
    return;
  }

  state.models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.run_name;
    const baseName = [m.dataset, m.arch || m.run_name].filter(Boolean).join(" · ");
    const lossText = m.loss ? ` / ${LOSS_SHORT[m.loss] || m.loss}` : "";
    const f1Text = m.macro_f1 != null ? ` | F1 ${(m.macro_f1 * 100).toFixed(1)}%` : "";
    opt.textContent = `${baseName}${lossText}${f1Text}`;
    els.modelSelect.appendChild(opt);
  });

  const preferred =
    state.models.find((m) => m.run_name === data.recommended_run_name) ||
    state.models.find((m) => m.run_name.includes("dermamnist_convnext_tiny"));
  if (preferred) {
    els.modelSelect.value = preferred.run_name;
  }
  onModelChange();
}

function syncModelMetaAndTau(selected, { preserveSlider = false } = {}) {
  if (!selected) return;

  if (selected.recommended_threshold != null) {
    const minTau = Number(els.thresholdSlider.min) || 0.005;
    const maxTau = Number(els.thresholdSlider.max) || 0.9;
    const clamped = Math.min(maxTau, Math.max(minTau, Number(selected.recommended_threshold)));
    const tau = clamped.toFixed(3);
    state.recommendedTau = Number(tau);
    if (!preserveSlider) {
      els.thresholdSlider.value = tau;
      els.thresholdVal.textContent = tau;
    }
  }

  const acc = selected.accuracy != null ? `${(selected.accuracy * 100).toFixed(2)}%` : "-";
  const f1 = selected.macro_f1 != null ? `${(selected.macro_f1 * 100).toFixed(2)}%` : "-";
  const ece = selected.ece_after != null ? selected.ece_after.toFixed(4) : "-";
  const temp = selected.temperature != null ? selected.temperature.toFixed(3) : "-";
  els.modelMeta.innerHTML = `
    <div class="spec-chip"><span>准确率</span><strong class="mono-val">${acc}</strong></div>
    <div class="spec-chip"><span>Macro-F1</span><strong class="mono-val">${f1}</strong></div>
    <div class="spec-chip"><span>校准 ECE</span><strong class="mono-val">${ece}</strong></div>
    <div class="spec-chip"><span>温度 T*</span><strong class="mono-val">${temp}</strong></div>
  `;
}

function onModelChange() {
  const selected = state.models.find((m) => m.run_name === els.modelSelect.value);
  if (!selected) return;

  const prevDataset = state.currentDataset;
  const nextDataset = selected.dataset || null;
  const datasetChanged = prevDataset !== null && prevDataset !== nextDataset;
  state.currentDataset = nextDataset;

  syncModelMetaAndTau(selected);

  if (datasetChanged) {
    state.activeScreenController?.abort();
    state.activeScreenController = null;
    state.screenSeq += 1;
    els.runBtn.disabled = true;
    els.runBtn.textContent = "执行不确定性筛查与热力图分析";
    els.triggerVlmBtn.disabled = false;
    els.triggerVlmBtn.textContent = "生成本地 VLM 辅助说明";

    state.selectedSampleId = null;
    state.selectedFile = null;
    state.history = [];
    state.activeHistoryId = null;
    state.lastResult = null;
    renderHistoryStrip();
    els.resultContent.classList.add("hidden");
    els.emptyState.classList.remove("hidden");
    els.fileInput.value = "";
    els.fileName.textContent = "已切换数据集，自动匹配代表性临床样本";
  }

  if (prevDataset === null || datasetChanged) {
    loadSamples(nextDataset, true);
  } else if (state.autoBooted && (state.selectedSampleId || state.selectedFile)) {
    runScreening();
  }
}

async function loadSamples(dataset, autoPick = false) {
  const seq = ++state.samplesSeq;
  const query = dataset ? `?dataset=${encodeURIComponent(dataset)}` : "";
  const res = await fetch(`/api/samples${query}`);
  if (seq !== state.samplesSeq) return;
  const data = await res.json();
  if (seq !== state.samplesSeq) return;
  const samples = data.samples || [];
  els.samplesGrid.innerHTML = "";
  els.samplesCount.textContent = samples.length ? `(${samples.length})` : "";

  if (samples.length === 0) {
    els.samplesGrid.innerHTML = "<small style='grid-column:1/-1;color:#607086'>暂无内置示例，可直接拖拽上传图片。</small>";
    return;
  }

  samples.forEach((s) => {
    const tile = document.createElement("div");
    tile.className = "sample-tile";
    tile.dataset.sampleId = s.id;
    tile.title = `${s.label_zh}`;
    const img = document.createElement("img");
    img.src = `/api/sample-image/${encodeURIComponent(s.id)}`;
    img.alt = s.id;
    const cap = document.createElement("span");
    cap.textContent = s.label_zh.split("(")[0].trim();
    tile.appendChild(img);
    if (HIGH_RISK_HINTS.some((kw) => s.label_zh.includes(kw))) {
      const dot = document.createElement("em");
      dot.className = "sample-risk-dot";
      dot.textContent = "高危";
      tile.appendChild(dot);
    }
    tile.appendChild(cap);

    tile.addEventListener("click", () => {
      document.querySelectorAll(".sample-tile").forEach((t) => t.classList.remove("selected"));
      tile.classList.add("selected");
      state.selectedSampleId = s.id;
      state.selectedFile = null;
      state.currentLabel = s.label_zh.split("(")[0].trim();
      els.fileName.textContent = `已选样本: ${s.id}`;
      if (state.models.length === 0) {
        els.runBtn.disabled = true;
        return;
      }
      els.runBtn.disabled = false;
      runScreening();
    });

    els.samplesGrid.appendChild(tile);
  });

  if (autoPick && state.models.length > 0 && samples.length > 0) {
    state.autoBooted = true;
    const preferredSample =
      samples.find((s) => s.id.includes("dermamnist_c4")) ||
      samples.find((s) => s.id.includes("pneumoniamnist_c1")) ||
      samples[0];
    const targetTile = els.samplesGrid.querySelector(`[data-sample-id="${preferredSample.id}"]`);
    if (targetTile) {
      targetTile.click();
    }
  } else if (state.selectedSampleId) {
    const existingTile = els.samplesGrid.querySelector(`[data-sample-id="${state.selectedSampleId}"]`);
    if (existingTile) {
      existingTile.classList.add("selected");
    }
  }
}

function recomputeGateForThreshold(data, tau) {
  const abstained = data.combined_uncertainty >= tau;
  data.uncertainty_threshold = tau;
  data.abstained = abstained;
  if (abstained) {
    data.decision_status = "CLINICIAN_REVIEW";
    data.decision_text_zh = "高不确定性拒识：建议转交专科医师复核";
  } else if (data.is_high_risk_class) {
    data.decision_status = "HIGH_RISK_ALERT";
    data.decision_text_zh = "低不确定性高危预警：建议优先安排临床复诊";
  } else {
    data.decision_status = "AUTO_ACCEPTED";
    data.decision_text_zh = "低不确定性自动初筛通过（常规辅助参考）";
  }
}

function setupInputs() {
  els.modelSelect.addEventListener("change", onModelChange);
  els.thresholdSlider.addEventListener("input", () => {
    const tauNum = Number(els.thresholdSlider.value);
    els.thresholdVal.textContent = tauNum.toFixed(3);
    if (state.lastResult) {
      recomputeGateForThreshold(state.lastResult, tauNum);
      renderResult(state.lastResult, { thresholdAdjusted: true });
      renderHistoryStrip();
    }
  });
  els.resetTauBtn.addEventListener("click", () => {
    const tau = state.recommendedTau.toFixed(3);
    els.thresholdSlider.value = tau;
    els.thresholdVal.textContent = tau;
    if (state.lastResult) {
      recomputeGateForThreshold(state.lastResult, Number(tau));
      renderResult(state.lastResult, { thresholdAdjusted: true });
      renderHistoryStrip();
    } else if (state.selectedSampleId || state.selectedFile) {
      runScreening();
    }
  });
  els.mcSlider.addEventListener("input", () => {
    els.mcVal.textContent = els.mcSlider.value;
  });
  els.camOpacitySlider.addEventListener("input", () => {
    const v = Number(els.camOpacitySlider.value);
    els.imgCam.style.opacity = (v / 100).toFixed(2);
    els.camOpacityVal.textContent = `${v}%`;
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

  els.runBtn.addEventListener("click", () => runScreening());
  els.triggerVlmBtn.addEventListener("click", () => {
    els.vlmToggle.checked = true;
    runScreening({ forceVlm: true });
  });

  els.lightboxClose.addEventListener("click", closeLightbox);
  els.lightbox.querySelector(".lightbox-backdrop").addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !els.lightbox.classList.contains("hidden")) {
      closeLightbox();
    }
  });
}

function selectUploadedFile(file) {
  document.querySelectorAll(".sample-tile").forEach((t) => t.classList.remove("selected"));
  state.selectedFile = file;
  state.selectedSampleId = null;
  state.currentLabel = file.name;
  els.fileName.textContent = `已上传: ${file.name}`;
  if (state.models.length === 0) {
    els.runBtn.disabled = true;
    alert("尚未检测到已校准模型权重 (.pt)，请先运行 python scripts/download_weights.py 拉取预训练权重。");
    return;
  }
  els.runBtn.disabled = false;
  runScreening();
}

async function runScreening(opts = {}) {
  if (!state.selectedFile && !state.selectedSampleId) return;
  const useVlm = opts.forceVlm ? true : els.vlmToggle.checked;

  const reqSampleId = state.selectedSampleId;
  const reqFile = state.selectedFile;
  const reqTitle = state.currentLabel || reqSampleId || "上传影像";

  state.activeScreenController?.abort();
  const controller = new AbortController();
  state.activeScreenController = controller;
  const seq = ++state.screenSeq;

  els.runBtn.disabled = true;
  els.runBtn.textContent = useVlm
    ? "正在运行视觉校准 + 本地 VLM 协同说明..."
    : "正在计算不确定性与 Grad-CAM...";
  if (opts.forceVlm) {
    els.triggerVlmBtn.disabled = true;
    els.triggerVlmBtn.textContent = `正在调用本地 ${state.selectedVlm}...`;
  }

  const form = new FormData();
  if (reqFile) {
    form.append("file", reqFile);
  } else {
    form.append("sample_id", reqSampleId);
  }
  if (els.modelSelect.value) {
    form.append("run_name", els.modelSelect.value);
  }
  form.append("uncertainty_threshold", els.thresholdSlider.value);
  form.append("mc_passes", els.mcSlider.value);
  form.append("with_vlm", useVlm ? "true" : "false");

  const t0 = performance.now();
  try {
    const res = await fetch("/api/screen", { method: "POST", body: form, signal: controller.signal });
    if (seq !== state.screenSeq) return;
    if (!res.ok) {
      const err = await res.json();
      alert(err.detail || "分析失败");
      return;
    }
    const data = await res.json();
    if (seq !== state.screenSeq) return;
    if (data.inference_ms == null) {
      data.inference_ms = Math.round(performance.now() - t0);
    }
    const entryId = `${Date.now()}-${Math.random().toString(16).slice(2, 6)}`;
    pushHistory({
      id: entryId,
      title: reqTitle,
      sampleId: reqSampleId,
      file: reqFile,
      data,
    });
    renderResult(data);
  } catch (err) {
    if (err && err.name === "AbortError") return;
    alert(`请求失败: ${err}`);
  } finally {
    if (seq === state.screenSeq) {
      if (state.activeScreenController === controller) {
        state.activeScreenController = null;
      }
      els.runBtn.disabled = !state.selectedFile && !state.selectedSampleId;
      els.runBtn.textContent = "执行不确定性筛查与热力图分析";
      els.triggerVlmBtn.disabled = false;
      els.triggerVlmBtn.textContent = "生成本地 VLM 辅助说明";
    }
  }
}

function pushHistory(entry) {
  state.history = [
    entry,
    ...state.history.filter(
      (h) => !(h.data.run_name === entry.data.run_name && h.data.input_preview_b64 === entry.data.input_preview_b64)
    ),
  ].slice(0, 6);
  state.activeHistoryId = entry.id;
  renderHistoryStrip();
}

function renderHistoryStrip() {
  if (state.history.length <= 1) {
    els.historyBar.classList.add("hidden");
    return;
  }
  els.historyBar.classList.remove("hidden");
  els.historyStrip.innerHTML = "";
  state.history.forEach((h) => {
    const chip = document.createElement("div");
    const statusCls = h.data.decision_status === "CLINICIAN_REVIEW" ? "danger" : h.data.decision_status === "HIGH_RISK_ALERT" ? "warn" : "ok";
    const archTag = ARCH_SHORT[h.data.arch] || h.data.arch || "";
    chip.className = `history-chip ${h.id === state.activeHistoryId ? "active" : ""}`;
    chip.title = `${h.data.run_name || ""} · ${h.title || ""}`;
    const shortPredLabel = escapeHtml(h.data.predicted_label_zh.split("(")[0].trim());
    const safeArchTag = escapeHtml(archTag);
    chip.innerHTML = `
      <img src="data:image/png;base64,${h.data.input_preview_b64}" alt="" />
      <span class="history-dot ${statusCls}"></span>
      <span>${shortPredLabel} · ${safeArchTag ? `${safeArchTag} · ` : ""}U=${h.data.combined_uncertainty.toFixed(2)}</span>
    `;
    chip.addEventListener("click", () => {
      state.activeHistoryId = h.id;
      state.selectedSampleId = h.sampleId || null;
      state.selectedFile = h.file || null;
      state.currentLabel = h.title || "";
      if (h.data.run_name) {
        const matchedModel = state.models.find((m) => m.run_name === h.data.run_name);
        if (matchedModel) {
          els.modelSelect.value = h.data.run_name;
          syncModelMetaAndTau(matchedModel, { preserveSlider: true });
        }
      }
      if (h.data.uncertainty_threshold != null) {
        const tauStr = Number(h.data.uncertainty_threshold).toFixed(3);
        els.thresholdSlider.value = tauStr;
        els.thresholdVal.textContent = tauStr;
      }
      document.querySelectorAll(".sample-tile").forEach((t) => {
        t.classList.toggle("selected", Boolean(h.sampleId && t.dataset.sampleId === h.sampleId));
      });
      renderHistoryStrip();
      renderResult(h.data);
    });
    els.historyStrip.appendChild(chip);
  });
}

function renderResult(data, opts = {}) {
  state.lastResult = data;
  els.emptyState.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  els.decisionBanner.className = "decision-banner";
  if (data.decision_status === "CLINICIAN_REVIEW") {
    els.decisionBanner.classList.add("danger");
    els.decisionIcon.textContent = "!";
  } else if (data.decision_status === "HIGH_RISK_ALERT") {
    els.decisionBanner.classList.add("warn");
    els.decisionIcon.textContent = "▲";
  } else {
    els.decisionBanner.classList.add("ok");
    els.decisionIcon.textContent = "✓";
  }

  els.decisionTag.textContent = data.decision_status;
  els.latencyBadge.textContent = `全管线推理 ${data.inference_ms ?? "-"} ms`;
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
  els.mUnc.textContent = `${data.combined_uncertainty.toFixed(3)}`;
  els.mEnt.textContent = data.entropy_norm.toFixed(3);
  els.mBald.textContent = data.bald_mi.toFixed(4);

  const tauPct = Math.max(0, Math.min(100, data.uncertainty_threshold * 100));
  const uPct = Math.max(1, Math.min(99, data.combined_uncertainty * 100));
  const gateText = data.abstained
    ? "触发拒识"
    : data.decision_status === "HIGH_RISK_ALERT"
    ? "高危预警"
    : "自动通过";
  els.gateGaugeSummary.textContent = `U = ${data.combined_uncertainty.toFixed(3)} ${data.abstained ? "≥" : "<"} τ = ${data.uncertainty_threshold.toFixed(3)} (${gateText})`;
  els.gateAcceptZone.style.width = `${tauPct}%`;
  els.gateTauMarker.style.left = `${tauPct}%`;
  els.gateTauLabel.textContent = `τ=${data.uncertainty_threshold.toFixed(3)}`;
  els.gateUPin.style.left = `${uPct}%`;
  els.gateUPin.className = `gate-u-pin ${data.abstained ? "rejected" : ""}`;

  const inputSrc = `data:image/png;base64,${data.input_preview_b64}`;
  els.imgInput.src = inputSrc;
  els.imgCamBase.src = inputSrc;
  els.imgCam.src = `data:image/png;base64,${data.gradcam_overlay_b64}`;
  els.imgCam.style.opacity = (Number(els.camOpacitySlider.value) / 100).toFixed(2);
  const shortPred = data.predicted_label_zh.split("(")[0].trim();
  if (els.camTitle) {
    els.camTitle.textContent = data.abstained
      ? `Grad-CAM 归因热力图（Top-1 候选：${shortPred}，已拒识）`
      : `Grad-CAM 病灶热力图（归因类别：${shortPred}）`;
  }
  const area = (data.gradcam_stats.high_attention_area_ratio * 100).toFixed(1);
  const peak = data.gradcam_stats.peak_xy;
  els.camStats.textContent = `高关注占比 ${area}% · 峰值坐标 (${peak[0]}, ${peak[1]})`;

  els.probsBars.innerHTML = "";
  data.probabilities.forEach((p) => {
    const item = document.createElement("div");
    item.className = "prob-item";
    const pct = (p.probability * 100).toFixed(2);
    const riskBadge = p.is_high_risk ? '<span class="risk-tag">[高危]</span>' : "";
    item.innerHTML = `
      <div class="prob-label">
        <span>${escapeHtml(p.label_zh)}${riskBadge}</span>
        <strong class="mono-val">${pct}%</strong>
      </div>
      <div class="prob-track">
        <div class="prob-fill ${p.is_high_risk ? "high-risk" : ""}" style="width: ${pct}%"></div>
      </div>
    `;
    els.probsBars.appendChild(item);
  });

  if (data.vlm_report) {
    els.vlmInvite.classList.add("hidden");
    els.vlmSection.classList.remove("hidden");
    if (data.vlm_report.ok) {
      const staleNote = opts.thresholdAdjusted ? " · 阈值已调整，可重跑刷新说明" : "";
      els.vlmMeta.textContent = `模型: ${data.vlm_report.model} · 耗时 ${data.vlm_report.elapsed_seconds.toFixed(1)}s${staleNote}`;
      els.vlmText.textContent = data.vlm_report.report;
    } else {
      els.vlmMeta.textContent = `模型: ${data.vlm_report.model} (离线降级)`;
      els.vlmText.textContent = data.vlm_report.error;
    }
  } else {
    els.vlmSection.classList.add("hidden");
    els.vlmInvite.classList.remove("hidden");
  }
}

async function loadBenchmarks() {
  const [metricsRes, figRes] = await Promise.all([
    fetch("/api/metrics"),
    fetch("/api/figures").catch(() => null),
  ]);
  const data = await metricsRes.json();
  const runs = data.runs || [];
  const vlms = data.vlm_benchmarks || [];
  const ms = data.multiseed;

  const dermaBest = runs.find((r) => r.run_name.includes("dermamnist_convnext_tiny"));
  const pneuBest = runs.find((r) => r.run_name.includes("pneumoniamnist_convnext_tiny"));
  const kpis = [];
  if (ms && ms.configs && ms.configs.dermamnist_convnext_tiny_weighted_ce) {
    const dc = ms.configs.dermamnist_convnext_tiny_weighted_ce.metrics;
    const pr = ms.configs.pneumoniamnist_resnet50_weighted_ce?.metrics;
    const pairs = ms.paired_comparisons || {};
    const cVsRLr15 = pairs.dermamnist_convnext_vs_resnet50_same_lr_15e4?.metrics?.macro_f1;
    const pneuPair = pairs.pneumoniamnist_convnext_vs_resnet50?.metrics?.accuracy;
    const dropPct = ((1 - dc.ece_after.mean / Math.max(dc.ece_before.mean, 1e-6)) * 100).toFixed(1);
    const pSub = cVsRLr15
      ? `ConvNeXt-Tiny / WCE · 同LR对比 p=${cVsRLr15.p_value.toFixed(4)}`
      : "ConvNeXt-Tiny + Weighted-CE (AUC " + dc.roc_auc.mean.toFixed(4) + ")";

    kpis.push({
      label: "DermaMNIST 最优 Macro-F1 (n=3)",
      val: `${(dc.macro_f1.mean * 100).toFixed(2)}±${(dc.macro_f1.std * 100).toFixed(2)}%`,
      sub: pSub,
    });
    kpis.push({
      label: "DermaMNIST 校准后 ECE (n=3)",
      val: `${dc.ece_after.mean.toFixed(4)}±${dc.ece_after.std.toFixed(4)}`,
      sub: `校准前 ${dc.ece_before.mean.toFixed(4)} → 降低 ${dropPct}%`,
    });
    kpis.push({
      label: "DermaMNIST 15% 拒识 Acc (n=3)",
      val: `${(dc.accuracy_at_15pct_rejection.mean * 100).toFixed(2)}±${(dc.accuracy_at_15pct_rejection.std * 100).toFixed(2)}%`,
      sub: `验证阈值跨集 ${(dc.val_on_test_accepted_accuracy.mean * 100).toFixed(2)}±${(dc.val_on_test_accepted_accuracy.std * 100).toFixed(2)}%`,
    });
    if (pr) {
      kpis.push({
        label: "PneumoniaMNIST 15% 拒识 Acc (n=3)",
        val: `${(pr.accuracy_at_15pct_rejection.mean * 100).toFixed(2)}±${(pr.accuracy_at_15pct_rejection.std * 100).toFixed(2)}%`,
        sub: pneuPair
          ? `两骨干全量均值 p=${pneuPair.p_value.toFixed(3)}，拒识稳健收敛`
          : `全量 ${(pr.accuracy.mean * 100).toFixed(2)}±${(pr.accuracy.std * 100).toFixed(2)}%`,
      });
    }
  } else {
    if (dermaBest) {
      const dropPct = ((1 - dermaBest.ece_after / Math.max(dermaBest.ece_before, 1e-6)) * 100).toFixed(1);
      kpis.push({
        label: "DermaMNIST 最优 Macro-F1 (seed=42)",
        val: `${(dermaBest.calibrated.macro_f1 * 100).toFixed(2)}%`,
        sub: `ConvNeXt-Tiny + Weighted-CE (AUC ${dermaBest.calibrated.roc_auc.toFixed(4)})`,
      });
      kpis.push({
        label: "后验温度校准 ECE 降幅 (seed=42)",
        val: `${dermaBest.ece_after.toFixed(4)}`,
        sub: `校准前 ${dermaBest.ece_before.toFixed(4)} → 降低 ${dropPct}%`,
      });
      kpis.push({
        label: "15% 拒识自动通过准确率 (seed=42)",
        val: `${(dermaBest.selective.accuracy_at_15pct_rejection * 100).toFixed(2)}%`,
        sub: `拦截 ${(dermaBest.selective.error_capture_at_15pct_rejection * 100).toFixed(2)}% 潜在误诊`,
      });
    }
    if (pneuBest) {
      kpis.push({
        label: "PneumoniaMNIST 准确率 (seed=42)",
        val: `${(pneuBest.calibrated.accuracy * 100).toFixed(2)}%`,
        sub: `15% 拒识后达 ${(pneuBest.selective.accuracy_at_15pct_rejection * 100).toFixed(2)}% (AUC ${pneuBest.calibrated.roc_auc.toFixed(4)})`,
      });
    }
  }
  els.benchKpiRow.innerHTML = kpis
    .map(
      (k) => `
      <div class="bench-kpi-card">
        <span>${escapeHtml(k.label)}</span>
        <strong class="mono-val">${escapeHtml(k.val)}</strong>
        <small>${escapeHtml(k.sub)}</small>
      </div>`
    )
    .join("");

  const ARCH_LABEL = {
    resnet50: "ResNet50",
    densenet121: "DenseNet121",
    convnext_tiny: "ConvNeXt-Tiny",
  };
  const LOSS_LABEL = {
    ce: "CE",
    weighted_ce: "WCE",
    focal: "Focal",
  };
  const runsBody = document.querySelector("#runs-table tbody");
  runsBody.innerHTML = "";
  runs.forEach((r) => {
    const tr = document.createElement("tr");
    if (r.arch === "convnext_tiny") tr.className = "best-row";
    const modelLabel = `${ARCH_LABEL[r.arch] || r.arch} / ${LOSS_LABEL[r.loss] || r.loss}`;
    const dsLabel = r.dataset === "dermamnist" ? "DermaMNIST" : r.dataset === "pneumoniamnist" ? "PneumoniaMNIST" : r.dataset;
    tr.innerHTML = `
      <td title="${escapeHtml(r.run_name)}"><strong>${escapeHtml(modelLabel)}</strong></td>
      <td>${escapeHtml(dsLabel)}</td>
      <td class="mono-val">${(r.calibrated.accuracy * 100).toFixed(2)}%</td>
      <td class="mono-val">${(r.calibrated.balanced_accuracy * 100).toFixed(2)}%</td>
      <td class="mono-val"><strong>${(r.calibrated.macro_f1 * 100).toFixed(2)}%</strong></td>
      <td class="mono-val">${r.calibrated.roc_auc.toFixed(4)}</td>
      <td class="mono-val">${r.ece_before.toFixed(4)} → <strong>${r.ece_after.toFixed(4)}</strong></td>
      <td class="mono-val">${r.selective.aurc.toFixed(4)}</td>
      <td class="mono-val"><strong>${(r.selective.accuracy_at_15pct_rejection * 100).toFixed(2)}%</strong></td>
      <td class="mono-val">${(r.selective.error_capture_at_15pct_rejection * 100).toFixed(2)}%</td>
    `;
    runsBody.appendChild(tr);
  });

  const msBody = document.querySelector("#multiseed-table tbody");
  if (ms && ms.configs && els.multiseedCard && msBody) {
    const CONFIG_ORDER = [
      "dermamnist_resnet50_ce",
      "dermamnist_resnet50_weighted_ce",
      "dermamnist_resnet50_weighted_ce_lr15e4",
      "dermamnist_resnet50_focal",
      "dermamnist_densenet121_weighted_ce",
      "dermamnist_convnext_tiny_weighted_ce",
      "pneumoniamnist_resnet50_weighted_ce",
      "pneumoniamnist_convnext_tiny_weighted_ce",
    ];
    const fmtPct = (stat) => `${(stat.mean * 100).toFixed(2)}±${(stat.std * 100).toFixed(2)}%`;
    const fmtDec = (stat) => `${stat.mean.toFixed(4)}±${stat.std.toFixed(4)}`;

    els.multiseedCard.classList.remove("hidden");
    const pairs = ms.paired_comparisons || {};
    const cVsRLr15 = pairs.dermamnist_convnext_vs_resnet50_same_lr_15e4?.metrics?.macro_f1;
    const pneuPair = pairs.pneumoniamnist_convnext_vs_resnet50?.metrics?.accuracy;
    let subText = `基于随机种子 ${(ms.seeds || [42, 123, 2026]).join(", ")}（n=${Number(ms.n_seeds || 3)}）独立重训与评估的均值±标准差统计。`;
    if (cVsRLr15) {
      subText += ` 同学习率配对 t 检验 (lr=1.5e-4): ConvNeXt-Tiny 相比 ResNet50+WCE Macro-F1 +${(cVsRLr15.mean_diff * 100).toFixed(2)} pp (p=${cVsRLr15.p_value.toFixed(4)})。`;
    }
    if (pneuPair) {
      subText += ` PneumoniaMNIST 跨种子特异度方差较大，两骨干准确率差异不显著 (p=${pneuPair.p_value.toFixed(3)})。`;
    }
    els.multiseedSubtitle.textContent = subText;

    msBody.innerHTML = "";
    const orderedKeys = CONFIG_ORDER.filter((k) => ms.configs[k]).concat(
      Object.keys(ms.configs).filter((k) => !CONFIG_ORDER.includes(k))
    );
    orderedKeys.forEach((key) => {
      const cfg = ms.configs[key];
      const m = cfg.metrics || {};
      const tr = document.createElement("tr");
      if (cfg.arch === "convnext_tiny" && cfg.dataset === "dermamnist") tr.className = "best-row";
      const ctrlTag = cfg.canonical === false ? " [同LR对照]" : "";
      const modelLabel = `${ARCH_LABEL[cfg.arch] || cfg.arch} / ${LOSS_LABEL[cfg.loss] || cfg.loss}${ctrlTag}`;
      const dsLabel =
        cfg.dataset === "dermamnist"
          ? "DermaMNIST"
          : cfg.dataset === "pneumoniamnist"
            ? "PneumoniaMNIST"
            : cfg.dataset;
      tr.innerHTML = `
        <td title="${escapeHtml(key)}"><strong>${escapeHtml(modelLabel)}</strong></td>
        <td>${escapeHtml(dsLabel)}</td>
        <td class="mono-val">${Number(cfg.lr).toExponential(1)}</td>
        <td class="mono-val">${fmtPct(m.accuracy)}</td>
        <td class="mono-val">${fmtPct(m.balanced_accuracy)}</td>
        <td class="mono-val"><strong>${fmtPct(m.macro_f1)}</strong></td>
        <td class="mono-val">${fmtDec(m.roc_auc)}</td>
        <td class="mono-val">${fmtDec(m.ece_after)}</td>
        <td class="mono-val">${fmtDec(m.aurc)}</td>
        <td class="mono-val"><strong>${fmtPct(m.accuracy_at_15pct_rejection)}</strong></td>
        <td class="mono-val">${fmtPct(m.val_on_test_accepted_accuracy)}</td>
      `;
      msBody.appendChild(tr);
    });
  }

  const vlmBody = document.querySelector("#vlm-table tbody");
  vlmBody.innerHTML = "";
  vlms.forEach((v) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${escapeHtml(v.dataset)}</td>
      <td class="mono-val">${Number(v.subset_size)}</td>
      <td>${escapeHtml(v.domain_model.arch)}</td>
      <td class="mono-val"><strong>${(v.domain_model.accuracy * 100).toFixed(2)}% / ${(v.domain_model.macro_f1 * 100).toFixed(2)}%</strong></td>
      <td>${escapeHtml(v.vlm_model.model_name)}</td>
      <td class="mono-val">${(v.vlm_model.accuracy * 100).toFixed(2)}% / ${(v.vlm_model.macro_f1_valid * 100).toFixed(2)}%</td>
      <td class="mono-val">${v.domain_model.mean_latency_seconds.toFixed(3)}s vs ${v.vlm_model.mean_latency_seconds.toFixed(3)}s</td>
    `;
    vlmBody.appendChild(tr);
  });

  if (figRes && figRes.ok) {
    const figData = await figRes.json();
    const figures = figData.figures || [];
    if (figures.length > 0) {
      els.figuresCard.classList.remove("hidden");
      els.figuresGallery.innerHTML = "";
      figures.forEach((f) => {
        const card = document.createElement("div");
        card.className = "fig-card";
        const safeUrl = escapeHtml(f.url);
        const safeTitle = escapeHtml(f.title_zh);
        card.innerHTML = `
          <img src="${safeUrl}" alt="${safeTitle}" loading="lazy" />
          <div class="fig-caption">${safeTitle}</div>
        `;
        card.addEventListener("click", () => openLightbox(f.url, f.title_zh));
        els.figuresGallery.appendChild(card);
      });
    }
  }
}

function openLightbox(url, title) {
  els.lightboxImg.src = url;
  els.lightboxTitle.textContent = title;
  els.lightbox.classList.remove("hidden");
}

function closeLightbox() {
  els.lightbox.classList.add("hidden");
}

async function init() {
  setupTabs();
  setupInputs();
  await loadHealth();
  await loadModels();
}

init();
