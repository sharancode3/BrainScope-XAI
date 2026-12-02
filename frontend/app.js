/**
 * BrainScope-XAI — Clinical Decision Support & XAI Dashboard
 * Client-Side Application Controller
 */

// Global State
let currentFile = null;
let currentSamplePath = null;
let currentAnalysisResult = null;
let inputVersion = 0;
let viewVersion = 0;
let activeGradcamMode = "overlay"; // 'overlay' | 'heatmap' | 'preprocessed'

const CLASS_COLORS = {
  "Mild Demented": "badge-mild",
  "Moderate Demented": "badge-mod",
  "Non Demented": "badge-non",
  "Very Mild Demented": "badge-verymild"
};

const BREADCRUMB_MAP = {
  "tab-analysis": "Live MRI Analysis",
  "tab-gradcam": "Grad-CAM comparison",
  "tab-benchmarks": "Historical Internal Benchmarks",
  "tab-roadmap": "Literature Review & Phase 2 Roadmap"
};

// Lifecycle Ingestion
document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) {
    lucide.createIcons();
  }

  setupNavigation();
  setupDropZone();
  setupAnalyzeAction();
  setupGradcamModeToggle();
  document.getElementById('cam-opacity').addEventListener('input', () => updateGradcamImages(currentAnalysisResult));
  document.getElementById('image-modal').addEventListener('close', event => { event.target.style.display = 'none'; });
  document.querySelectorAll('.panel-img').forEach(image => {
    image.tabIndex = 0;
    image.setAttribute('role', 'button');
    image.addEventListener('keydown', event => {
      if (['Enter', ' '].includes(event.key)) { event.preventDefault(); image.click(); }
    });
  });
  fetchSampleCohort();
  checkSystemHealth();
});

// 1. Navigation & Tab Switching
function setupNavigation() {
  const navItems = document.querySelectorAll(".sidebar-nav .nav-item");
  navItems.forEach(item => {
    item.addEventListener("click", () => {
      const targetTab = item.getAttribute("data-tab");
      switchTab(targetTab);
    });
  });

  // Jump from analysis results straight to Grad-CAM
  const btnJump = document.getElementById("btn-jump-gradcam");
  if (btnJump) {
    btnJump.addEventListener("click", () => switchTab("tab-gradcam"));
  }

  // Mobile sidebar toggle
  const btnToggle = document.getElementById("btn-toggle-sidebar");
  const sidebar = document.getElementById("sidebar");
  if (btnToggle && sidebar) {
    btnToggle.addEventListener("click", () => {
      sidebar.classList.toggle("open");
    });
  }
}

function switchTab(tabId) {
  // Update sidebar active state
  document.querySelectorAll(".sidebar-nav .nav-item").forEach(el => {
    if (el.getAttribute("data-tab") === tabId) {
      el.classList.add("active");
    } else {
      el.classList.remove("active");
    }
  });

  // Update tab panes
  document.querySelectorAll(".tab-pane").forEach(pane => {
    if (pane.id === tabId) {
      pane.classList.add("active");
    } else {
      pane.classList.remove("active");
    }
  });

  // Update breadcrumb
  document.querySelector('.workspace-content').scrollTo({top: 0, behavior: 'instant'});
  const breadcrumb = document.getElementById("breadcrumb-title");
  if (breadcrumb && BREADCRUMB_MAP[tabId]) {
    breadcrumb.textContent = BREADCRUMB_MAP[tabId];
  }

  // Close mobile sidebar if open
  const sidebar = document.getElementById("sidebar");
  if (sidebar && sidebar.classList.contains("open")) {
    sidebar.classList.remove("open");
  }

  if (window.lucide) {
    lucide.createIcons();
  }
}

// 2. System Health Check
async function checkSystemHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`Health HTTP ${res.status}`);
    {
      const data = await res.json();
      if (!data.engine_ready || data.models_loaded.join() !== 'selected') throw new Error('Selected checkpoint unavailable');
      document.getElementById('sb-engine-status').textContent = 'Selected ResNet-18';
      const topStatus = document.getElementById("top-status-text");
      const sbDev = document.getElementById("sb-device-status");
      const devName = data.device.toUpperCase();

      if (topStatus) {
        topStatus.textContent = `${devName} • 1 primary + ${data.reference_models_loaded?.length ?? 0} references`;
      }
      if (sbDev) {
        sbDev.textContent = `${devName} Active`;
      }
    }
  } catch (err) {
    document.getElementById('top-status-text').textContent = 'Selected model unavailable';
    document.getElementById('sb-device-status').textContent = 'Unavailable';
    document.getElementById('sb-engine-status').textContent = 'Unavailable';
    console.warn("[System Health] Offline or uninitialized:", err);
  }
}

// 3. Drag & Drop and Local Ingestion
function setupDropZone() {
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const btnClear = document.getElementById("btn-clear-file");

  ["dragenter", "dragover"].forEach(ev => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach(ev => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  btnClear.addEventListener("click", (e) => {
    e.stopPropagation();
    clearIngestedScan();
  });
}

function handleSelectedFile(file) {
  clearIngestedScan();
  if (file.size > 10 * 1024 * 1024) { alert('Image exceeds the 10 MiB upload limit.'); return; }
  const validTypes = ["image/jpeg", "image/png", "image/jpg"];
  if (!validTypes.includes(file.type)) {
    alert("Unsupported format: choose a PNG or JPEG image.");
    return;
  }

  currentFile = file;
  currentSamplePath = null;

  // Deactivate sample chips
  document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));

  const reader = new FileReader();
  reader.onload = async (e) => {
    if (currentFile !== file) return;
    const imgData = e.target.result;
    const image = new Image();
    image.src = imgData;
    try {
      await image.decode();
      if (image.naturalWidth * image.naturalHeight > 16000000) throw new Error('Image exceeds the 16 megapixel limit.');
    } catch (error) {
      if (currentFile === file) {
        clearIngestedScan();
        alert(error.name === 'EncodingError' ? 'Cannot decode image: empty or corrupted file.' : error.message);
      }
      return;
    }
    if (currentFile !== file) return;
    displayScanPreview(imgData, file.name, `${(file.size / 1024).toFixed(1)} KB`);
  };
  reader.readAsDataURL(file);
}

function displayScanPreview(src, filename, metaStr) {
  const previewImg = document.getElementById("preview-image");
  previewImg.src = src;

  document.getElementById("preview-filename").textContent = filename;
  document.getElementById("preview-dimensions").textContent = `Axial Slice • ${metaStr}`;

  document.getElementById("drop-zone-idle").style.display = "none";
  document.getElementById("drop-zone-preview").style.display = "flex";
  document.getElementById("btn-analyze").disabled = false;
}

function clearIngestedScan() {
  document.querySelector('#gradcam-empty-state h3').textContent = 'No live MRI scan analyzed yet';
  inputVersion++;
  currentAnalysisResult = null;
  document.getElementById('results-container').style.display = 'none';
  document.getElementById('processing-strip').style.display = 'none';
  document.getElementById('gradcam-empty-state').style.display = '';
  document.getElementById('gradcam-studio-grid').style.display = 'none';
  currentFile = null;
  currentSamplePath = null;
  document.getElementById("file-input").value = "";
  document.getElementById("preview-image").removeAttribute('src');
  document.getElementById("drop-zone-idle").style.display = "flex";
  document.getElementById("drop-zone-preview").style.display = "none";
  document.getElementById("btn-analyze").disabled = true;
  document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));
}

// 4. Test Cohort Sample Picker
async function fetchSampleCohort() {
  const container = document.getElementById("sample-chips-container");
  try {
    const res = await fetch("/api/sample-images");
    if (!res.ok) throw new Error("Could not retrieve sample cohort.");
    const samples = await res.json();

    container.innerHTML = "";
    const classCounters = {};

    samples.forEach((s, idx) => {
      const cName = s.class_name;
      classCounters[cName] = (classCounters[cName] || 0) + 1;
      const count = classCounters[cName];

      let shortClass = cName.replace(" Demented", "");
      if (shortClass === "Very Mild") shortClass = "Very Mild";
      else if (shortClass === "Moderate") shortClass = "Moderate";
      else if (shortClass === "Non") shortClass = "Non-Dem";

      const label = `${shortClass} #${count}`;

      const chip = document.createElement("button");
      chip.className = "sample-chip";
      chip.title = `${s.class_name} • File: ${s.filename}`;
      chip.innerHTML = `<i data-lucide="scan"></i><span>${label}</span>`;

      chip.addEventListener("click", () => {
        clearIngestedScan();
        document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));
        chip.classList.add("active");

        currentSamplePath = s.path;
        currentFile = null;

        const thumbSrc = s.thumbnail_b64 || "";
        displayScanPreview(thumbSrc, `${s.filename} [${s.class_name}]`, "Validation Image");
      });

      container.appendChild(chip);
    });

    if (window.lucide) {
      lucide.createIcons();
    }
  } catch (err) {
    container.innerHTML = `<span class="sample-chip-loading">Upload a custom MRI above</span>`;
  }
}

// 5. Analysis Trigger & Real-Time Engine Execution
function setupAnalyzeAction() {
  const btn = document.getElementById("btn-analyze");
  btn.addEventListener("click", async () => {
    if (!currentFile && !currentSamplePath) return;
    const version = inputVersion;

    const processing = document.getElementById("processing-strip");
    const results = document.getElementById("results-container");
    const statusText = document.getElementById("processing-status-detail");

    processing.style.display = "flex";
    document.getElementById('gradcam-studio-grid').style.display = 'none';
    document.getElementById('gradcam-empty-state').style.display = '';
    document.querySelector('#gradcam-empty-state h3').textContent = 'Computing primary and reference maps…';
    results.style.display = "none";
    btn.disabled = true;

    // Simulated progress indicators
    const steps = [
      "Ingesting & standardizing 224x224 axial MRI slice...",
      "Applying the selected raw grayscale input pipeline...",
      "Running the validation-selected ResNet-18 checkpoint...",
      "Backpropagating gradients to layer4[-1] for Grad-CAM heatmaps..."
    ];
    let stepIdx = 0;
    const interval = setInterval(() => {
      if (stepIdx < steps.length) {
        statusText.textContent = steps[stepIdx];
        stepIdx++;
      }
    }, 400);

    try {
      let res;
      if (currentFile) {
        const fd = new FormData();
        fd.append("file", currentFile);
        res = await fetch("/api/analyze", { method: "POST", body: fd });
      } else {
        res = await fetch("/api/analyze-sample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sample_path: currentSamplePath })
        });
      }

      clearInterval(interval);

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Analysis pipeline execution failed.");
      }

      const data = await res.json();
      if (version !== inputVersion) return;
      currentAnalysisResult = data;
      renderAnalysisOutput(data);
    } catch (e) {
      clearInterval(interval);
      if (version === inputVersion) {
        document.querySelector('#gradcam-empty-state h3').textContent = 'Analysis failed. Return to Live Analysis to retry.';
        alert(`Analysis failed: ${e.message}`);
      }
    } finally {
      if (version === inputVersion) {
        processing.style.display = "none";
        btn.disabled = false;
      }
    }
  });
}

// 6. Render selected-model output and Grad-CAM
function renderAnalysisOutput(data) {
  const resultsContainer = document.getElementById("results-container");
  resultsContainer.style.display = "block";

  // A. Selected-model result banner
  const agreement = data.agreement;
  const banner = document.getElementById("consensus-banner");
  const badge = document.getElementById("consensus-badge");
  const title = document.getElementById("consensus-title");
  const summary = document.getElementById("consensus-summary");
  const icon = document.getElementById("consensus-icon");

  title.textContent = agreement.status;
  summary.textContent = agreement.summary;

  banner.className = "consensus-banner";
  badge.textContent = "SINGLE SELECTED MODEL";
  badge.style.color = "#1d4ed8";
  icon.setAttribute("data-lucide", "scan-line");
  document.getElementById("consensus-icon-circle").style.color = "#2563eb";

  // Setup Patient PDF Download button
  const btnDownloadReport = document.getElementById("btn-download-run-report");
  if (btnDownloadReport) {
    btnDownloadReport.onclick = () => {
      window.open(`/api/report/${data.run_id}`, "_blank");
    };
  }

  // B. Selected model card
  const grid = document.getElementById("models-tri-grid");
  grid.innerHTML = "";

  const models = { ...data.models, ...data.reference_models };
  const modelKeys = Object.keys(models);
  const classOrder = ["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"];

  modelKeys.forEach(k => {
    const m = models[k];
    const isWinner = k === 'selected';

    const card = document.createElement("div");
    card.className = `model-stat-card ${isWinner ? 'winner' : ''}`;
    if (m.error) {
      card.textContent = `${m.name}: ${m.error}`;
      grid.appendChild(card);
      return;
    }

    let badgeClass = CLASS_COLORS[m.predicted_class] || "badge-outline";

    let probListHtml = "";
    classOrder.forEach(c => {
      const pVal = m.probabilities[c] || 0;
      const pPct = (pVal * 100).toFixed(1);
      const isTop = c === m.predicted_class;
      probListHtml += `
        <div class="prob-row">
          <div class="prob-meta">
            <span class="prob-class-name ${isTop ? 'font-bold text-primary' : ''}">${c}</span>
            <span class="prob-class-val">${pPct}%</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill ${isTop ? (isWinner ? 'winner-fill' : '') : ''}" style="width: ${pPct}%;"></div>
          </div>
        </div>
      `;
    });

    card.innerHTML = `
      <div class="m-header">
        <h4>${m.name}</h4>
        <span class="badge ${isWinner ? 'badge-success' : 'badge-outline'}">${isWinner ? 'Primary' : 'Reference'}</span>
      </div>
      <div class="m-body">
        <div class="m-pred-highlight">
          <div>
            <div style="font-size:0.68rem; color:var(--text-muted); font-weight:700; text-transform:uppercase;">Image-level model prediction</div>
            <span class="badge ${badgeClass}" style="margin-top:0.25rem;">${m.predicted_class}</span>
          </div>
          <div class="m-pred-conf">${m.confidence_pct}%<small style="display:block;font-size:0.58rem;">uncalibrated softmax</small></div>
        </div>
        <div class="prob-list">
          ${probListHtml}
        </div>
      </div>
      <div class="m-footer-stat">
        ${isWinner ? `<span>Val Acc: <strong>${m.benchmark_acc}</strong></span><span>Val Macro-F1: <strong>${m.benchmark_macro_f1}</strong></span>` : `<span>${m.preprocessing} · Archived checkpoint, live prediction</span>`}
      </div>
    `;

    const previews = document.createElement('div');
    previews.className = 'model-previews';
    for (const [label, src] of [['Input', m.visualizations.preprocessed_b64], ['Grad-CAM overlay', m.visualizations.overlay_b64]]) {
      const preview = document.createElement('button');
      preview.type = 'button';
      preview.title = `Inspect ${m.name}: ${label}`;
      const image = new Image();
      image.src = src;
      image.alt = `${m.name}: ${label}`;
      preview.append(image, label);
      preview.onclick = () => openImageModal(src, `${m.name}: ${label}`, `${m.predicted_class} · ${m.confidence_pct}% uncalibrated softmax`);
      previews.append(preview);
    }
    card.querySelector('.m-body').append(previews);

    grid.appendChild(card);
  });

  // C. Selected model score matrix
  const tbody = document.getElementById("matrix-table-body");
  tbody.innerHTML = "";

  modelKeys.forEach(k => {
    const m = models[k];
    const probs = m.probabilities;
    if (!probs) return;
    const badgeClass = CLASS_COLORS[m.predicted_class] || "badge-outline";

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${m.name}</strong></td>
      <td><code>${m.preprocessing}</code></td>
      <td><span class="badge ${badgeClass}">${m.predicted_class}</span></td>
      <td><strong>${m.confidence_pct}%</strong></td>
      <td>${(probs["Mild Demented"] * 100).toFixed(1)}%</td>
      <td>${(probs["Moderate Demented"] * 100).toFixed(1)}%</td>
      <td>${(probs["Non Demented"] * 100).toFixed(1)}%</td>
      <td>${(probs["Very Mild Demented"] * 100).toFixed(1)}%</td>
    `;
    tbody.appendChild(tr);
  });

  // D. Populate Grad-CAM tab
  populateGradcamStudio(data);

  if (window.lucide) {
    lucide.createIcons();
  }

  // Smooth scroll down to results
  if (document.getElementById('tab-analysis').classList.contains('active')) {
    resultsContainer.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

// 7. Grad-CAM Tri-View Studio Controller
function setupGradcamModeToggle() {
  const toggleBtns = document.querySelectorAll("#gradcam-view-toggle .toggle-btn");
  toggleBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      toggleBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeGradcamMode = btn.getAttribute("data-mode");
      if (currentAnalysisResult) {
        updateGradcamImages(currentAnalysisResult);
      }
    });
  });
}

function populateGradcamStudio(data) {
  const emptyState = document.getElementById("gradcam-empty-state");
  const studioGrid = document.getElementById("gradcam-studio-grid");

  if (emptyState) emptyState.style.display = "none";
  if (studioGrid) studioGrid.style.display = "grid";

  const selected = data.models.selected;
  document.getElementById('cam-primary-input').src = selected.visualizations.preprocessed_b64;
  const references = document.getElementById('cam-references');
  references.replaceChildren();
  for (const key of ['he', 'clahe']) {
    const reference = data.reference_models[key];
    const card = document.createElement('article');
    card.className = 'gradcam-card';
    card.innerHTML = `<header class="gradcam-card-header"><h4>Archived reference model: ${key.toUpperCase()}</h4></header>
      <div class="cam-method">${reference.preprocessing}<code class="cam-ref-path">${reference.checkpoint}</code></div>`;
    references.append(card);
    if (reference.error) {
      const error = document.createElement('p'); error.className = 'cam-method'; error.textContent = reference.error; card.append(error); continue;
    }
    const pair = document.createElement('div'); pair.className = 'cam-ref-pair';
    const score = `${reference.confidence_pct}% uncalibrated softmax`;
    for (const [label, src] of [['Filtered input', reference.visualizations.preprocessed_b64], ['Grad-CAM overlay', reference.visualizations.overlay_b64]]) {
      const button = document.createElement('button'); button.className = 'cam-ref-image'; button.type = 'button';
      const image = new Image(); image.src = src; image.alt = `${key.toUpperCase()} ${label}`;
      button.title = `Enlarge ${image.alt}`; button.append(image, label);
      button.onclick = () => openImageModal(src, image.alt, `${reference.predicted_class} · ${score}`);
      pair.append(button);
    }
    card.append(pair);
    const prediction = document.createElement('div'); prediction.className = 'xai-diagnosis-line';
    prediction.innerHTML = `<strong class="diag-class">${reference.predicted_class}</strong><span class="diag-conf">${score}</span>`;
    card.append(prediction);
  }
  document.getElementById("xai-class-baseline").textContent = selected.predicted_class;
  document.getElementById("xai-conf-baseline").textContent = `${selected.confidence_pct}% uncalibrated softmax`;

  updateGradcamImages(data);
}

async function updateGradcamImages(data) {
  if (!data) return;
  const version = ++viewVersion;
  const opacity = document.getElementById('cam-opacity');
  opacity.disabled = activeGradcamMode !== 'overlay';
  document.getElementById('opacity-value').value = `${opacity.value}%`;
  const selected = data.models.selected;
  const tagBaseline = document.getElementById("xai-tag-baseline");
  let imgBase, tagLabel;

  if (activeGradcamMode === "heatmap") {
    tagLabel = "Grad-CAM Heatmap (Jet)";
    imgBase = selected.visualizations.heatmap_b64;
  } else if (activeGradcamMode === "preprocessed") {
    tagLabel = "Raw Grayscale Input";
    imgBase = selected.visualizations.preprocessed_b64;
  } else {
    // Default overlay
    tagLabel = `Heatmap opacity: ${opacity.value}%`;
    imgBase = selected.visualizations.overlay_b64;
    if (opacity.value !== '40') {
      const layers = [selected.visualizations.preprocessed_b64, selected.visualizations.heatmap_b64].map(src => {
        const image = new Image(); image.src = src; return image;
      });
      await Promise.all(layers.map(image => image.decode()));
      if (version !== viewVersion || currentAnalysisResult !== data) return;
      const canvas = document.createElement('canvas');
      canvas.width = layers[0].width; canvas.height = layers[0].height;
      const context = canvas.getContext('2d');
      context.drawImage(layers[0], 0, 0); context.globalAlpha = Number(opacity.value) / 100;
      context.drawImage(layers[1], 0, 0); imgBase = canvas.toDataURL();
    }
  }

  document.getElementById("xai-img-baseline").src = imgBase;

  if (tagBaseline) tagBaseline.textContent = tagLabel;
}

// 8. Modal Zoom & Inspection Dialog
function openZoomModal(modelKey) {
  if (!currentAnalysisResult) return;
  const m = currentAnalysisResult.models[modelKey];
  const src = document.getElementById('xai-img-baseline').src;
  const title = `${m.name}: ${document.getElementById('xai-tag-baseline').textContent}`;
  const caption = `Predicted dataset label: ${m.predicted_class} (${m.confidence_pct}% uncalibrated softmax) | Preprocessing: ${m.preprocessing}`;

  openImageModal(src, title, caption);
}

function openImageModal(imgSrc, title, caption = "") {
  const modal = document.getElementById("image-modal");
  const display = document.getElementById("modal-image-display");
  const titleEl = document.getElementById("modal-image-title");
  const capEl = document.getElementById("modal-image-caption");

  display.src = imgSrc;
  titleEl.textContent = title;
  capEl.textContent = caption;

  modal.style.display = "flex";
  modal.showModal();
  if (window.lucide) {
    lucide.createIcons();
  }
}

function closeImageModal() {
  const modal = document.getElementById("image-modal");
  if (modal) {
    modal.close();
  }
}
