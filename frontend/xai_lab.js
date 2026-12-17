/**
 * BrainScope-XAI — Explainable AI (Grad-CAM + SHAP-Style Attribution Tables)
 *
 * Designed for clinical-research clarity with zero raw code variable jargon:
 *   1. Live MRI Attribution & SHAP-Style Regional Masking Table:
 *      Masks 5 MRI zones to measure exact probability drops (Δ%), pairs them with
 *      per-seed agreement, 4-class counterfactual maps, and Raw/HE/CLAHE drift.
 *   2. Trial & Error Impact Table (Experiment-Level SHAP-Style Waterfall):
 *      Exact validation impact (+ / - %) of every preprocessing, backbone,
 *      augmentation, loss, and ensemble decision across Phases 1-2 & Stages 13-18.
 *   3. Model Focus Verification (8 Real Validation Sanity Cases):
 *      Human-readable Adebayo sanity audit proving gradients depend on learned
 *      dementia weights rather than brain outlines alone.
 */
(function (global) {
  "use strict";

  var STAGE08_FALLBACK_LABELS = {
    VAL_MOD_OK_1: { title: "Case 1 · Moderate", badge: "Both Correct" },
    VAL_MILD_OK_1: { title: "Case 2 · Mild", badge: "Both Correct" },
    VAL_NON_OK_1: { title: "Case 3 · Non-Demented", badge: "Both Correct" },
    VAL_VM_OK_1: { title: "Case 4 · Very Mild", badge: "Both Correct" },
    VAL_MILD_DIFF: { title: "Case 5 · Mild", badge: "Fixed by ±5°" },
    VAL_VM_DIFF: { title: "Case 6 · Very Mild", badge: "Fixed by ±5°" },
    VAL_VM_ERR: { title: "Case 7 · Very Mild", badge: "Misclassified" },
    VAL_NON_ERR: { title: "Case 8 · Non-Demented", badge: "Misclassified" }
  };

  var EXPERIMENT_ATTRIBUTION_ROWS = [
    {
      factor: "Clean Unrotated Baseline",
      detail: "ResNet-18 on raw 128×128 slices resized to 224×224",
      deltaNum: 95.49,
      deltaStr: "Base 95.49%",
      tone: "base",
      decision: "Control Reference",
      xaiWhy: "Establishes baseline spatial focus before contrast or tilt tuning."
    },
    {
      factor: "Train-Only ±5° Head Tilt",
      detail: "Gentle rotation matching realistic scanner head positioning",
      deltaNum: 1.42,
      deltaStr: "+1.42 pp",
      tone: "pos",
      decision: "Kept (96.91% Val)",
      xaiWhy: "Stage 08 sanity cases (5 & 6) show ±5° shifts gradient focus onto tissue rather than static frame position."
    },
    {
      factor: "Global Histogram Equalization",
      detail: "Uniform brightness stretch across entire image",
      deltaNum: -0.28,
      deltaStr: "-0.28 pp Val (-16.15 pp Ph0)",
      tone: "neg",
      decision: "Rejected",
      xaiWhy: "Stretches dark background noise around the skull into bright edges, pulling gradients outside brain tissue."
    },
    {
      factor: "Local Contrast Stretching (CLAHE 8×8)",
      detail: "8×8 tiled contrast clipping (clip 2.0 == 2.5 identical bytes)",
      deltaNum: -1.22,
      deltaStr: "-1.22 pp (vs Raw ±5°)",
      tone: "neg",
      decision: "Rejected",
      xaiWhy: "Introduces subtle 8×8 patch borders without outperforming natural raw grayscale contrast."
    },
    {
      factor: "Over-Rotation (±10°) & Affine Warp",
      detail: "Stronger tilt (±10°) or combined shift/scale",
      deltaNum: -2.6,
      deltaStr: "-0.76 to -2.60 pp",
      tone: "neg",
      decision: "Rejected",
      xaiWhy: "Clips or scales brain boundaries; dropped Moderate recall to 9/10 on Seed 42."
    },
    {
      factor: "Alternative Backbones (EffNet-B0 / Swin-Tiny)",
      detail: "Swapped ResNet-18 for EfficientNet-B0 or Swin Transformer",
      deltaNum: -23.68,
      deltaStr: "-1.74 to -23.68 pp",
      tone: "neg",
      decision: "Rejected (Ph2 ViT/CBAM: 0 runs)",
      xaiWhy: "Swin-Tiny's shifted patch windows starved on 4,480 small 2D slices (22/30 Mod); ResNet-18's 4 conv stages generalized cleanly."
    },
    {
      factor: "Intensity Jitter (±6% Bright/Contrast/Gamma)",
      detail: "Random contrast perturbations during training",
      deltaNum: -0.24,
      deltaStr: "-0.24 pp Macro-F1 (-4.76 pp Mod)",
      tone: "neg",
      decision: "Rejected",
      xaiWhy: "Blurs subtle gray-white matter brightness ratios needed for separating adjacent dementia stages."
    },
    {
      factor: "Label Smoothing (0.05) + 24.89× Class Weight",
      detail: "Soft targets combined with heavy minority weighting",
      deltaNum: -4.72,
      deltaStr: "-4.72 pp Acc (-17.9 pp F1)",
      tone: "neg",
      decision: "Rejected",
      xaiWhy: "Amplified Moderate false-positive gradients across Healthy/Very Mild scans (Moderate precision dropped to 20-22%)."
    },
    {
      factor: "AdamW Optimizer + Cosine LR + Min Loss",
      detail: "Decoupled weight decay with warm-up and cosine schedule",
      deltaNum: 1.94,
      deltaStr: "+1.94 pp (98.85% 3-seed mean)",
      tone: "pos",
      decision: "Promoted",
      xaiWhy: "Halved validation loss (0.0757 to 0.0407) while stabilizing per-seed spatial heatmaps."
    },
    {
      factor: "3-Seed Softmax Averaging (Seeds 17, 42, 2026)",
      detail: "Equal-weight mean probability across 3 random initializations",
      deltaNum: 0.73,
      deltaStr: "+0.73 pp → 99.58% Val / 99.06% Test",
      tone: "pos",
      decision: "Final Frozen Ensemble",
      xaiWhy: "Smooths single-seed hotspot variance, cutting validation errors from 7–14 per seed down to 4 total."
    }
  ];

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isSafeDataImageUri(val) {
    return typeof val === "string" && /^data:image\/(?:png|jpeg|jpg|webp);base64,[A-Za-z0-9+/=\s]+$/i.test(val.trim());
  }

  function fmtCorrHuman(val, fallback) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return fallback || "Map went blank (depends on training)";
    }
    var n = Number(val);
    var pct = Math.round(n * 100);
    if (n < -0.05) return n.toFixed(2) + " (" + Math.abs(pct) + "% inverted)";
    if (n < 0.25) return n.toFixed(2) + " (near-zero overlap)";
    return n.toFixed(2) + " (" + pct + "% spatial match)";
  }

  function buildZoneOverlaySvg(zones, prepImgB64) {
    if (!Array.isArray(zones) || !zones.length) return "";
    var maxAbs = 1.0;
    zones.forEach(function (z) {
      var a = Math.abs(Number(z.importance_drop_pp || 0));
      if (a > maxAbs) maxAbs = a;
    });

    var rectsHtml = zones.map(function (z) {
      var r = z.rect || [0, 0, 112, 112];
      var drop = Number(z.importance_drop_pp || 0);
      var intensity = Math.min(0.68, 0.14 + (Math.abs(drop) / Math.max(1, maxAbs)) * 0.54);
      var fillCol = drop >= 0.05 ? "rgba(37, 99, 235, " + intensity.toFixed(2) + ")"
        : drop <= -0.05 ? "rgba(217, 119, 6, " + intensity.toFixed(2) + ")"
        : "rgba(100, 116, 139, 0.15)";
      var strokeCol = drop >= 0.05 ? "#60A5FA" : drop <= -0.05 ? "#FBBF24" : "#94A3B8";
      var cx = r[0] + r[2] / 2;
      var cy = r[1] + r[3] / 2;
      var shortTitle = z.zone_id === "center_midline" ? "Center" :
        z.zone_id === "upper_left" ? "Up-L" :
        z.zone_id === "upper_right" ? "Up-R" :
        z.zone_id === "lower_left" ? "Low-L" : "Low-R";
      var sign = drop > 0 ? "+" : "";
      return [
        '<rect x="' + r[0] + '" y="' + r[1] + '" width="' + r[2] + '" height="' + r[3] + '" fill="' + fillCol + '" stroke="' + strokeCol + '" stroke-width="1.5"/>',
        '<text x="' + cx + '" y="' + (cy - 4) + '" text-anchor="middle" font-size="11" font-weight="800" fill="#FFFFFF" stroke="#0F172A" stroke-width="2.5" paint-order="stroke">' + shortTitle + "</text>",
        '<text x="' + cx + '" y="' + (cy + 11) + '" text-anchor="middle" font-size="10.5" font-weight="800" fill="#FFFFFF" stroke="#0F172A" stroke-width="2.5" paint-order="stroke">' + sign + drop.toFixed(1) + "%</text>"
      ].join("");
    }).join("");

    return [
      '<div class="xai-zone-svg-wrap">',
      '  <svg viewBox="0 0 224 224" class="xai-zone-svg" role="img" aria-label="Five MRI spatial zones shaded by measured confidence drop">',
      isSafeDataImageUri(prepImgB64) ? '<image href="' + escapeHtml(prepImgB64) + '" x="0" y="0" width="224" height="224" preserveAspectRatio="none"/>' : '<rect x="0" y="0" width="224" height="224" fill="#0F172A"/>',
      rectsHtml,
      "  </svg>",
      '  <div class="xai-zone-legend"><span><i class="wb-dot is-non"></i>Blue = supports prediction when visible (+% drop if hidden)</span><span><i class="wb-dot is-mild"></i>Amber = competing cue (-%)</span></div>',
      "</div>"
    ].join("");
  }

  function buildHistogramSvg(prepEntries) {
    if (!Array.isArray(prepEntries) || prepEntries.length === 0) return "";
    var colors = { raw: "#1D4ED8", he: "#D97706", clahe: "#0D9488" };
    var labels = { raw: "Raw Gray (Ensemble)", he: "Global HE", clahe: "CLAHE (8×8)" };
    var w = 520;
    var h = 166;
    var padL = 40;
    var padR = 14;
    var padT = 26;
    var padB = 26;
    var innerW = w - padL - padR;
    var innerH = h - padT - padB;

    // Scale Y-axis to brain tissue bins [1..15] so the 50%+ black background spike at bin 0 does not flatten tissue curves.
    var maxTissuePct = 10;
    var bgPeakPct = 0;
    prepEntries.forEach(function (entry) {
      var arr = (entry.hist && entry.hist.bins_pct) || [];
      if (arr.length && arr[0] > bgPeakPct) bgPeakPct = arr[0];
      for (var bi = 1; bi < arr.length; bi += 1) {
        if (arr[bi] > maxTissuePct) maxTissuePct = arr[bi];
      }
    });
    var scaleCeil = Math.min(100, Math.max(12, Math.ceil(maxTissuePct / 4) * 4));

    var linesHtml = prepEntries.map(function (entry) {
      var arr = (entry.hist && entry.hist.bins_pct) || [];
      if (arr.length < 2) return "";
      var pts = arr.slice(1).map(function (v, idx) {
        var x = padL + (idx / Math.max(1, arr.length - 2)) * innerW;
        var y = padT + innerH - Math.min(1, v / scaleCeil) * innerH;
        return x.toFixed(1) + "," + y.toFixed(1);
      }).join(" ");
      var col = colors[entry.key] || "#64748B";
      var dash = entry.key === "he" ? ' stroke-dasharray="5 3"' : (entry.key === "clahe" ? ' stroke-dasharray="2 2"' : "");
      return '<polyline points="' + pts + '" fill="none" stroke="' + col + '" stroke-width="2.6"' + dash + "/>";
    }).join("");

    var legendHtml = prepEntries.map(function (entry, i) {
      var col = colors[entry.key] || "#64748B";
      var x = padL + i * 150;
      return '<rect x="' + x + '" y="6" width="12" height="4" rx="2" fill="' + col + '"/><text x="' + (x + 16) + '" y="11" font-size="10" font-weight="700" fill="var(--text-primary)">' + escapeHtml(labels[entry.key] || entry.key) + "</text>";
    }).join("");

    var midVal = Math.round(scaleCeil / 2);
    var midY = (padT + innerH / 2).toFixed(1);

    return [
      '<svg viewBox="0 0 ' + w + " " + h + '" class="xai-hist-svg" role="img" aria-label="Brain tissue brightness curves comparing Raw, HE, and CLAHE across intensity bins 16 to 255">',
      legendHtml,
      '  <text x="' + (w - padR) + '" y="21" text-anchor="end" font-size="9" font-weight="600" fill="var(--text-muted)">Tissue zoom (bin 0 bg ' + bgPeakPct.toFixed(0) + '% excluded)</text>',
      '  <line x1="' + padL + '" y1="' + midY + '" x2="' + (w - padR) + '" y2="' + midY + '" stroke="var(--border-color)" stroke-dasharray="4 4"/>',
      '  <line x1="' + padL + '" y1="' + (padT + innerH) + '" x2="' + (w - padR) + '" y2="' + (padT + innerH) + '" stroke="var(--border-dark)" stroke-width="1.4"/>',
      '  <line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (padT + innerH) + '" stroke="var(--border-dark)" stroke-width="1.2"/>',
      '  <text x="4" y="' + (padT + 8) + '" font-size="9.5" fill="var(--text-muted)">' + scaleCeil + "%</text>",
      '  <text x="4" y="' + midY + '" font-size="9.5" fill="var(--text-muted)">' + midVal + "%</text>",
      '  <text x="4" y="' + (padT + innerH) + '" font-size="9.5" fill="var(--text-muted)">0%</text>',
      '  <text x="' + padL + '" y="' + (h - 6) + '" font-size="9.5" fill="var(--text-muted)">Low Tissue (16)</text>',
      '  <text x="' + (padL + innerW / 2) + '" y="' + (h - 6) + '" text-anchor="middle" font-size="9.5" fill="var(--text-muted)">Mid-Gray Matter</text>',
      '  <text x="' + (w - padR) + '" y="' + (h - 6) + '" text-anchor="end" font-size="9.5" fill="var(--text-muted)">Bright Pixels (255)</text>',
      linesHtml,
      "</svg>"
    ].join("");
  }

  function createXaiLab(options) {
    var opts = options || {};
    var host = opts.host;
    if (!host) return null;
    var onGoToAnalyze = typeof opts.onGoToAnalyze === "function" ? opts.onGoToAnalyze : function () {};

    var state = {
      activeLab: "live", // live | trials | stage08
      latestRunId: "",
      latestRunFilename: "",
      deepStatus: "idle",
      deepData: null,
      deepError: "",
      samplesStatus: "idle",
      samples: [],
      stage08Status: "idle",
      stage08Data: null,
      stage08Error: "",
      selectedCaseId: "VAL_MOD_OK_1",
      activeSeedView: "overlay",
      activeCfView: "overlay"
    };

    function fetchStage08() {
      if (state.stage08Status === "loading") return Promise.resolve();
      if (global.location && global.location.protocol === "file:") {
        state.stage08Status = "error";
        state.stage08Error = "Serve app via FastAPI (http://127.0.0.1:8000) to inspect Stage 08 verification cases.";
        render();
        return Promise.resolve();
      }
      state.stage08Status = "loading";
      render();
      return fetch("/api/xai/stage08", { cache: "no-store" })
        .then(function (resp) {
          return resp.json().catch(function () { return {}; }).then(function (d) { return { ok: resp.ok, d: d }; });
        })
        .then(function (res) {
          if (!res.ok || !Array.isArray(res.d.records)) {
            throw new Error(res.d.detail || "Sanity verification data unavailable.");
          }
          state.stage08Data = res.d;
          state.stage08Status = "ready";
          if (!res.d.records.some(function (r) { return r.sample_id === state.selectedCaseId; })) {
            state.selectedCaseId = res.d.records[0] ? res.d.records[0].sample_id : "";
          }
        })
        .catch(function (err) {
          state.stage08Status = "error";
          state.stage08Error = (err && err.message) || "Failed loading sanity verification cases.";
        })
        .finally(render);
    }

    function fetchValidationSamples() {
      if (state.samplesStatus === "loading" || state.samplesStatus === "ready") return;
      if (global.location && global.location.protocol === "file:") return;
      state.samplesStatus = "loading";
      fetch("/api/sample-images", { cache: "no-store" })
        .then(function (r) { return r.json().catch(function () { return {}; }).then(function (d) { return { ok: r.ok, d: d }; }); })
        .then(function (res) {
          if (res.ok && Array.isArray(res.d.samples)) {
            state.samples = res.d.samples;
            state.samplesStatus = "ready";
          } else {
            state.samplesStatus = "error";
          }
        })
        .catch(function () { state.samplesStatus = "error"; })
        .finally(render);
    }

    function runDeepInspect(runId, filenameLabel) {
      if (!runId) return Promise.resolve();
      state.latestRunId = runId;
      if (filenameLabel) state.latestRunFilename = filenameLabel;
      state.deepStatus = "loading";
      state.deepError = "";
      render();

      return fetch("/api/xai/deep-inspect/" + encodeURIComponent(runId), {
        method: "POST",
        headers: { Accept: "application/json" }
      })
        .then(function (resp) {
          return resp.json().catch(function () { return {}; }).then(function (d) { return { ok: resp.ok, status: resp.status, d: d }; });
        })
        .then(function (res) {
          if (!res.ok) {
            throw new Error(res.d.detail || ("HTTP " + res.status + " while running explainability breakdown."));
          }
          state.deepData = res.d;
          state.deepStatus = "ready";
        })
        .catch(function (err) {
          state.deepStatus = "error";
          state.deepError = (err && err.message) || "Could not run live XAI breakdown.";
        })
        .finally(render);
    }

    function quickAnalyzeAndInspect(sample) {
      if (!sample || !sample.path) return;
      state.deepStatus = "loading";
      state.deepError = "";
      state.latestRunFilename = String(sample.class_name || sample.filename || "Sample MRI");
      render();

      fetch("/api/analyze-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_path: sample.path })
      })
        .then(function (r) { return r.json().catch(function () { return {}; }).then(function (d) { return { ok: r.ok, d: d }; }); })
        .then(function (res) {
          if (!res.ok || !res.d.run_id) {
            throw new Error(res.d.detail || "Validation sample analysis failed.");
          }
          return runDeepInspect(res.d.run_id, sample.class_name + " (" + (sample.filename || "val sample") + ")");
        })
        .catch(function (err) {
          state.deepStatus = "error";
          state.deepError = (err && err.message) || "Failed inspecting sample.";
          render();
        });
    }

    function renderQuickSampleStripHtml() {
      if (state.samplesStatus !== "ready" || !state.samples.length) return "";
      var btns = state.samples.map(function (sp, idx) {
        var thumb = isSafeDataImageUri(sp.thumbnail_b64) ? '<img class="alz-sample-thumb" src="' + escapeHtml(sp.thumbnail_b64) + '" alt="">' : "";
        return '<button type="button" class="alz-sample-chip" data-xai-sample="' + idx + '">' + thumb + '<span class="alz-sample-meta"><strong>' + escapeHtml(sp.class_name) + '</strong><small>Click to Explain Live</small></span></button>';
      }).join("");

      return [
        '<div class="xai-sampler-box">',
        '  <div class="xai-sampler-head">',
        '    <strong>Pick any Validation MRI Scan below for live XAI attribution tables &amp; heatmaps:</strong>',
        '    <span class="badge badge-outline">Validation Split Only (No Test Leak)</span>',
        "  </div>",
        '  <div class="alz-sample-grid">' + btns + "</div>",
        "</div>"
      ].join("");
    }

    function renderOcclusionSectionHtml(d) {
      var zones = d.regional_occlusion || [];
      if (!zones.length) return "";
      var rawPrep = (d.preprocessing_xai || []).find(function (p) { return p.key === "raw"; });
      var prepImg = rawPrep ? rawPrep.preprocessed_b64 : "";
      var maxAbsDrop = 1.0;
      zones.forEach(function (z) {
        var absV = Math.abs(Number(z.importance_drop_pp || 0));
        if (absV > maxAbsDrop) maxAbsDrop = absV;
      });

      var rowsHtml = zones.map(function (z) {
        var drop = Number(z.importance_drop_pp || 0);
        var barPct = Math.max(4, Math.min(100, (Math.abs(drop) / Math.max(0.5, maxAbsDrop)) * 100)).toFixed(0);
        var clsBar = drop >= 0.05 ? "is-support" : (drop <= -0.05 ? "is-oppose" : "is-neutral");
        var sign = drop > 0 ? "+" : "";
        var flipBadge = z.flipped_prediction
          ? '<span class="xai-impact-pill is-flip">Flipped &rarr; ' + escapeHtml(z.occluded_predicted_class) + "</span>"
          : '<span class="xai-impact-pill is-held">Held (' + escapeHtml(z.occluded_predicted_class) + ")</span>";
        var roleLabel = drop >= 1.0 ? "Key Supporting Region"
          : (drop >= 0.05 ? "Mild Supporting Cue"
          : (drop <= -0.05 ? "Competing / Distracting Cue" : "Minimal Effect"));

        return [
          "<tr>",
          "  <td><strong>" + escapeHtml(z.label) + "</strong><div class=\"xai-tbl-sub\">" + escapeHtml(roleLabel) + "</div></td>",
          "  <td><code>" + Number(z.occluded_prob_pct).toFixed(2) + "%</code></td>",
          '  <td><div class="xai-shap-bar-cell"><div class="xai-shap-track"><div class="xai-shap-fill ' + clsBar + '" style="width:' + barPct + '%"></div></div><code>' + sign + drop.toFixed(2) + "%</code></div></td>",
          "  <td><code>" + Number(z.gradcam_mean_energy_pct).toFixed(1) + "%</code></td>",
          "  <td>" + flipBadge + "</td>",
          "</tr>"
        ].join("");
      }).join("");

      return [
        '<section class="card">',
        '  <div class="card-header"><div class="card-title"><h3>1. SHAP-Style Regional Attribution Table (Live Masking Sensitivity)</h3></div><span class="wb-chip is-blue">Baseline Score: ' + Number(d.mean_softmax_pct).toFixed(2) + '%</span></div>',
        '  <div class="card-body">',
        '    <p class="xai-plain-intro">To give a concrete table like SHAP for images, we mask each of the 5 geometric brain regions with background black and re-run the frozen 3-model ensemble. <strong>Positive drop (+)</strong> proves that region was actively supporting the <strong>' + escapeHtml(d.predicted_class) + '</strong> prediction.</p>',
        '    <div class="xai-occ-grid mt-2">',
        buildZoneOverlaySvg(zones, prepImg),
        '      <div class="ens-table-scroll">',
        '        <table class="hist-detail-table xai-attr-table" aria-label="Regional occlusion attribution table">',
        "          <thead><tr><th>MRI Region Masked</th><th>Score Without Region</th><th>Confidence Drop (&Delta;%)</th><th>Grad-CAM Heat</th><th>Prediction Impact</th></tr></thead>",
        "          <tbody>" + rowsHtml + "</tbody>",
        "        </table>",
        "      </div>",
        "    </div>",
        "  </div>",
        "</section>"
      ].join("");
    }

    function renderLiveLabHtml() {
      var sampler = renderQuickSampleStripHtml();

      if (state.deepStatus === "loading") {
        return [
          '<div class="xai-lab-card card"><div class="card-body">',
          sampler,
          '  <div class="alz-progress-banner mt-3" role="status"><span class="alz-spinner" aria-hidden="true"></span><span>Computing 5-zone SHAP-style masking table, 3-model Grad-CAMs, counterfactual class shifts, and contrast curves&hellip;</span></div>',
          "</div></div>"
        ].join("");
      }

      if (state.deepStatus === "error") {
        return [
          '<div class="xai-lab-card card"><div class="card-body">',
          sampler,
          '  <div class="alz-alert is-error mt-3" role="alert"><strong>Explainability Breakdown Error</strong><p>' + escapeHtml(state.deepError) + "</p></div>",
          "</div></div>"
        ].join("");
      }

      if (state.deepStatus !== "ready" || !state.deepData) {
        return [
          '<div class="xai-lab-card card"><div class="card-body">',
          sampler,
          '  <div class="xai-empty-hero mt-3">',
          '    <h4>Select a Brain MRI Scan Above (or Upload Your Own) to Generate Live Explainability Tables</h4>',
          '    <p>Instead of showing static images, running a scan computes four interactive explanations on the spot:</p>',
          '    <div class="xai-feature-tri">',
          '      <div><strong>1. SHAP-Style Regional Masking Table</strong><span>Hides 5 geometric zones to measure exact % confidence drop and rank supporting regions.</span></div>',
          '      <div><strong>2. Agreement Across 3 Ensemble Models</strong><span>Shows whether Seed 17, Seed 42, and Seed 2026 focus on consistent areas before averaging.</span></div>',
          '      <div><strong>3. Competing Stage &amp; Contrast Tables</strong><span>Shows alternative class maps plus brightness/CAM shifts for HE &amp; CLAHE.</span></div>',
          "    </div>",
          '    <div class="mt-3"><button type="button" class="btn btn-primary btn-sm" id="btn-xai-goto-analyze">Go to Upload &amp; Analyze MRI</button></div>',
          "  </div>",
          "</div></div>"
        ].join("");
      }

      var d = state.deepData;
      var pair = d.inter_seed_spatial_r || {};
      var useHeatSeed = state.activeSeedView === "heatmap";
      var useHeatCf = state.activeCfView === "heatmap";

      var seedCardsHtml = (d.per_seed_cams || []).map(function (s, idx) {
        var imgSrc = useHeatSeed ? s.heatmap_b64 : s.overlay_b64;
        var agrees = s.predicted_class === d.predicted_class;
        return [
          '<div class="xai-img-card">',
          '  <div class="xai-img-head"><strong>Model #' + (idx + 1) + " (Seed " + escapeHtml(s.seed) + ')</strong><span class="badge ' + (agrees ? "badge-outline" : "badge-amber") + '">' + escapeHtml(s.predicted_class) + " (" + Number(s.target_class_prob_pct).toFixed(1) + "%)</span></div>",
          '  <div class="xai-img-box"><img src="' + escapeHtml(imgSrc) + '" alt="Grad-CAM heatmap from ensemble member seed ' + escapeHtml(s.seed) + '"></div>',
          '  <div class="xai-img-foot"><span>Vote Weight: 33.3%</span><span>Check ID: <code>' + escapeHtml(s.sha256_prefix.slice(0, 8)) + "</code></span></div>",
          "</div>"
        ].join("");
      }).join("");

      var cfCardsHtml = (d.counterfactual_cams || []).map(function (c) {
        var imgSrc = useHeatCf ? c.heatmap_b64 : c.overlay_b64;
        var relTxt = c.is_predicted ? "Winner (100% ref)" : fmtCorrHuman(c.pearson_r_vs_predicted);
        return [
          '<div class="xai-img-card' + (c.is_predicted ? " is-primary" : "") + '">',
          '  <div class="xai-img-head"><strong>' + escapeHtml(c.class_name) + '</strong><span class="badge badge-outline">' + Number(c.mean_softmax_pct).toFixed(2) + "%</span></div>",
          '  <div class="xai-img-box"><img src="' + escapeHtml(imgSrc) + '" alt="Evidence map for ' + escapeHtml(c.class_name) + '"></div>',
          '  <div class="xai-img-foot"><span>' + (c.is_predicted ? "Primary Choice" : "Alternative Check") + '</span><span>' + escapeHtml(relTxt) + "</span></div>",
          "</div>"
        ].join("");
      }).join("");

      var prepRowsHtml = (d.preprocessing_xai || []).map(function (p) {
        var agreeTxt = p.key === "raw" ? "Primary Ensemble" : (p.predicted_class === d.predicted_class ? "Agrees with Raw" : "Differs from Raw");
        return [
          "<tr>",
          "  <td><strong>" + escapeHtml(p.label) + "</strong><div class=\"xai-tbl-sub\">" + escapeHtml(p.role) + "</div></td>",
          "  <td>" + escapeHtml(p.predicted_class) + " (" + Number(p.confidence_pct).toFixed(1) + "%)</td>",
          "  <td>" + escapeHtml(p.key === "raw" ? "100% baseline" : fmtCorrHuman(p.pearson_r_vs_raw_cam)) + "</td>",
          "  <td>" + escapeHtml(agreeTxt) + "</td>",
          "</tr>"
        ].join("");
      }).join("");

      var prepCardsHtml = (d.preprocessing_xai || []).map(function (p) {
        return [
          '<div class="xai-prep-mini">',
          '  <div class="xai-img-head"><strong>' + escapeHtml(p.key === "raw" ? "Raw (Winner)" : p.key.toUpperCase() + " Ref") + '</strong><span class="badge badge-outline">' + Number(p.confidence_pct).toFixed(1) + "%</span></div>",
          '  <div class="xai-prep-pair">',
          '    <img src="' + escapeHtml(p.preprocessed_b64) + '" alt="Input view for ' + escapeHtml(p.label) + '">',
          '    <img src="' + escapeHtml(p.overlay_b64) + '" alt="Grad-CAM overlay for ' + escapeHtml(p.label) + '">',
          "  </div>",
          "</div>"
        ].join("");
      }).join("");

      var agreeMeanPct = pair.mean_inter_seed_r != null ? Math.round(Number(pair.mean_inter_seed_r) * 100) + "%" : "N/A";

      return [
        '<div class="xai-live-stack">',
        sampler,
        '  <div class="card"><div class="card-body xai-run-bar">',
        '    <div><strong>Currently Explaining:</strong> ' + escapeHtml(state.latestRunFilename || d.run_id) + ' &middot; Predicted <strong>' + escapeHtml(d.predicted_class) + "</strong> (" + Number(d.mean_softmax_pct).toFixed(2) + "% uncalibrated score)</div>",
        '    <div class="xai-corr-badges">',
        '      <span class="wb-chip is-blue">Spatial Agreement Across 3 Seeds: ' + escapeHtml(agreeMeanPct) + "</span>",
        '      <a class="btn btn-primary btn-xs" href="/api/report/' + encodeURIComponent(d.run_id) + '" download="BrainScope_Report_' + escapeHtml(d.run_id) + '.pdf">Download 1-Page PDF</a>',
        "    </div>",
        "  </div></div>",

        renderOcclusionSectionHtml(d),

        '  <section class="card"><div class="card-header"><div class="card-title"><h3>2. Do All 3 Models Focus on the Same Region? (Seed Consistency)</h3></div>',
        '    <div class="gcam-ctrl-group"><button type="button" class="btn btn-xs ' + (!useHeatSeed ? "btn-primary" : "btn-outline") + '" data-xai-seed-mode="overlay">Overlay</button><button type="button" class="btn btn-xs ' + (useHeatSeed ? "btn-primary" : "btn-outline") + '" data-xai-seed-mode="heatmap">Heatmap</button></div>',
        '  </div><div class="card-body">',
        '    <div class="xai-tri-grid">' + seedCardsHtml + "</div>",
        '    <p class="xai-caption-note">Average spatial match between the three independently trained models: <strong>' + escapeHtml(agreeMeanPct) + "</strong> (Seed 17 vs 42: " + fmtCorrHuman(pair.seed17_vs_42) + "; Seed 42 vs 2026: " + fmtCorrHuman(pair.seed42_vs_2026) + ").</p>",
        "  </div></section>",

        '  <section class="card"><div class="card-header"><div class="card-title"><h3>3. Competing Stage Explanations (Counterfactual Class Views)</h3></div>',
        '    <div class="gcam-ctrl-group"><button type="button" class="btn btn-xs ' + (!useHeatCf ? "btn-primary" : "btn-outline") + '" data-xai-cf-mode="overlay">Overlay</button><button type="button" class="btn btn-xs ' + (useHeatCf ? "btn-primary" : "btn-outline") + '" data-xai-cf-mode="heatmap">Heatmap</button></div>',
        '  </div><div class="card-body">',
        '    <div class="xai-quad-grid">' + cfCardsHtml + "</div>",
        '    <p class="xai-caption-note">Shows where the ensemble looks when asked to find evidence for each of the four dementia stages separately.</p>',
        "  </div></section>",

        '  <section class="card"><div class="card-header"><div class="card-title"><h3>4. Preprocessing Impact on Pixel Tones &amp; Attention (Raw vs. HE vs. CLAHE)</h3></div></div>',
        '    <div class="card-body">',
        '      <div class="xai-prep-split">',
        '        <div class="xai-hist-box"><h4>Brightness Curve Comparison (0 = Black &rarr; 255 = White)</h4>' + buildHistogramSvg(d.preprocessing_xai) + "</div>",
        '        <div class="xai-prep-cards">' + prepCardsHtml + "</div>",
        "      </div>",
        '      <div class="ens-table-scroll mt-3"><table class="hist-detail-table" aria-label="Contrast preprocessing effect table"><thead><tr><th>Preprocessing Variant</th><th>Output &amp; Score</th><th>Heatmap Overlap vs. Raw</th><th>Agreement</th></tr></thead><tbody>' + prepRowsHtml + "</tbody></table></div>",
        "    </div>",
        "  </section>",
        "</div>"
      ].join("");
    }

    function renderTrialsLabHtml() {
      var rowsHtml = EXPERIMENT_ATTRIBUTION_ROWS.map(function (r) {
        var barW = r.tone === "base" ? 68 : Math.min(100, Math.max(8, Math.round(Math.abs(r.deltaNum) * 4.5)));
        var barCls = r.tone === "pos" ? "is-support" : (r.tone === "neg" ? "is-oppose" : "is-neutral");
        var badgeCls = r.decision.indexOf("Rejected") >= 0 ? "is-rejected-badge" : (r.tone === "pos" ? "is-winner-badge" : "");
        return [
          "<tr>",
          "  <td><strong>" + escapeHtml(r.factor) + '</strong><div class="xai-tbl-sub">' + escapeHtml(r.detail) + "</div></td>",
          '  <td><div class="xai-shap-bar-cell"><div class="xai-shap-track"><div class="xai-shap-fill ' + barCls + '" style="width:' + barW + '%"></div></div><code>' + escapeHtml(r.deltaStr) + "</code></div></td>",
          '  <td><span class="xai-dec-pill ' + badgeCls + '">' + escapeHtml(r.decision) + "</span></td>",
          "  <td>" + escapeHtml(r.xaiWhy) + "</td>",
          "</tr>"
        ].join("");
      }).join("");

      return [
        '<section class="card">',
        '  <div class="card-header"><div class="card-title"><h3>Experiment Impact Attribution Table (Why Each Trial &amp; Model Contributed or Failed)</h3></div><span class="wb-chip is-blue">SHAP-Style Project Summary</span></div>',
        '  <div class="card-body">',
        '    <p class="xai-plain-intro">Starting from the clean unrotated ResNet-18 baseline (<code>95.49%</code>), this attribution table shows the measured accuracy impact (<code>+ / -</code>) of every preprocessing filter, augmentation test, backbone swap, loss experiment, and multi-seed ensemble step—along with the explainability reason behind each outcome.</p>',
        '    <div class="ens-table-scroll mt-2">',
        '      <table class="hist-detail-table xai-attr-table" aria-label="Experiment attribution waterfall table">',
        "        <thead><tr><th>Experiment / Design Choice</th><th>Measured Validation Impact</th><th>Final Status</th><th>Explainability Finding (Why)</th></tr></thead>",
        "        <tbody>" + rowsHtml + "</tbody>",
        "      </table>",
        "    </div>",
        "  </div>",
        "</section>",
        '<section class="card mt-3"><div class="card-header"><div class="card-title"><h3>What Explainable AI Can and Cannot Prove (Clinical Safety Boundaries)</h3></div><span class="badge badge-outline">RSNA CLAIM 2024</span></div>',
        '  <div class="card-body xai-scope-grid">',
        '    <div class="xai-scope-box is-good"><strong>Verified by Tests</strong><ul><li><strong>No dangling hooks:</strong> PyTorch gradient hooks always clear cleanly after every image.</li><li><strong>Trained-weight sensitivity:</strong> Randomizing model parameters makes 3 of 8 Stage 08 maps collapse blank, and flipping the target class reverses focus.</li><li><strong>Stable across seeds:</strong> Averaging three models smooths random per-seed hotspot noise.</li></ul></div>',
        '    <div class="xai-scope-box is-limit"><strong>Explicit Boundaries (Cannot Claim)</strong><ul><li><strong>No clinical region masks:</strong> The Kaggle dataset has zero radiologist drawings or segmentations—red zones show coarse model sensitivity, not proven brain lesions.</li><li><strong>Coarse 7&times;7 grid:</strong> Grad-CAM is upscaled 32&times; from the final feature map, so separate patients still share ~68% average overlap from centered axial slice framing.</li><li><strong>Uncalibrated percentages:</strong> Outputs are raw softmax averages, not calibrated clinical probabilities.</li></ul></div>',
        "  </div>",
        "</section>"
      ].join("");
    }

    function renderStage08LabHtml() {
      if (state.stage08Status === "loading") {
        return '<div class="card"><div class="card-body"><div class="alz-progress-banner"><span class="alz-spinner" aria-hidden="true"></span><span>Loading Stage 08 verification cases&hellip;</span></div></div></div>';
      }
      if (state.stage08Status === "error" || !state.stage08Data) {
        return '<div class="card"><div class="card-body"><div class="alz-alert is-error"><strong>Verification Audit Unavailable</strong><p>' + escapeHtml(state.stage08Error || "Could not load /api/xai/stage08.") + '</p><button type="button" class="btn btn-secondary btn-sm mt-2" id="btn-xai-retry-s08">Retry</button></div></div></div>';
      }

      var data = state.stage08Data;
      var recs = data.records || [];
      var activeRec = recs.find(function (r) { return r.sample_id === state.selectedCaseId; }) || recs[0];

      var caseBtns = recs.map(function (r) {
        var isSel = activeRec && r.sample_id === activeRec.sample_id;
        var fb = STAGE08_FALLBACK_LABELS[r.sample_id] || { title: r.sample_id, badge: r.category };
        var label = r.display_title
          ? r.display_title
              .replace(" Dementia Slice", "")
              .replace(" Dementia Fixed by ±5° Tilt", " (±5° Fix)")
              .replace(" Fixed by ±5° Tilt", " (±5° Fix)")
              .replace(" Error Case", " (Error)")
              .replace(" Slice", "")
          : fb.title;
        var badge = r.category_label || fb.badge;
        return '<button type="button" class="xai-case-pill' + (isSel ? " is-active" : "") + '" data-s08-case="' + escapeHtml(r.sample_id) + '"><strong>' + escapeHtml(label) + "</strong><span>" + escapeHtml(badge) + "</span></button>";
      }).join("");

      var caseDetailHtml = "";
      if (activeRec) {
        var sNo = activeRec.sim_vs_no_aug || {};
        var sAlt = activeRec.sim_vs_alt_target || {};
        var sTop = activeRec.sim_vs_top_block_rand || {};
        var sFull = activeRec.sim_vs_full_rand || {};
        var fbActive = STAGE08_FALLBACK_LABELS[activeRec.sample_id] || { title: activeRec.sample_id, badge: activeRec.category };
        var titleText = activeRec.display_title || fbActive.title;
        var badgeText = activeRec.category_label || fbActive.badge;
        var summaryText = activeRec.plain_summary || "";

        caseDetailHtml = [
          '<div class="xai-s08-case-card mt-3">',
          '  <div class="xai-s08-case-head">',
          '    <div><h4>' + escapeHtml(titleText) + ' &middot; Ground Truth: ' + escapeHtml(activeRec.true_class) + "</h4>",
          '    <p>Unrotated Model Pred: <strong>' + escapeHtml(activeRec.ref_predicted) + '</strong> &middot; Selected ±5° Model Pred: <strong>' + escapeHtml(activeRec.selected_predicted) + "</strong> (" + (Number(activeRec.selected_uncalibrated_softmax) * 100).toFixed(1) + "% uncal.)</p></div>",
          '    <span class="wb-chip ' + (activeRec.category === "both_correct" ? "is-blue" : "is-amber") + '">' + escapeHtml(badgeText) + "</span>",
          "  </div>",
          summaryText ? '<p class="xai-plain-intro mb-2">' + escapeHtml(summaryText) + "</p>" : "",
          activeRec.strip_url
            ? '<div class="xai-s08-strip-wrap"><img class="xai-s08-strip-img" src="' + escapeHtml(activeRec.strip_url) + '" alt="Stage 08 visual sanity strip for ' + escapeHtml(titleText) + '"></div>'
            : "",
          '  <div class="xai-s08-metrics-row">',
          '    <div class="xai-m-tile"><span>Match With Unrotated Model</span><strong>' + escapeHtml(fmtCorrHuman(sNo.pearson_r)) + "</strong></div>",
          '    <div class="xai-m-tile"><span>Focus Change on Wrong Class</span><strong>' + escapeHtml(fmtCorrHuman(sAlt.pearson_r)) + "</strong></div>",
          '    <div class="xai-m-tile"><span>After Final-Layer Destruction</span><strong>' + escapeHtml(fmtCorrHuman(sTop.pearson_r)) + "</strong></div>",
          '    <div class="xai-m-tile"><span>Untrained Random Model</span><strong>' + escapeHtml(fmtCorrHuman(sFull.pearson_r, "Map went blank (NaN)")) + "</strong></div>",
          "  </div>",
          "</div>"
        ].join("");
      }

      return [
        '<section class="card"><div class="card-header"><div class="card-title"><h3>Visual Sanity Verification Across 8 Real Validation MRI Scans (0 Test Scans)</h3></div><span class="badge badge-outline">Adebayo Sanity Protocol</span></div>',
        '  <div class="card-body">',
        '    <p class="xai-plain-intro">To prove Grad-CAM actually reads learned Alzheimer patterns rather than just copying bright edges, Stage 08 destroyed model weights step-by-step and flipped the target label across 8 validation cases:</p>',
        '    <div class="xai-agg-strip mt-2">',
        '      <div><span>Target Class Switched</span><strong>Average -12% Flip (Focus Moves)</strong></div>',
        '      <div><span>Final Layers Randomized</span><strong>Drops to 16% Overlap</strong></div>',
        '      <div><span>Full Model Randomized</span><strong>3 of 8 Maps Blank (0 Output)</strong></div>',
        '      <div><span>Coarse 7&times;7 Shared Outline</span><strong>68% Cross-Scan Baseline</strong></div>',
        "    </div>",
        '    <div class="xai-case-picker mt-3" role="tablist" aria-label="Sanity verification cases">' + caseBtns + "</div>",
        caseDetailHtml,
        "  </div>",
        "</section>"
      ].join("");
    }

    function bindEvents() {
      host.querySelectorAll("[data-xai-lab]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var next = btn.getAttribute("data-xai-lab");
          if (next === state.activeLab) return;
          state.activeLab = next;
          if (next === "stage08" && state.stage08Status === "idle") {
            fetchStage08();
          } else {
            render();
          }
        });
      });

      host.querySelectorAll("[data-xai-sample]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var idx = Number(btn.getAttribute("data-xai-sample"));
          if (!isNaN(idx) && state.samples[idx]) {
            quickAnalyzeAndInspect(state.samples[idx]);
          }
        });
      });

      host.querySelectorAll("[data-xai-seed-mode]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          state.activeSeedView = btn.getAttribute("data-xai-seed-mode") === "heatmap" ? "heatmap" : "overlay";
          render();
        });
      });

      host.querySelectorAll("[data-xai-cf-mode]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          state.activeCfView = btn.getAttribute("data-xai-cf-mode") === "heatmap" ? "heatmap" : "overlay";
          render();
        });
      });

      host.querySelectorAll("[data-s08-case]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          state.selectedCaseId = btn.getAttribute("data-s08-case") || "VAL_MOD_OK_1";
          render();
        });
      });

      var goAnalyze = host.querySelector("#btn-xai-goto-analyze");
      if (goAnalyze) {
        goAnalyze.addEventListener("click", function () {
          onGoToAnalyze();
        });
      }

      var retryS08 = host.querySelector("#btn-xai-retry-s08");
      if (retryS08) {
        retryS08.addEventListener("click", function () {
          fetchStage08();
        });
      }
    }

    function render() {
      var bodyHtml = state.activeLab === "trials"
        ? renderTrialsLabHtml()
        : state.activeLab === "stage08"
        ? renderStage08LabHtml()
        : renderLiveLabHtml();

      host.innerHTML = [
        '<div class="xai-shell-stack">',
        '  <div class="xai-explainer-banner">',
        '    <div class="xai-exp-head"><strong>What Explainable AI Does Here</strong><span class="badge badge-outline">SHAP-Style Regional &amp; Experiment Tables + Grad-CAM</span></div>',
        '    <p>Standard <strong>SHAP</strong> scores spreadsheet columns (like <em>Age</em> or <em>MMSE</em>), whereas our MRI dataset has <strong>only 2D pixels</strong>. BrainScope-XAI provides visual <strong>Grad-CAM heatmaps</strong> alongside live <strong>Regional Masking Tables</strong> (hiding 5 zones of an MRI scan to measure exact % confidence drops) and a project-wide <strong>Experiment Impact Table</strong>.</p>',
        "  </div>",
        '  <div class="xai-kpi-strip">',
        '    <div class="xai-kpi-pill"><span>Visual Explanation Method</span><strong>Grad-CAM + 5-Zone Masking</strong></div>',
        '    <div class="xai-kpi-pill"><span>Ensemble Averaging</span><strong>3 Seeds (17, 42, 2026)</strong></div>',
        '    <div class="xai-kpi-pill"><span>Class Flip Sensitivity</span><strong>Focus Shifts Away (-12%)</strong></div>',
        '    <div class="xai-kpi-pill"><span>Safety Disclosure</span><strong>0 ROI Masks &middot; Uncalibrated</strong></div>',
        "  </div>",
        '  <div class="xai-lab-tabs" role="tablist" aria-label="Explainable AI lab views">',
        '    <button type="button" class="xai-tab-btn' + (state.activeLab === "live" ? " is-active" : "") + '" data-xai-lab="live" aria-selected="' + (state.activeLab === "live" ? "true" : "false") + '">1. Live Scan SHAP-Style Table &amp; Seeds</button>',
        '    <button type="button" class="xai-tab-btn' + (state.activeLab === "trials" ? " is-active" : "") + '" data-xai-lab="trials" aria-selected="' + (state.activeLab === "trials" ? "true" : "false") + '">2. Trial &amp; Error Impact Table</button>',
        '    <button type="button" class="xai-tab-btn' + (state.activeLab === "stage08" ? " is-active" : "") + '" data-xai-lab="stage08" aria-selected="' + (state.activeLab === "stage08" ? "true" : "false") + '">3. 8 Real Sanity Verification Cases</button>',
        "  </div>",
        '  <div class="xai-lab-body">' + bodyHtml + "</div>",
        "</div>"
      ].join("");

      bindEvents();
    }

    render();

    return Object.freeze({
      onSectionActivated: function () {
        if (state.samplesStatus === "idle") {
          fetchValidationSamples();
        }
        if (state.stage08Status === "idle") {
          fetchStage08();
        }
        if (state.latestRunId && state.deepStatus === "idle") {
          runDeepInspect(state.latestRunId, state.latestRunFilename);
        }
      },
      inspectRun: function (runId, filenameLabel) {
        state.activeLab = "live";
        return runDeepInspect(runId, filenameLabel);
      },
      setLatestRun: function (resultPayload) {
        if (!resultPayload || !resultPayload.run_id) return;
        if (state.latestRunId !== resultPayload.run_id) {
          state.latestRunId = resultPayload.run_id;
          state.latestRunFilename = resultPayload.filename || resultPayload.run_id;
          state.deepStatus = "idle";
          state.deepData = null;
        }
      },
      clearRun: function () {
        state.latestRunId = "";
        state.latestRunFilename = "";
        state.deepStatus = "idle";
        state.deepData = null;
        state.deepError = "";
        render();
      }
    });
  }

  global.BrainScopeXaiLab = Object.freeze({
    create: createXaiLab
  });
})(window);
