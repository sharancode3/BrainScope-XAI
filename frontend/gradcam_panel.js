/**
 * BrainScope-XAI — Stage 07 Exploratory Grad-CAM & Input Comparison Panel
 *
 * Replaces legacy 3-model Grad-CAM Tri-View & unvalidated neuroanatomical prose with:
 *  1. Original uploaded image (browser ObjectURL, zero heatmap)
 *  2. Model-prepared input (backend models.baseline.visualizations.preprocessed_b64)
 *  3. Ensemble Grad-CAM for the ensemble-predicted class (averaged Layer-4 seed maps)
 *
 * Archived HE / CLAHE references appear only when verified (no entry.error) inside
 * a collapsed optional comparison disclosure with matching geometry, scaling, and legend.
 */
(function (global) {
  "use strict";

  var DEFAULT_OPACITY_PCT = 40; // Matches pipeline.py:308 cv2.addWeighted(prep, 0.6, heat, 0.4, 0)
  var MIN_ZOOM = 100;
  var MAX_ZOOM = 300;
  var ZOOM_STEP = 25;

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isSafeDataImageUri(val) {
    if (typeof val !== "string") return false;
    return /^data:image\/(?:png|jpeg|jpg|webp);base64,[A-Za-z0-9+/=\s]+$/i.test(val.trim());
  }

  function isSafePreviewUrl(val) {
    if (typeof val !== "string" || !val) return false;
    return /^blob:/i.test(val) || isSafeDataImageUri(val);
  }

  function createPanelInstance(options) {
    var opts = options || {};
    var viewState = {
      mode: "overlay", // "overlay" | "heatmap"
      opacityPct: DEFAULT_OPACITY_PCT,
      zoomPct: 100,
      panX: 0,
      panY: 0
    };

    function resetViewState() {
      viewState.mode = "overlay";
      viewState.opacityPct = DEFAULT_OPACITY_PCT;
      viewState.zoomPct = 100;
      viewState.panX = 0;
      viewState.panY = 0;
    }

    function buildMissingBoxHtml(label, reason) {
      return [
        '<div class="gcam-missing-box" role="status">',
        "  <strong>" + escapeHtml(label) + " unavailable</strong>",
        "  <p>" + escapeHtml(reason) + "</p>",
        "</div>"
      ].join("");
    }

    function buildViewportWrapperHtml(innerHtml, altLabel, ariaId) {
      var transformStyle =
        "transform: translate(" + viewState.panX + "px, " + viewState.panY + "px) scale(" + (viewState.zoomPct / 100).toFixed(2) + ");";
      return [
        '<div class="gcam-viewport" tabindex="0" aria-labelledby="' + escapeHtml(ariaId) + '" aria-label="' + escapeHtml(altLabel) + '">',
        '  <div class="gcam-stage-transform" style="' + transformStyle + '">',
        innerHtml,
        "  </div>",
        "</div>"
      ].join("");
    }

    function buildLayer3VisualHtml(viz, predClass, ariaId) {
      var targetAria = ariaId || "gcam-cap-3";
      var hasPrep = isSafeDataImageUri(viz && viz.preprocessed_b64);
      var hasHeat = isSafeDataImageUri(viz && viz.heatmap_b64);
      var hasOverlay = isSafeDataImageUri(viz && viz.overlay_b64);

      if (viewState.mode === "heatmap") {
        if (!hasHeat) {
          return buildMissingBoxHtml(
            "Grad-CAM heatmap",
            "The backend did not return a valid JET heatmap data URI for this run."
          );
        }
        return buildViewportWrapperHtml(
          '<img class="gcam-img" src="' +
            escapeHtml(viz.heatmap_b64) +
            '" alt="Exploratory Layer-4 Grad-CAM heatmap for ' +
            escapeHtml(predClass) +
            '">',
          "Grad-CAM heatmap only for " + predClass,
          targetAria
        );
      }

      // Overlay mode: at default 40% render exact server-composited overlay_b64 when available;
      // when adjusted away from 40%, stack real preprocessed_b64 + real heatmap_b64 at requested alpha.
      if (viewState.opacityPct === DEFAULT_OPACITY_PCT && hasOverlay) {
        return buildViewportWrapperHtml(
          '<img class="gcam-img" src="' +
            escapeHtml(viz.overlay_b64) +
            '" alt="Exploratory 60/40 Layer-4 Grad-CAM overlay for ' +
            escapeHtml(predClass) +
            '">',
          "Grad-CAM 40% overlay for " + predClass,
          targetAria
        );
      }

      if (!hasPrep || !hasHeat) {
        if (hasOverlay && targetAria === "gcam-cap-3") {
          return buildMissingBoxHtml(
            "Adjustable overlay layers",
            "Prepared input or heatmap layer URI is malformed; switch back to 40% default or Heatmap mode."
          );
        }
        return buildMissingBoxHtml(
          "Grad-CAM overlay",
          "Prepared input or heatmap data URI was missing or invalid in the backend response."
        );
      }

      var alpha = (viewState.opacityPct / 100).toFixed(2);
      return buildViewportWrapperHtml(
        '<div class="gcam-composite-stack">' +
          '<img class="gcam-img gcam-base-layer" src="' +
          escapeHtml(viz.preprocessed_b64) +
          '" alt="Prepared 224 by 224 grayscale-RGB input under heatmap">' +
          '<img class="gcam-img gcam-heat-layer" src="' +
          escapeHtml(viz.heatmap_b64) +
          '" alt="Exploratory Grad-CAM heatmap overlay for ' +
          escapeHtml(predClass) +
          '" style="opacity:' +
          alpha +
          ';">' +
          "</div>",
        "Exploratory Grad-CAM overlay at " + viewState.opacityPct + "% opacity for " + predClass,
        targetAria
      );
    }

    function buildControlsHtml() {
      var isHeatmap = viewState.mode === "heatmap";
      var opacityText =
        viewState.opacityPct === DEFAULT_OPACITY_PCT
          ? viewState.opacityPct + "% (matches server 60/40 blend)"
          : viewState.opacityPct + "% overlay opacity";

      return [
        '<div class="gcam-controls-bar" role="region" aria-label="Synchronized Grad-CAM view controls">',
        '  <div class="gcam-ctrl-group" role="group" aria-label="Attribution display mode">',
        '    <button type="button" class="btn btn-sm ' + (!isHeatmap ? "btn-primary" : "btn-secondary") + '" data-gcam-mode="overlay" aria-pressed="' + (!isHeatmap ? "true" : "false") + '">Overlay</button>',
        '    <button type="button" class="btn btn-sm ' + (isHeatmap ? "btn-primary" : "btn-secondary") + '" data-gcam-mode="heatmap" aria-pressed="' + (isHeatmap ? "true" : "false") + '">Heatmap Only</button>',
        "  </div>",
        '  <div class="gcam-slider-group">',
        '    <label for="gcam-opacity-range" class="gcam-ctrl-label">Heatmap opacity: <output id="gcam-opacity-out" for="gcam-opacity-range">' + escapeHtml(opacityText) + "</output></label>",
        '    <input type="range" id="gcam-opacity-range" min="0" max="80" step="5" value="' + viewState.opacityPct + '"' + (isHeatmap ? " disabled" : "") + ">",
        "  </div>",
        '  <div class="gcam-ctrl-group" role="group" aria-label="Synchronized zoom and pan controls">',
        '    <button type="button" class="btn btn-secondary btn-sm" id="gcam-zoom-out" aria-label="Zoom out all panels" ' + (viewState.zoomPct <= MIN_ZOOM ? "disabled" : "") + ">&minus;</button>",
        '    <span class="gcam-zoom-readout" id="gcam-zoom-readout">' + viewState.zoomPct + "%</span>",
        '    <button type="button" class="btn btn-secondary btn-sm" id="gcam-zoom-in" aria-label="Zoom in all panels" ' + (viewState.zoomPct >= MAX_ZOOM ? "disabled" : "") + ">+</button>",
        '    <button type="button" class="btn btn-outline btn-sm" id="gcam-pan-left" aria-label="Pan left" ' + (viewState.zoomPct <= 100 ? "disabled" : "") + ">&larr;</button>",
        '    <button type="button" class="btn btn-outline btn-sm" id="gcam-pan-right" aria-label="Pan right" ' + (viewState.zoomPct <= 100 ? "disabled" : "") + ">&rarr;</button>",
        '    <button type="button" class="btn btn-outline btn-sm" id="gcam-pan-up" aria-label="Pan up" ' + (viewState.zoomPct <= 100 ? "disabled" : "") + ">&uarr;</button>",
        '    <button type="button" class="btn btn-outline btn-sm" id="gcam-pan-down" aria-label="Pan down" ' + (viewState.zoomPct <= 100 ? "disabled" : "") + ">&darr;</button>",
        '    <button type="button" class="btn btn-outline btn-sm" id="gcam-view-reset">Reset view</button>',
        "  </div>",
        "</div>"
      ].join("");
    }

    function buildLegendHtml() {
      return [
        '<div class="gcam-legend" role="note" aria-label="Grad-CAM intensity scale legend">',
        '  <div class="gcam-legend-head">',
        "    <strong>Per-scan min-max normalized Layer-4 activation scale (<code>COLORMAP_JET</code>, relative <code>[0.0, 1.0]</code> within this scan only):</strong>",
        "  </div>",
        '  <div class="gcam-legend-scale">',
        '    <span class="gcam-tick">0.00 (Blue: lowest post-ReLU influence)</span>',
        '    <div class="gcam-jet-bar" aria-hidden="true"></div>',
        '    <span class="gcam-tick">0.50 (Cyan / Green / Yellow: intermediate)</span>',
        '    <span class="gcam-tick">1.00 (Red: highest relative sensitivity in this slice)</span>',
        "  </div>",
        '  <p class="gcam-legend-note">Do not compare color brightness across different uploads as absolute intensity: each ensemble mean map is normalized independently per image via <code>(cam - min) / (max + 1e-8)</code>.</p>',
        "</div>"
      ].join("");
    }

    function buildRefProbPillsHtml(probs, topCls) {
      if (!probs || typeof probs !== "object") return "";
      var shortOrder = [
        ["Mild Demented", "Mild"],
        ["Moderate Demented", "Mod"],
        ["Non Demented", "Non"],
        ["Very Mild Demented", "V.Mild"]
      ];
      return '<div class="gcam-ref-probs">' + shortOrder.map(function (pair) {
        var v = typeof probs[pair[0]] === "number" ? (probs[pair[0]] * 100).toFixed(1) + "%" : "0.0%";
        var isTop = pair[0] === topCls;
        return '<span class="gcam-ref-pill' + (isTop ? " is-top" : "") + '">' + pair[1] + " <code>" + v + "</code></span>";
      }).join("") + "</div>";
    }

    function buildRefComparisonHtml(result, primaryClass) {
      var refEntries = ["he", "clahe"]
        .map(function (key) {
          var entry = (result.models && result.models[key]) || (result.reference_models && result.reference_models[key]);
          if (!entry || entry.error || entry.predicted_index === -1) return null;
          var viz = entry.visualizations || {};
          if (!isSafeDataImageUri(viz.heatmap_b64) && !isSafeDataImageUri(viz.overlay_b64)) return null;
          return { key: key, entry: entry, viz: viz };
        })
        .filter(Boolean);

      if (refEntries.length === 0) return "";

      var cardsHtml = refEntries
        .map(function (item) {
          var e = item.entry;
          var isHe = item.key === "he";
          var title = isHe ? "Global Histogram Equalization (HE)" : "CLAHE Contrast Enhancement (8×8)";
          var recipeNote = isHe
            ? "Global CDF equalization boosts background grain alongside anatomy (Phase 1 Val 95.21% vs Raw+±5° 96.91%)."
            : "Local 8×8 tile clip (2.0) sharpens tissue edges without full-slice blowout (Phase 1 Val 95.56%).";
          var scorePct = typeof e.confidence_pct === "number"
            ? e.confidence_pct
            : (typeof e.confidence === "number" ? e.confidence * 100 : null);
          var scoreStr = scorePct !== null ? scorePct.toFixed(2) + "%" : "N/A";
          var barW = scorePct !== null ? Math.max(0, Math.min(100, scorePct)).toFixed(2) : "0";
          var sameAsEnsemble = primaryClass && e.predicted_class === primaryClass;
          var agreeBadge = '<span class="gcam-agree-pill ' + (sameAsEnsemble ? "is-match" : "is-diff") + '">' +
            (sameAsEnsemble ? "Matches Ensemble Class" : "Differs from Ensemble") + "</span>";

          return [
            '<div class="gcam-ref-card">',
            '  <div class="gcam-ref-head">',
            "    <strong>" + escapeHtml(title) + "</strong>",
            '    <div class="gcam-ref-badges">' + agreeBadge + '<span class="badge badge-outline">Non-Voting</span></div>',
            "  </div>",
            '  <div class="gcam-ref-img-pair">',
            '    <div class="gcam-sub-panel">',
            '      <div class="gcam-sub-label" id="gcam-ref-prep-' + escapeHtml(item.key) + '">1. Preprocessed (224&times;224)</div>',
            isSafeDataImageUri(item.viz.preprocessed_b64)
              ? buildViewportWrapperHtml(
                  '<img class="gcam-img" src="' +
                    escapeHtml(item.viz.preprocessed_b64) +
                    '" alt="Archived reference preprocessed 224 by 224 image for ' +
                    escapeHtml(title) +
                    '">',
                  title + " preprocessed input",
                  "gcam-ref-prep-" + item.key
                )
              : buildMissingBoxHtml("Reference input", "Prepared reference image was not returned."),
            "    </div>",
            '    <div class="gcam-sub-panel">',
            '      <div class="gcam-sub-label" id="gcam-ref-cam-' + escapeHtml(item.key) + '">2. Ref Grad-CAM (' + escapeHtml(viewState.mode === "heatmap" ? "Heatmap" : viewState.opacityPct + "% overlay") + ")</div>",
            buildLayer3VisualHtml(item.viz, e.predicted_class, "gcam-ref-cam-" + item.key),
            "    </div>",
            "  </div>",
            '  <div class="gcam-ref-meter">',
            '    <div class="gcam-ref-score-row"><span>Ref class: <strong>' + escapeHtml(e.predicted_class) + '</strong></span><span>Uncalibrated: <code>' + escapeHtml(scoreStr) + "</code></span></div>",
            '    <div class="alz-score-track" aria-hidden="true"><div class="alz-score-fill" style="width:' + barW + '%"></div></div>',
            buildRefProbPillsHtml(e.probabilities, e.predicted_class),
            "  </div>",
            '  <p class="gcam-ref-note">' + escapeHtml(recipeNote) + "</p>",
            "</div>"
          ].join("");
        })
        .join("");

      return [
        '<section class="gcam-ref-section mt-3" aria-labelledby="gcam-ref-heading">',
        '  <div class="gcam-head-row">',
        "    <div>",
        '      <h4 id="gcam-ref-heading">Histogram Preprocessing &amp; Grad-CAM References (HE vs. CLAHE)</h4>',
        '      <p class="gcam-sub-lead">Legacy Phase 1 single-seed checkpoints compare histogram stretching and attention shifts. Primary prediction stays frozen Stage 15 Raw ensemble.</p>',
        "    </div>",
        '    <span class="badge badge-outline">Non-Voting Reference Only</span>',
        "  </div>",
        '  <div class="gcam-ref-visual-grid">' + cardsHtml + "</div>",
        "</section>"
      ].join("");
    }

    function buildIdleRefComparisonHtml() {
      var idleItems = [
        {
          title: "Global Histogram Equalization (HE)",
          sub: "Global CDF stretch across entire slice (Val 95.21%)"
        },
        {
          title: "CLAHE Contrast Enhancement (8×8)",
          sub: "Clipped 8×8 local histogram grid (Val 95.56%)"
        }
      ];
      return [
        '<section class="gcam-ref-section mt-3" aria-labelledby="gcam-ref-heading">',
        '  <div class="gcam-head-row">',
        "    <div>",
        '      <h4 id="gcam-ref-heading">Histogram Preprocessing &amp; Grad-CAM References (HE vs. CLAHE)</h4>',
        '      <p class="gcam-sub-lead">After running a slice, see HE &amp; CLAHE preprocessed inputs alongside synced Layer-4 Grad-CAM overlays.</p>',
        "    </div>",
        '    <span class="badge badge-outline">Non-Voting Reference Only</span>',
        "  </div>",
        '  <div class="gcam-ref-visual-grid">',
        idleItems.map(function (item) {
          return [
            '<div class="gcam-ref-card">',
            '  <div class="gcam-ref-head"><strong>' + escapeHtml(item.title) + '</strong><span class="badge badge-outline">Non-Voting</span></div>',
            '  <div class="gcam-ref-img-pair">',
            '    <div class="gcam-idle-slot gcam-idle-sm">224² Preprocessed</div>',
            '    <div class="gcam-idle-slot gcam-idle-sm">Ref Grad-CAM</div>',
            "  </div>",
            '  <p class="gcam-ref-note">' + escapeHtml(item.sub) + "</p>",
            "</div>"
          ].join("");
        }).join(""),
        "  </div>",
        "</section>"
      ].join("");
    }

    function renderInto(slot, result, previewUrl) {
      if (!slot || !result) return;

      var primary = (result.models && result.models.baseline) || result.selected_model;
      if (!primary || !primary.predicted_class) {
        slot.innerHTML = buildMissingBoxHtml(
          "Exploratory Grad-CAM attribution",
          "Ensemble response did not provide a verified primary entry."
        );
        return;
      }

      var predClass = String(primary.predicted_class);
      var viz = primary.visualizations || {};
      var hasOrig = isSafePreviewUrl(previewUrl);
      var hasPrep = isSafeDataImageUri(viz.preprocessed_b64);

      var panel1Content = hasOrig
        ? buildViewportWrapperHtml(
            '<img class="gcam-img gcam-img-orig" src="' +
              escapeHtml(previewUrl) +
              '" alt="Original unmodified uploaded brain MRI image">',
            "Original uploaded image without heatmap",
            "gcam-cap-1"
          )
        : buildMissingBoxHtml(
            "Original uploaded image",
            "Local preview URL is no longer available for this view."
          );

      var panel2Content = hasPrep
        ? buildViewportWrapperHtml(
            '<img class="gcam-img" src="' +
              escapeHtml(viz.preprocessed_b64) +
              '" alt="Backend model-prepared 224 by 224 grayscale-replicated RGB image prior to ImageNet normalization">',
            "Model-prepared 224 by 224 RGB image from backend",
            "gcam-cap-2"
          )
        : '<div class="gcam-text-fallback" role="status"><strong>Model-prepared image preview unavailable</strong><p>The backend did not return a valid <code>preprocessed_b64</code> image. Transform specification: OpenCV grayscale decode &rarr; <code>GRAY2RGB</code> &rarr; PIL bilinear resize (<code>224&times;224</code>) &rarr; ImageNet normalization (mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]).</p></div>';

      var panel3Content = buildLayer3VisualHtml(viz, predClass, "gcam-cap-3");

      slot.innerHTML = [
        '<div class="gcam-container" aria-labelledby="gcam-section-heading">',
        '  <div class="gcam-head-row">',
        '    <div>',
        '      <h4 id="gcam-section-heading">Grad-CAM Attribution &amp; Input Views (<code>layer4[-1]</code>)</h4>',
        '      <p class="gcam-sub-lead">Exploratory model attribution, not validated lesion localization.</p>',
        "    </div>",
        '    <span class="badge badge-outline">3-Seed Mean Attribution</span>',
        "  </div>",
        buildControlsHtml(),
        '  <div class="gcam-three-grid">',
        '    <figure class="gcam-panel">',
        '      <figcaption id="gcam-cap-1"><strong>1. Original upload</strong><span>' + escapeHtml(result.image_dimensions || "Native size") + " · no heatmap</span></figcaption>",
        panel1Content,
        "    </figure>",
        '    <figure class="gcam-panel">',
        '      <figcaption id="gcam-cap-2"><strong>2. Model input (224&times;224)</strong><span>Gray&rarr;3&times;RGB PIL bilinear before norm</span></figcaption>',
        panel2Content,
        "    </figure>",
        '    <figure class="gcam-panel">',
        '      <figcaption id="gcam-cap-3"><strong>3. Ensemble Grad-CAM</strong><span>Target: <code>' + escapeHtml(predClass) + "</code> (mean 17/42/2026)</span></figcaption>",
        panel3Content,
        "    </figure>",
        "  </div>",
        buildLegendHtml(),
        '  <details class="compact-disclosure mt-3">',
        "    <summary>Stage 08 sanity checks &amp; localization limits (no ROI masks or Dice/IoU available)</summary>",
        '    <div class="disclosure-body">',
        '      <ul class="hist-bullet-list">',
        "        <li><strong>Ensemble computation:</strong> Layer-4 Grad-CAM (<code>layer4[-1]</code>, <code>7&times;7</code> grid) is computed separately for seeds 17, 42, and 2026 targeting the ensemble-predicted class (<code>" + escapeHtml(predClass) + "</code>), averaged elementwise, min-max normalized, and upsampled to <code>224&times;224</code>. Forward hooks are removed inside <code>finally</code> (<code>0</code> dangling hooks).</li>",
        "        <li><strong>No anatomical localization metrics:</strong> Zero expert radiologist ROI masks, segmentation labels, or Dice/IoU localization scores exist in the dataset. Color highlights do not identify or prove anatomical lesions, biomarkers, hippocampal atrophy, or clinical severity.</li>",
        "        <li><strong>Reported Stage 08 sanity check metrics (8-case validation audit):</strong> Target-class switching gave <code>mean r = -0.1223</code> (supporting logit sensitivity); <code>layer4 + fc</code> parameter randomization gave <code>mean r = 0.1626</code> (with 3/8 cases retaining <code>0.48&ndash;0.52</code> overlap from shared early-layer <code>7&times;7</code> geometry); full-model randomization produced <code>3/8</code> all-zero (<code>NaN</code>) maps under ReLU; cross-input pairs averaged <code>mean r = 0.6826</code> due to coarse <code>7&times;7</code> resolution and uniform axial slice framing.</li>",
        "      </ul>",
        "    </div>",
        "  </details>",
        buildRefComparisonHtml(result, predClass),
        "</div>"
      ].join("");

      bindControls(slot, result, previewUrl);
    }

    function bindControls(slot, result, previewUrl) {
      slot.querySelectorAll("[data-gcam-mode]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          viewState.mode = btn.getAttribute("data-gcam-mode") === "heatmap" ? "heatmap" : "overlay";
          renderInto(slot, result, previewUrl);
          var focusEl = slot.querySelector('[data-gcam-mode="' + viewState.mode + '"]');
          if (focusEl) focusEl.focus();
        });
      });

      var range = slot.querySelector("#gcam-opacity-range");
      if (range) {
        range.addEventListener("input", function () {
          viewState.opacityPct = Number(range.value);
          var out = slot.querySelector("#gcam-opacity-out");
          if (out) {
            out.textContent =
              viewState.opacityPct === DEFAULT_OPACITY_PCT
                ? viewState.opacityPct + "% (matches server 60/40 blend)"
                : viewState.opacityPct + "% overlay opacity";
          }
          var heatLayers = slot.querySelectorAll(".gcam-heat-layer");
          if (heatLayers.length > 0) {
            var alpha = (viewState.opacityPct / 100).toFixed(2);
            heatLayers.forEach(function (img) {
              img.style.opacity = alpha;
            });
          } else if (viewState.opacityPct !== DEFAULT_OPACITY_PCT) {
            renderInto(slot, result, previewUrl);
            var restoredRange = slot.querySelector("#gcam-opacity-range");
            if (restoredRange) restoredRange.focus();
          }
        });
        range.addEventListener("change", function () {
          if (viewState.opacityPct === DEFAULT_OPACITY_PCT) {
            renderInto(slot, result, previewUrl);
            var restoredRange = slot.querySelector("#gcam-opacity-range");
            if (restoredRange) restoredRange.focus();
          }
        });
      }

      var zoomIn = slot.querySelector("#gcam-zoom-in");
      var zoomOut = slot.querySelector("#gcam-zoom-out");
      var panLeft = slot.querySelector("#gcam-pan-left");
      var panRight = slot.querySelector("#gcam-pan-right");
      var panUp = slot.querySelector("#gcam-pan-up");
      var panDown = slot.querySelector("#gcam-pan-down");
      var resetBtn = slot.querySelector("#gcam-view-reset");

      function applyTransformOnly() {
        var readout = slot.querySelector("#gcam-zoom-readout");
        if (readout) readout.textContent = viewState.zoomPct + "%";
        if (zoomIn) zoomIn.disabled = viewState.zoomPct >= MAX_ZOOM;
        if (zoomOut) zoomOut.disabled = viewState.zoomPct <= MIN_ZOOM;
        var panDisabled = viewState.zoomPct <= 100;
        if (panLeft) panLeft.disabled = panDisabled;
        if (panRight) panRight.disabled = panDisabled;
        if (panUp) panUp.disabled = panDisabled;
        if (panDown) panDown.disabled = panDisabled;

        var tr =
          "translate(" +
          viewState.panX +
          "px, " +
          viewState.panY +
          "px) scale(" +
          (viewState.zoomPct / 100).toFixed(2) +
          ")";
        slot.querySelectorAll(".gcam-stage-transform").forEach(function (el) {
          el.style.transform = tr;
        });
      }

      function clampPan() {
        var limit = Math.max(0, Math.round((viewState.zoomPct - 100) * 0.7));
        viewState.panX = Math.max(-limit, Math.min(limit, viewState.panX));
        viewState.panY = Math.max(-limit, Math.min(limit, viewState.panY));
      }

      if (zoomIn) {
        zoomIn.addEventListener("click", function () {
          viewState.zoomPct = Math.min(MAX_ZOOM, viewState.zoomPct + ZOOM_STEP);
          clampPan();
          applyTransformOnly();
        });
      }
      if (zoomOut) {
        zoomOut.addEventListener("click", function () {
          viewState.zoomPct = Math.max(MIN_ZOOM, viewState.zoomPct - ZOOM_STEP);
          if (viewState.zoomPct === 100) {
            viewState.panX = 0;
            viewState.panY = 0;
          } else {
            clampPan();
          }
          applyTransformOnly();
        });
      }
      if (panLeft) {
        panLeft.addEventListener("click", function () {
          viewState.panX += 16;
          clampPan();
          applyTransformOnly();
        });
      }
      if (panRight) {
        panRight.addEventListener("click", function () {
          viewState.panX -= 16;
          clampPan();
          applyTransformOnly();
        });
      }
      if (panUp) {
        panUp.addEventListener("click", function () {
          viewState.panY += 16;
          clampPan();
          applyTransformOnly();
        });
      }
      if (panDown) {
        panDown.addEventListener("click", function () {
          viewState.panY -= 16;
          clampPan();
          applyTransformOnly();
        });
      }
      if (resetBtn) {
        resetBtn.addEventListener("click", function () {
          var wasHeatmap = viewState.mode === "heatmap" || viewState.opacityPct !== DEFAULT_OPACITY_PCT;
          resetViewState();
          if (wasHeatmap) {
            renderInto(slot, result, previewUrl);
            var rb = slot.querySelector("#gcam-view-reset");
            if (rb) rb.focus();
          } else {
            applyTransformOnly();
          }
        });
      }

      // Malformed / corrupt image decode guard: replace failed image box cleanly without stale fallback
      slot.querySelectorAll(".gcam-viewport .gcam-img").forEach(function (imgEl) {
        imgEl.addEventListener("error", function () {
          var vp = imgEl.closest(".gcam-viewport");
          if (vp) {
            vp.outerHTML = buildMissingBoxHtml(
              "Returned image layer",
              "Image payload could not be decoded cleanly by the browser."
            );
          }
        });
      });

      // Synchronized pointer drag pan + arrow-key pan across zoomed viewports
      slot.querySelectorAll(".gcam-viewport").forEach(function (vp) {
        var dragging = false;
        var startX = 0;
        var startY = 0;
        var origPanX = 0;
        var origPanY = 0;

        vp.addEventListener("pointerdown", function (ev) {
          if (viewState.zoomPct <= 100) return;
          dragging = true;
          startX = ev.clientX;
          startY = ev.clientY;
          origPanX = viewState.panX;
          origPanY = viewState.panY;
          if (vp.setPointerCapture) {
            try {
              vp.setPointerCapture(ev.pointerId);
            } catch (_e) {}
          }
        });
        vp.addEventListener("pointermove", function (ev) {
          if (!dragging) return;
          viewState.panX = origPanX + (ev.clientX - startX);
          viewState.panY = origPanY + (ev.clientY - startY);
          clampPan();
          applyTransformOnly();
        });
        vp.addEventListener("pointerup", function () {
          dragging = false;
        });
        vp.addEventListener("pointercancel", function () {
          dragging = false;
        });
        vp.addEventListener("keydown", function (ev) {
          if (viewState.zoomPct <= 100) return;
          if (ev.key === "ArrowLeft") {
            ev.preventDefault();
            viewState.panX += 16;
            clampPan();
            applyTransformOnly();
          } else if (ev.key === "ArrowRight") {
            ev.preventDefault();
            viewState.panX -= 16;
            clampPan();
            applyTransformOnly();
          } else if (ev.key === "ArrowUp") {
            ev.preventDefault();
            viewState.panY += 16;
            clampPan();
            applyTransformOnly();
          } else if (ev.key === "ArrowDown") {
            ev.preventDefault();
            viewState.panY -= 16;
            clampPan();
            applyTransformOnly();
          }
        });
      });
    }

    function renderIdlePreviewInto(slot) {
      if (!slot) return;
      slot.innerHTML = [
        '<div class="gcam-container" aria-labelledby="gcam-section-heading">',
        '  <div class="gcam-head-row">',
        '    <div>',
        '      <h4 id="gcam-section-heading">Grad-CAM Settings &amp; 3-Panel Preview (<code>layer4[-1]</code>)</h4>',
        '      <p class="gcam-sub-lead">Configure overlay mode and opacity before or after running an MRI slice.</p>',
        "    </div>",
        '    <span class="badge badge-outline">Awaiting 2D Upload</span>',
        "  </div>",
        buildControlsHtml(),
        '  <div class="gcam-three-grid">',
        '    <figure class="gcam-panel">',
        '      <figcaption><strong>1. Original upload</strong><span>Exact native PNG/JPG slice</span></figcaption>',
        '      <div class="gcam-idle-slot">Ready &mdash; select or drop a 2D slice</div>',
        "    </figure>",
        '    <figure class="gcam-panel">',
        '      <figcaption><strong>2. Model input (224&times;224)</strong><span>Grayscale&rarr;3&times;RGB PIL bilinear</span></figcaption>',
        '      <div class="gcam-idle-slot">Returned by backend transform</div>',
        "    </figure>",
        '    <figure class="gcam-panel">',
        '      <figcaption><strong>3. Ensemble Grad-CAM</strong><span>Mean Stage 15 seeds 17 / 42 / 2026</span></figcaption>',
        '      <div class="gcam-idle-slot">Real Layer-4 gradients after run</div>',
        "    </figure>",
        "  </div>",
        buildLegendHtml(),
        buildIdleRefComparisonHtml(),
        "</div>"
      ].join("");

      slot.querySelectorAll("[data-gcam-mode]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          viewState.mode = btn.getAttribute("data-gcam-mode") === "heatmap" ? "heatmap" : "overlay";
          renderIdlePreviewInto(slot);
          var f = slot.querySelector('[data-gcam-mode="' + viewState.mode + '"]');
          if (f) f.focus();
        });
      });

      var range = slot.querySelector("#gcam-opacity-range");
      if (range) {
        range.addEventListener("input", function () {
          viewState.opacityPct = Number(range.value);
          var out = slot.querySelector("#gcam-opacity-out");
          if (out) {
            out.textContent =
              viewState.opacityPct === DEFAULT_OPACITY_PCT
                ? viewState.opacityPct + "% (matches server 60/40 blend)"
                : viewState.opacityPct + "% overlay opacity";
          }
        });
      }

      var rst = slot.querySelector("#gcam-view-reset");
      if (rst) {
        rst.addEventListener("click", function () {
          resetViewState();
          renderIdlePreviewInto(slot);
        });
      }
    }

    return Object.freeze({
      reset: resetViewState,
      renderIdlePreviewInto: renderIdlePreviewInto,
      renderInto: renderInto
    });
  }

  global.BrainScopeGradCamPanel = Object.freeze({
    create: createPanelInstance
  });
})(window);
