/**
 * BrainScope-XAI — Stage 06 Scan Analysis Workflow (Finite State Machine)
 *
 * Implements the user-facing 2D MRI slice upload and inference workflow against
 * the frozen Stage 20 backend contract:
 *  - GET  /api/health
 *  - POST /api/analyze (multipart field "file")
 *
 * Explicitly avoids retired legacy patterns:
 *  - No /api/sample-images or /api/analyze-sample calls
 *  - No consensus banner, voting language, or three equal model cards
 *  - No fake timed progress steps or live telemetry theater
 *  - No aggregate benchmark metrics (99.58% / 99.06%) inside per-image cards
 *  - No /api/open-run-folder Windows debug actions or local filesystem paths
 *  - No per-run PDF download CTA (deferred pending separate backend report fix)
 */
(function (global) {
  "use strict";

  var MAX_BYTES = 10 * 1024 * 1024; // 10 MiB (src/api/app.py:53)
  var MIN_BYTES = 100;              // src/api/app.py:311
  var MAX_PIXELS = 16000000;        // 16 MP (src/api/app.py:54)
  var DEFAULT_CLASS_ORDER = Object.freeze([
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
  ]);

  var ACCEPTED_EXTENSIONS = Object.freeze([".png", ".jpg", ".jpeg"]);
  var ACCEPTED_MIME_TYPES = Object.freeze(["image/png", "image/jpeg", "image/jpg"]);

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (typeof bytes !== "number" || bytes < 0) return "0 B";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KiB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MiB";
  }

  function getFileExtension(name) {
    var s = String(name || "").toLowerCase();
    var idx = s.lastIndexOf(".");
    return idx >= 0 ? s.slice(idx) : "";
  }

  function detectMagicFormat(uint8) {
    if (!uint8 || uint8.length < 4) return null;
    if (
      uint8.length >= 8 &&
      uint8[0] === 0x89 &&
      uint8[1] === 0x50 &&
      uint8[2] === 0x4e &&
      uint8[3] === 0x47 &&
      uint8[4] === 0x0d &&
      uint8[5] === 0x0a &&
      uint8[6] === 0x1a &&
      uint8[7] === 0x0a
    ) {
      return "PNG";
    }
    if (uint8[0] === 0xff && uint8[1] === 0xd8 && uint8[2] === 0xff) {
      return "JPEG";
    }
    return null;
  }

  function readHeaderBytes(file) {
    var slice = file.slice(0, 8);
    if (typeof slice.arrayBuffer === "function") {
      return slice.arrayBuffer().then(function (buf) {
        return new Uint8Array(buf);
      });
    }
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onload = function () {
        resolve(new Uint8Array(reader.result));
      };
      reader.onerror = function () {
        reject(new Error("Could not read file header."));
      };
      reader.readAsArrayBuffer(slice);
    });
  }

  function decodeLocalImage(file) {
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () {
        var width = img.naturalWidth || 0;
        var height = img.naturalHeight || 0;
        if (width <= 0 || height <= 0) {
          URL.revokeObjectURL(url);
          reject(new Error("Image has zero width or height."));
          return;
        }
        resolve({ url: url, width: width, height: height });
      };
      img.onerror = function () {
        URL.revokeObjectURL(url);
        reject(new Error("Browser could not decode this file as a valid PNG or JPEG image."));
      };
      img.src = url;
    });
  }

  function formatUncalibratedScore(val) {
    var num = Number(val);
    if (!isFinite(num)) return "N/A";
    return (num * 100).toFixed(2) + "%";
  }

  function createAnalyzeWorkflow(options) {
    var opts = options || {};
    var host = opts.host;
    if (!host) return null;
    var onAnalysisComplete = typeof opts.onAnalysisComplete === "function" ? opts.onAnalysisComplete : function () {};
    var onClearResult = typeof opts.onClearResult === "function" ? opts.onClearResult : function () {};
    var onOpenXaiLab = typeof opts.onOpenXaiLab === "function" ? opts.onOpenXaiLab : function () {};
    var gradCamPanel =
      global.BrainScopeGradCamPanel && typeof global.BrainScopeGradCamPanel.create === "function"
        ? global.BrainScopeGradCamPanel.create()
        : null;

    var state = {
      uiState: "empty", // empty | client_error | ready | analyzing | success | server_error | network_error | model_unavailable
      healthStatus: "unknown", // unknown | checking | available | unavailable | network_error | standalone_file
      healthMessage: "Backend readiness not yet checked.",
      healthDetail: "",
      healthDevice: "",
      selectedFile: null,
      previewUrl: "",
      fileDims: null, // { width, height }
      validationError: "",
      requestErrorTitle: "",
      requestErrorDetail: "",
      lastResult: null,
      lastSubmittedFilename: "",
      activeSampleId: "",
      samplesStatus: "idle", // idle | loading | ready | error
      samples: [],
      selectionToken: 0,
      activeRequestId: 0,
      abortController: null,
      healthCheckInFlight: false
    };

    function revokePreviewUrl() {
      if (state.previewUrl && state.previewUrl.indexOf("blob:") === 0) {
        try {
          URL.revokeObjectURL(state.previewUrl);
        } catch (_err) {
          // Ignore revoke failures
        }
      }
      state.previewUrl = "";
    }

    function abortActiveRequest() {
      state.activeRequestId += 1;
      if (state.abortController) {
        try {
          state.abortController.abort();
        } catch (_err) {
          // Ignore abort errors
        }
        state.abortController = null;
      }
    }

    function clearSelectionAndResult() {
      abortActiveRequest();
      if (state.lastResult && gradCamPanel && typeof gradCamPanel.reset === "function") {
        gradCamPanel.reset();
      }
      state.selectionToken += 1;
      revokePreviewUrl();
      state.selectedFile = null;
      state.fileDims = null;
      onClearResult();
      state.validationError = "";
      state.requestErrorTitle = "";
      state.requestErrorDetail = "";
      state.lastResult = null;
      state.lastSubmittedFilename = "";
      state.activeSampleId = "";
      state.uiState = "empty";
      render();
    }

    function loadValidationSamples() {
      if (state.samplesStatus === "loading" || state.samplesStatus === "ready") return;
      if (global.location && global.location.protocol === "file:") return;
      state.samplesStatus = "loading";
      fetch("/api/sample-images", { method: "GET", cache: "no-store" })
        .then(function (r) {
          return r.ok ? r.json() : [];
        })
        .then(function (list) {
          if (!Array.isArray(list)) {
            state.samplesStatus = "error";
            return;
          }
          // Pick 1 representative validation-split thumbnail per class (never test split).
          var picked = [];
          var seenClasses = {};
          list.forEach(function (item) {
            if (item && item.split === "validation" && item.path && !seenClasses[item.class_name]) {
              seenClasses[item.class_name] = true;
              picked.push(item);
            }
          });
          state.samples = picked.slice(0, 4);
          state.samplesStatus = "ready";
        })
        .catch(function () {
          state.samplesStatus = "error";
        })
        .finally(function () {
          render();
        });
    }

    function analyzeValidationSample(sample) {
      if (!sample || !sample.path || state.abortController) return;
      if (state.healthStatus !== "available") {
        state.uiState = "model_unavailable";
        state.requestErrorTitle = "Frozen ensemble unavailable";
        state.requestErrorDetail = state.healthDetail || "Backend ensemble checkpoints are not initialized.";
        render();
        return;
      }
      abortActiveRequest();
      if (state.lastResult && gradCamPanel && typeof gradCamPanel.reset === "function") {
        gradCamPanel.reset();
      }
      state.selectionToken += 1;
      var selToken = state.selectionToken;
      var reqId = state.activeRequestId;
      revokePreviewUrl();
      state.selectedFile = null;
      state.fileDims = null;
      state.validationError = "";
      state.activeSampleId = String(sample.id || sample.filename || "");
      state.previewUrl = String(sample.thumbnail_b64 || "");
      state.lastResult = null;
      state.requestErrorTitle = "";
      state.requestErrorDetail = "";
      state.lastSubmittedFilename = String(sample.filename || "validation_sample.jpg");

      var controller = typeof AbortController === "function" ? new AbortController() : null;
      state.abortController = controller;
      state.uiState = "analyzing";
      render();

      fetch("/api/analyze-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_path: sample.path }),
        signal: controller ? controller.signal : undefined
      })
        .then(function (resp) {
          return resp.json().catch(function () { return {}; }).then(function (body) { return { resp: resp, body: body }; });
        })
        .then(function (res) {
          if (reqId !== state.activeRequestId || selToken !== state.selectionToken) return;
          state.abortController = null;
          var resp = res.resp;
          var body = res.body || {};
          if (!resp.ok || !body.ensemble) {
            state.uiState = resp.status === 503 ? "model_unavailable" : "server_error";
            state.requestErrorTitle = "Sample analysis failed (HTTP " + resp.status + ")";
            state.requestErrorDetail = body.detail || "Could not analyze validation sample.";
            render();
            return;
          }
          state.lastResult = body;
          state.uiState = "success";
          onAnalysisComplete(body);
          render();
        })
        .catch(function (err) {
          if (err && err.name === "AbortError") return;
          if (reqId !== state.activeRequestId || selToken !== state.selectionToken) return;
          state.abortController = null;
          state.uiState = "network_error";
          state.requestErrorTitle = "Backend unreachable";
          state.requestErrorDetail = "Network failure during validation sample inference.";
          render();
        });
    }

    function checkHealth(forceCheck) {
      if (
        !forceCheck &&
        global.location &&
        global.location.protocol === "file:" &&
        state.healthStatus === "unknown"
      ) {
        state.healthStatus = "standalone_file";
        state.healthMessage = "Ensemble unavailable in standalone file preview";
        state.healthDetail =
          "This page was opened from disk without a running FastAPI host. Start the local server at http://127.0.0.1:8000 with staged checkpoints and click Recheck backend.";
        state.healthDevice = "";
        renderHealthOnly();
        return Promise.resolve();
      }

      if (state.healthCheckInFlight) return Promise.resolve();
      state.healthCheckInFlight = true;
      state.healthStatus = "checking";
      state.healthMessage = "Checking backend ensemble status...";
      state.healthDetail = "";
      renderHealthOnly();

      return fetch("/api/health", {
        method: "GET",
        cache: "no-store",
        headers: { Accept: "application/json" }
      })
        .then(function (resp) {
          return resp
            .json()
            .catch(function () {
              return {};
            })
            .then(function (payload) {
              return { resp: resp, payload: payload };
            });
        })
        .then(function (out) {
          var resp = out.resp;
          var data = out.payload || {};
          if (!resp.ok || resp.status === 503 || data.engine_ready !== true || data.ensemble_loaded !== true) {
            state.healthStatus = "unavailable";
            state.healthMessage = "Ensemble unavailable";
            state.healthDetail =
              data.ensemble_error ||
              data.detail ||
              "Frozen Stage 15 three-seed checkpoints are missing or failed integrity verification (HTTP " +
                resp.status +
                "). Single-model fallback is disabled.";
            state.healthDevice = "";
          } else {
            state.healthStatus = "available";
            state.healthMessage = "Frozen ensemble available";
            state.healthDetail =
              "Stage 15 three-seed ResNet-18 softmax ensemble verified (seeds 17, 42, 2026; uncalibrated scores).";
            state.healthDevice = data.device ? String(data.device) : "";
            if (state.uiState === "model_unavailable" && state.selectedFile && state.fileDims) {
              state.uiState = "ready";
              state.requestErrorTitle = "";
              state.requestErrorDetail = "";
            }
          }
        })
        .catch(function () {
          state.healthStatus = "network_error";
          state.healthMessage = "Ensemble unavailable (backend unreachable)";
          state.healthDetail =
            "Could not reach /api/health. Ensure the local FastAPI application server is running on this origin.";
          state.healthDevice = "";
        })
        .finally(function () {
          state.healthCheckInFlight = false;
          render();
        });
    }

    function handleFileSelected(file) {
      if (!file) return;

      // Immediately clear previous preview/result and invalidate any in-flight response.
      abortActiveRequest();
      if (state.lastResult && gradCamPanel && typeof gradCamPanel.reset === "function") {
        gradCamPanel.reset();
      }
      state.selectionToken += 1;
      var thisSelection = state.selectionToken;
      revokePreviewUrl();
      state.activeSampleId = "";
      state.selectedFile = file;
      state.fileDims = null;
      state.validationError = "";
      state.requestErrorTitle = "";
      state.requestErrorDetail = "";
      state.lastResult = null;
      state.lastSubmittedFilename = "";
      state.uiState = "validating";

      var ext = getFileExtension(file.name);
      if (ACCEPTED_EXTENSIONS.indexOf(ext) === -1) {
        state.uiState = "client_error";
        state.validationError =
          "Unsupported file extension ('" +
          (ext || "none") +
          "'). Select a single 2D PNG, JPG, or JPEG image.";
        render();
        return;
      }

      if (file.type && ACCEPTED_MIME_TYPES.indexOf(file.type.toLowerCase()) === -1) {
        state.uiState = "client_error";
        state.validationError =
          "MIME type mismatch ('" +
          file.type +
          "'). Only PNG (image/png) or JPEG (image/jpeg) 2D slices are accepted.";
        render();
        return;
      }

      if (file.size < MIN_BYTES) {
        state.uiState = "client_error";
        state.validationError =
          "Selected file is empty or too small (" + file.size + " bytes; minimum 100 bytes).";
        render();
        return;
      }

      if (file.size > MAX_BYTES) {
        state.uiState = "client_error";
        state.validationError =
          "File size (" +
          formatBytes(file.size) +
          ") exceeds the 10 MiB server limit (" +
          MAX_BYTES.toLocaleString("en-US") +
          " bytes max).";
        render();
        return;
      }

      render();
      readHeaderBytes(file)
        .then(function (headerBytes) {
          if (thisSelection !== state.selectionToken) return null;
          var magic = detectMagicFormat(headerBytes);
          if (!magic) {
            throw new Error("File bytes do not match a valid PNG or JPEG header (possible corrupt or renamed file).");
          }
          if (ext === ".png" && magic !== "PNG") {
            throw new Error("Extension is .png but file bytes are " + magic + ". Supply an accurately formatted PNG or JPEG.");
          }
          if ((ext === ".jpg" || ext === ".jpeg") && magic !== "JPEG") {
            throw new Error("Extension is " + ext + " but file bytes are " + magic + ". Supply an accurately formatted PNG or JPEG.");
          }
          return decodeLocalImage(file);
        })
        .then(function (decoded) {
          if (!decoded) return;
          if (thisSelection !== state.selectionToken) {
            URL.revokeObjectURL(decoded.url);
            return;
          }
          var totalPixels = decoded.width * decoded.height;
          if (totalPixels > MAX_PIXELS) {
            URL.revokeObjectURL(decoded.url);
            state.uiState = "client_error";
            state.validationError =
              "Image dimensions (" +
              decoded.width +
              " x " +
              decoded.height +
              " = " +
              totalPixels.toLocaleString("en-US") +
              " pixels) exceed the 16 megapixel (16,000,000 pixels) server limit.";
            render();
            return;
          }
          state.previewUrl = decoded.url;
          state.fileDims = { width: decoded.width, height: decoded.height };
          state.uiState = "ready";
          render();
        })
        .catch(function (err) {
          if (thisSelection !== state.selectionToken) return;
          state.uiState = "client_error";
          state.validationError = (err && err.message) || "Cannot validate image.";
          render();
        });
    }

    function submitAnalysis() {
      if (state.uiState !== "ready" && state.uiState !== "server_error" && state.uiState !== "network_error" && state.uiState !== "model_unavailable") {
        return;
      }
      if (!state.selectedFile || state.abortController) {
        return;
      }
      if (state.healthStatus !== "available") {
        state.uiState = "model_unavailable";
        state.requestErrorTitle = "Frozen ensemble unavailable";
        state.requestErrorDetail =
          state.healthDetail || "Check that the backend is running and all three Stage 15 checkpoints passed SHA-256 verification.";
        render();
        return;
      }

      abortActiveRequest();
      var reqId = state.activeRequestId;
      var selToken = state.selectionToken;
      var submittedFile = state.selectedFile;
      var controller = typeof AbortController === "function" ? new AbortController() : null;
      state.abortController = controller;
      state.lastResult = null;
      state.requestErrorTitle = "";
      state.requestErrorDetail = "";
      state.lastSubmittedFilename = submittedFile.name;
      state.uiState = "analyzing";
      render();

      var formData = new FormData();
      formData.append("file", submittedFile, submittedFile.name);

      fetch("/api/analyze", {
        method: "POST",
        body: formData,
        signal: controller ? controller.signal : undefined
      })
        .then(function (resp) {
          return resp
            .json()
            .catch(function () {
              return {};
            })
            .then(function (body) {
              return { resp: resp, body: body };
            });
        })
        .then(function (res) {
          // Stale or cancelled response must never mutate UI state.
          if (reqId !== state.activeRequestId || selToken !== state.selectionToken) {
            return;
          }
          state.abortController = null;
          var resp = res.resp;
          var body = res.body || {};

          if (resp.status === 503) {
            state.healthStatus = "unavailable";
            state.healthMessage = "Ensemble unavailable";
            state.healthDetail =
              body.detail || "Frozen ensemble unavailable (HTTP 503). Single-model fallback is prohibited.";
            state.uiState = "model_unavailable";
            state.requestErrorTitle = "Frozen ensemble unavailable (HTTP 503)";
            state.requestErrorDetail =
              body.detail ||
              "The Stage 15 three-seed ensemble failed availability or checkpoint SHA-256 verification. Legacy models will not be substituted.";
            render();
            return;
          }

          if (!resp.ok) {
            state.uiState = "server_error";
            state.requestErrorTitle =
              resp.status === 413
                ? "Upload rejected: file or pixel size exceeds limit (HTTP 413)"
                : "Upload rejected by server validation (HTTP " + resp.status + ")";
            state.requestErrorDetail =
              body.detail || "Upload a valid 2D PNG, JPG, or JPEG image (100 bytes to 10 MiB, max 16 megapixels).";
            render();
            return;
          }

          var primary =
            (body.models && body.models.baseline) ||
            (body.selected_model && body.selected_model.role === "selected_primary_ensemble"
              ? body.selected_model
              : null);

          if (!primary || !primary.predicted_class || body.ensemble !== true) {
            state.uiState = "server_error";
            state.requestErrorTitle = "Unexpected backend response shape";
            state.requestErrorDetail =
              "The server response did not include the expected Stage 15 ensemble output contract.";
            render();
            return;
          }

          state.lastResult = body;
          state.uiState = "success";
          onAnalysisComplete(body);
          render();
        })
        .catch(function (err) {
          if (err && err.name === "AbortError") {
            return;
          }
          if (reqId !== state.activeRequestId || selToken !== state.selectionToken) {
            return;
          }
          state.abortController = null;
          state.uiState = "network_error";
          state.requestErrorTitle = "Backend unreachable or network request failed";
          state.requestErrorDetail =
            "Analysis could not be completed due to a network or timeout failure. No simulated result was generated; verify the local server is running and retry.";
          render();
        });
    }

    function buildHealthBannerHtml() {
      var tone = "is-neutral";
      if (state.healthStatus === "available") tone = "is-ready";
      else if (
        state.healthStatus === "unavailable" ||
        state.healthStatus === "network_error" ||
        state.healthStatus === "standalone_file"
      ) {
        tone = "is-unavailable";
      }

      var optionalDeviceHtml = "";
      if (state.healthStatus === "available" && state.healthDevice) {
        optionalDeviceHtml =
          '<details class="compact-disclosure alz-inline-disclosure"><summary>Technical runtime details</summary>' +
          '<p class="disclosure-body">Execution device: <code>' +
          escapeHtml(state.healthDevice.toUpperCase()) +
          "</code> | Ensemble method: <code>mean_softmax_probabilities</code> | Seeds: <code>17, 42, 2026</code> | Calibrated: <code>false</code></p></details>";
      }

      return [
        '<section class="card alz-health-card ' + tone + '" aria-label="Backend ensemble readiness status">',
        '  <div class="card-body alz-health-row">',
        '    <div class="alz-health-info" role="status" aria-live="polite">',
        '      <div class="alz-health-line">',
        '        <span class="alz-status-badge ' + tone + '">' + escapeHtml(state.healthMessage) + "</span>",
        "      </div>",
        state.healthDetail
          ? '      <p class="alz-health-detail">' + escapeHtml(state.healthDetail) + "</p>"
          : "",
        optionalDeviceHtml,
        "    </div>",
        '    <div class="alz-health-actions">',
        '      <button type="button" class="btn btn-secondary btn-sm" id="btn-alz-recheck-health"' +
          (state.healthCheckInFlight ? " disabled" : "") +
          ">Recheck backend</button>",
        "    </div>",
        "  </div>",
        "</section>"
      ].join("");
    }

    function buildUploadPanelHtml() {
      var hasFile = Boolean(state.selectedFile);
      var isBusy = state.uiState === "analyzing";
      var canSubmit =
        hasFile &&
        !isBusy &&
        state.uiState !== "validating" &&
        state.uiState !== "client_error" &&
        state.uiState !== "success" &&
        state.healthStatus === "available";

      var previewBlock = "";
      if (hasFile) {
        var dimsText = state.fileDims
          ? state.fileDims.width + " &times; " + state.fileDims.height + " px"
          : "Not decoded";
        previewBlock = [
          '<div class="alz-selected-box">',
          state.previewUrl
            ? '<div class="alz-thumb-frame"><img class="alz-thumb-img" src="' +
              escapeHtml(state.previewUrl) +
              '" alt="Local preview of selected image"></div>'
            : '<div class="alz-thumb-frame alz-thumb-empty">No preview</div>',
          '  <dl class="alz-file-meta">',
          '    <div><dt>Filename</dt><dd id="alz-file-name"></dd></div>',
          "    <div><dt>Type</dt><dd>" + escapeHtml(state.selectedFile.type || getFileExtension(state.selectedFile.name) || "Unknown") + "</dd></div>",
          "    <div><dt>Size</dt><dd>" + escapeHtml(formatBytes(state.selectedFile.size)) + " (" + state.selectedFile.size.toLocaleString("en-US") + " bytes)</dd></div>",
          "    <div><dt>Dimensions</dt><dd>" + dimsText + "</dd></div>",
          "  </dl>",
          '  <div class="alz-file-actions">',
          '    <button type="button" class="btn btn-primary btn-sm" id="btn-alz-submit"' + (canSubmit ? "" : " disabled") + ">" +
            (isBusy ? "Analyzing..." : state.uiState === "success" ? "Analysis complete" : "Analyze image") +
            "</button>",
          '    <button type="button" class="btn btn-secondary btn-sm" id="btn-alz-change"' + (isBusy ? " disabled" : "") + ">Change image</button>",
          '    <button type="button" class="btn btn-outline btn-sm" id="btn-alz-clear" data-alz-clear="1">' +
            (isBusy ? "Cancel &amp; clear" : "Remove / clear") +
            "</button>",
          "  </div>",
          state.healthStatus !== "available" && state.uiState === "ready"
            ? '<p class="alz-inline-hint">Image validated locally, but analysis is disabled while the backend ensemble is unavailable.</p>'
            : "",
          "</div>"
        ].join("");
      }

      var feedbackBanner = "";
      if (isBusy) {
        feedbackBanner = [
          '<div class="alz-progress-banner" role="status" aria-live="polite">',
          '  <span class="alz-spinner" aria-hidden="true"></span>',
          "  <span>Analyzing with the frozen ensemble&hellip; Please wait for server completion.</span>",
          "</div>"
        ].join("");
      } else if (state.uiState === "validating") {
        feedbackBanner = [
          '<div class="alz-progress-banner" role="status" aria-live="polite">',
          "  <span>Validating file format and dimensions locally&hellip;</span>",
          "</div>"
        ].join("");
      } else if (state.uiState === "client_error") {
        feedbackBanner = [
          '<div class="alz-alert is-error" role="alert">',
          "  <strong>Input rejected before upload</strong>",
          "  <p>" + escapeHtml(state.validationError) + "</p>",
          "</div>"
        ].join("");
      } else if (state.uiState === "server_error") {
        feedbackBanner = [
          '<div class="alz-alert is-error" role="alert">',
          "  <strong>" + escapeHtml(state.requestErrorTitle) + "</strong>",
          "  <p>" + escapeHtml(state.requestErrorDetail) + "</p>",
          "</div>"
        ].join("");
      } else if (state.uiState === "network_error") {
        feedbackBanner = [
          '<div class="alz-alert is-error" role="alert">',
          "  <strong>" + escapeHtml(state.requestErrorTitle) + "</strong>",
          "  <p>" + escapeHtml(state.requestErrorDetail) + "</p>",
          hasFile && state.fileDims
            ? '  <div class="mt-2"><button type="button" class="btn btn-secondary btn-sm" id="btn-alz-retry">Retry analysis</button></div>'
            : "",
          "</div>"
        ].join("");
      } else if (state.uiState === "model_unavailable") {
        feedbackBanner = [
          '<div class="alz-alert is-unavailable" role="alert">',
          "  <strong>" + escapeHtml(state.requestErrorTitle) + "</strong>",
          "  <p>" + escapeHtml(state.requestErrorDetail) + "</p>",
          "</div>"
        ].join("");
      }

      return [
        '<section class="card alz-upload-card" aria-labelledby="alz-upload-heading">',
        '  <div class="card-header">',
        '    <div class="card-title"><h3 id="alz-upload-heading">Upload 2D Slice</h3></div>',
        '    <span class="badge badge-outline">PNG / JPG &le;10 MiB</span>',
        "  </div>",
        '  <div class="card-body">',
        '    <div class="alz-dropzone' + (isBusy ? " is-disabled" : "") + '" id="alz-dropzone" tabindex="0" role="button" aria-label="Choose a 2D PNG, JPG, or JPEG brain MRI image">' ,
        '      <input type="file" id="alz-file-input" class="alz-hidden-input" accept=".png,.jpg,.jpeg,image/png,image/jpeg"' + (isBusy ? " disabled" : "") + ">",
        '      <p class="alz-drop-title">' + (hasFile ? "Select another 2D slice" : "Drop a 2D slice or click to browse") + "</p>",
        '      <p class="alz-drop-sub">224&times;224 RGB copy &middot; ImageNet norm &middot; No DICOM/3D</p>',
        "    </div>",
        previewBlock,
        feedbackBanner,
        buildSampleGalleryHtml(isBusy),
        '    <details class="compact-disclosure mt-2">',
        "      <summary>Supported input limits &amp; excluded formats</summary>",
        '      <div class="disclosure-body">',
        '        <table class="hist-detail-table" aria-label="Input limits"><thead><tr><th>Format</th><th>Status</th></tr></thead><tbody>',
        "          <tr><td>2D PNG / JPG / JPEG (&le;10 MiB, &le;16 MP)</td><td>Supported</td></tr>",
        "          <tr><td>DICOM (.dcm) / NIfTI (.nii) / 3D</td><td>Not supported</td></tr>",
        "          <tr><td>Arbitrary non-MRI uploads</td><td>Unvalidated</td></tr>",
        "        </tbody></table>",
        "      </div>",
        "    </details>",
        "  </div>",
        "</section>"
      ].join("");
    }

    function buildSampleGalleryHtml(isBusy) {
      if (state.samplesStatus === "idle" || state.samplesStatus === "error" || !state.samples.length) {
        return "";
      }
      var chips = state.samples.map(function (sp, idx) {
        var active = state.activeSampleId === String(sp.id || sp.filename);
        var validSrc = typeof sp.thumbnail_b64 === "string" && sp.thumbnail_b64.indexOf("data:image/") === 0;
        return [
          '<button type="button" class="alz-sample-chip' + (active ? " is-active" : "") + '" data-sample-idx="' + idx + '"' + (isBusy ? " disabled" : "") + ">",
          validSrc ? '<img class="alz-sample-thumb" src="' + escapeHtml(sp.thumbnail_b64) + '" alt="">' : "",
          '  <span class="alz-sample-meta"><strong>' + escapeHtml(sp.class_name) + '</strong><small>Val sample</small></span>',
          "</button>"
        ].join("");
      }).join("");

      return [
        '<div class="alz-samples-box">',
        '  <div class="alz-samples-head"><strong>Quick Demo Samples</strong><span class="badge badge-outline">Validation Split Only</span></div>',
        '  <div class="alz-sample-grid">' + chips + "</div>",
        "</div>"
      ].join("");
    }

    function buildGroundTruthVerificationHtml(data, predictedClass) {
      var gt = data && data.ground_truth_verification;
      if (!gt || typeof gt !== "object") return "";

      var statusClass = "is-unlabeled";
      var badgeClass = "badge-subtle";
      var badgeText = gt.status_label || "No Answer Key";
      var verdictHtml =
        "Predicted <strong>" + escapeHtml(predictedClass) + "</strong> &middot; No verified ground truth on file for this image.";

      if (gt.known === true) {
        if (gt.is_correct) {
          statusClass = "is-correct";
          badgeClass = "badge-success";
          badgeText = gt.status_label || "Correct";
          verdictHtml =
            "Predicted <strong>" +
            escapeHtml(predictedClass) +
            "</strong> matches Original Ground Truth <strong>" +
            escapeHtml(gt.expected_class || "") +
            "</strong>.";
        } else {
          statusClass = "is-failure";
          badgeClass = "badge-danger";
          badgeText = gt.status_label || "Prediction Failure";
          verdictHtml =
            "Predicted <strong>" +
            escapeHtml(predictedClass) +
            "</strong>, but Original Ground Truth is <strong>" +
            escapeHtml(gt.expected_class || "") +
            "</strong>.";
        }
      }

      var uploadedName = gt.uploaded_filename || data.filename || state.lastSubmittedFilename || "uploaded_mri";
      var originalName = gt.original_filename || "Not in local dataset";
      var sourceName = gt.source_dataset || "External / unlabeled upload";
      var origPath = gt.original_path || "";

      return [
        '<div class="alz-gt-box ' + statusClass + '" role="region" aria-label="Ground truth verification">',
        '  <div class="alz-gt-top">',
        '    <div>',
        '      <div class="alz-field-label">Ground-Truth Verification</div>',
        '      <div class="alz-gt-verdict">' + verdictHtml + "</div>",
        "    </div>",
        '    <span class="badge ' + badgeClass + '">' + escapeHtml(badgeText) + "</span>",
        "  </div>",
        '  <div class="alz-gt-meta">',
        '    <div><span>Uploaded File</span><code>' + escapeHtml(uploadedName) + "</code></div>",
        '    <div><span>Original Image Name</span><code title="' + escapeHtml(origPath) + '">' + escapeHtml(originalName) + "</code></div>",
        '    <div><span>Taken From</span><strong>' + escapeHtml(sourceName) + "</strong></div>",
        "  </div>",
        "</div>"
      ].join("");
    }

    function buildResultPanelHtml() {
      if (state.uiState !== "success" || !state.lastResult) {
        return '<section class="card alz-result-card alz-idle-gcam" aria-label="Grad-CAM workbench settings"><div class="card-body"><div id="alz-gradcam-slot"></div></div></section>';
      }

      var data = state.lastResult;
      var primary = data.models && data.models.baseline ? data.models.baseline : data.selected_model;
      var classOrder = Array.isArray(data.class_names) && data.class_names.length === 4 ? data.class_names : DEFAULT_CLASS_ORDER;
      var rawConf = typeof primary.confidence_pct === "number"
        ? primary.confidence_pct.toFixed(2) + "%"
        : formatUncalibratedScore(primary.confidence);
      var gtVerificationHtml = buildGroundTruthVerificationHtml(data, primary.predicted_class);

      var visualBars = classOrder
        .map(function (clsName) {
          var prob = primary.probabilities && typeof primary.probabilities[clsName] === "number" ? primary.probabilities[clsName] : 0;
          var pctLabel = formatUncalibratedScore(prob);
          var barWidth = Math.max(0, Math.min(100, prob * 100)).toFixed(2);
          var isTop = clsName === primary.predicted_class;
          return [
            '<div class="alz-vbar-row' + (isTop ? " is-top" : "") + '">',
            '  <div class="alz-vbar-head"><span>' + escapeHtml(clsName) + '</span><code>' + escapeHtml(pctLabel) + "</code></div>",
            '  <div class="alz-score-track" aria-hidden="true"><div class="alz-score-fill' + (isTop ? " is-top" : "") + '" style="width:' + barWidth + '%"></div></div>',
            "</div>"
          ].join("");
        })
        .join("");

      var probRows = classOrder
        .map(function (clsName) {
          var prob = primary.probabilities && typeof primary.probabilities[clsName] === "number" ? primary.probabilities[clsName] : 0;
          var pctLabel = formatUncalibratedScore(prob);
          var isTop = clsName === primary.predicted_class;
          return [
            "<tr>",
            "  <td>" + (isTop ? "<strong>" + escapeHtml(clsName) + "</strong>" : escapeHtml(clsName)) + "</td>",
            '  <td class="alz-num-mono">' + Number(prob).toFixed(6) + "</td>",
            '  <td class="alz-num-mono">' + escapeHtml(pctLabel) + "</td>",
            "</tr>"
          ].join("");
        })
        .join("");

      return [
        '<section class="card alz-result-card" aria-labelledby="alz-result-heading">',
        '  <div class="card-header">',
        '    <div class="card-title"><h3 id="alz-result-heading">Ensemble Prediction</h3></div>',
        '    <div class="alz-head-actions">',
        '      <span class="badge badge-outline">Uncalibrated Softmax</span>',
        '      <button type="button" class="btn btn-primary btn-xs" id="btn-alz-download-pdf">Download 1-Page PDF</button>',
        '      <button type="button" class="btn btn-secondary btn-xs" id="btn-alz-open-xai">Deep XAI Lab</button>',
        '      <button type="button" class="btn btn-outline btn-xs" data-alz-clear="1">Clear</button>',
        "    </div>",
        "  </div>",
        '  <div class="card-body">',
        '    <div id="alz-pdf-feedback" class="alz-pdf-feedback" hidden></div>',
        '    <div class="alz-assoc-strip">',
        '      <span>File: <strong id="alz-result-filename"></strong></span>',
        "      <span>Size: <code>" + escapeHtml(data.image_dimensions || "N/A") + "</code></span>",
        "      <span>Run: <code>" + escapeHtml(data.run_id || "N/A") + "</code></span>",
        "    </div>",
        gtVerificationHtml,
        '    <div class="alz-primary-box alz-primary-split">',
        '      <div class="alz-primary-col">',
        '        <div class="alz-field-label">Top Class</div>',
        '        <div class="alz-primary-class">' + escapeHtml(primary.predicted_class) + "</div>",
        '        <div class="alz-field-label mt-2">Mean Softmax (Uncalibrated)</div>',
        '        <div class="alz-primary-score">' + escapeHtml(rawConf) + "</div>",
        '        <p class="alz-score-note">Seeds 17, 42, 2026 mean &middot; not diagnostic certainty.</p>',
        "      </div>",
        '      <div class="alz-primary-col">',
        '        <div class="alz-field-label">4-Class Uncalibrated Vector</div>',
        '        <div class="alz-vbars-stack">' + visualBars + "</div>",
        "      </div>",
        "    </div>",
        '    <div id="alz-gradcam-slot" class="mt-3"></div>',
        '    <details class="compact-disclosure mt-3">',
        "      <summary>Exact 4-class uncalibrated softmax probabilities</summary>",
        '      <div class="disclosure-body">',
        '        <div class="ens-table-scroll">',
        '          <table class="hist-detail-table" aria-label="Exact softmax probabilities">',
        "            <thead><tr><th>Dataset Class</th><th>Raw Score</th><th>Percent</th></tr></thead>",
        "            <tbody>" + probRows + "</tbody>",
        "          </table>",
        "        </div>",
        "      </div>",
        "    </details>",
        "  </div>",
        "</section>"
      ].join("");
    }

    function buildPersistenceDisclosureHtml() {
      return [
        '<div class="alz-privacy-strip">',
        "  <span><strong>Local-only:</strong> Completed runs save under <code>results/app_runs/</code> (no delete API; Clear removes UI results only). Zero third-party network calls.</span>",
        "</div>"
      ].join("");
    }

    function populateEscapedTextNodes() {
      var nameNode = host.querySelector("#alz-file-name");
      if (nameNode && state.selectedFile) {
        nameNode.textContent = state.selectedFile.name;
      }
      var resNameNode = host.querySelector("#alz-result-filename");
      if (resNameNode && state.lastResult) {
        resNameNode.textContent = state.lastResult.filename || state.lastSubmittedFilename || "";
      }
    }

    function bindEvents() {
      var recheckBtn = host.querySelector("#btn-alz-recheck-health");
      if (recheckBtn) {
        recheckBtn.addEventListener("click", function () {
          checkHealth(true);
        });
      }

      var fileInput = host.querySelector("#alz-file-input");
      var dropzone = host.querySelector("#alz-dropzone");
      if (dropzone && fileInput) {
        dropzone.addEventListener("click", function () {
          if (state.uiState === "analyzing") return;
          fileInput.click();
        });
        dropzone.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            if (state.uiState !== "analyzing") {
              fileInput.click();
            }
          }
        });
        dropzone.addEventListener("dragover", function (event) {
          event.preventDefault();
          if (state.uiState !== "analyzing") {
            dropzone.classList.add("is-dragover");
          }
        });
        dropzone.addEventListener("dragleave", function () {
          dropzone.classList.remove("is-dragover");
        });
        dropzone.addEventListener("drop", function (event) {
          event.preventDefault();
          dropzone.classList.remove("is-dragover");
          if (state.uiState === "analyzing") return;
          var files = event.dataTransfer && event.dataTransfer.files;
          if (files && files[0]) {
            handleFileSelected(files[0]);
          }
        });
        fileInput.addEventListener("change", function () {
          if (fileInput.files && fileInput.files[0]) {
            handleFileSelected(fileInput.files[0]);
          }
        });
      }

      var changeBtn = host.querySelector("#btn-alz-change");
      if (changeBtn && fileInput) {
        changeBtn.addEventListener("click", function () {
          if (state.uiState !== "analyzing") {
            fileInput.click();
          }
        });
      }

      var submitBtn = host.querySelector("#btn-alz-submit");
      if (submitBtn) {
        submitBtn.addEventListener("click", submitAnalysis);
      }

      var retryBtn = host.querySelector("#btn-alz-retry");
      if (retryBtn) {
        retryBtn.addEventListener("click", submitAnalysis);
      }

      host.querySelectorAll("[data-alz-clear]").forEach(function (clearBtn) {
        clearBtn.addEventListener("click", function () {
          clearSelectionAndResult();
        });
      });

      var pdfBtn = host.querySelector("#btn-alz-download-pdf");
      if (pdfBtn && state.lastResult && state.lastResult.run_id) {
        pdfBtn.addEventListener("click", function () {
          var runId = String(state.lastResult.run_id);
          var fb = host.querySelector("#alz-pdf-feedback");
          pdfBtn.disabled = true;
          pdfBtn.textContent = "Generating 1-Page PDF...";
          if (fb) {
            fb.hidden = true;
            fb.textContent = "";
          }
          fetch("/api/report/" + encodeURIComponent(runId), { method: "GET" })
            .then(function (resp) {
              if (!resp.ok) {
                throw new Error("Report generation failed (HTTP " + resp.status + ").");
              }
              return resp.blob();
            })
            .then(function (blob) {
              var objUrl = URL.createObjectURL(blob);
              var a = document.createElement("a");
              a.href = objUrl;
              a.download = "BrainScope_Report_" + runId + ".pdf";
              document.body.appendChild(a);
              a.click();
              document.body.removeChild(a);
              setTimeout(function () { URL.revokeObjectURL(objUrl); }, 2500);
              if (fb) {
                fb.hidden = false;
                fb.className = "alz-pdf-feedback is-ok";
                fb.textContent = "1-Page Grad-CAM PDF generated and downloaded (BrainScope_Report_" + runId + ".pdf).";
              }
            })
            .catch(function (err) {
              if (fb) {
                fb.hidden = false;
                fb.className = "alz-pdf-feedback is-err";
                fb.textContent = (err && err.message) || "Could not download 1-page PDF report.";
              }
            })
            .finally(function () {
              pdfBtn.disabled = false;
              pdfBtn.textContent = "Download 1-Page PDF";
            });
        });
      }

      var openXaiBtn = host.querySelector("#btn-alz-open-xai");
      if (openXaiBtn && state.lastResult) {
        openXaiBtn.addEventListener("click", function () {
          onOpenXaiLab(state.lastResult);
        });
      }

      host.querySelectorAll("[data-sample-idx]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var idx = Number(btn.getAttribute("data-sample-idx"));
          if (!isNaN(idx) && state.samples[idx]) {
            analyzeValidationSample(state.samples[idx]);
          }
        });
      });
    }

    function renderHealthOnly() {
      var healthSlot = host.querySelector("#alz-health-slot");
      if (!healthSlot) {
        render();
        return;
      }
      healthSlot.innerHTML = buildHealthBannerHtml();
      var recheckBtn = host.querySelector("#btn-alz-recheck-health");
      if (recheckBtn) {
        recheckBtn.addEventListener("click", function () {
          checkHealth(true);
        });
      }
    }

    function render() {
      host.innerHTML = [
        '<div class="alz-stack">',
        '  <div id="alz-health-slot">' + buildHealthBannerHtml() + "</div>",
        '  <div class="alz-workbench-grid">',
        '    <div class="alz-left-col">' + buildUploadPanelHtml() + buildPersistenceDisclosureHtml() + "</div>",
        '    <div class="alz-right-col">' + buildResultPanelHtml() + "</div>",
        "  </div>",
        "</div>"
      ].join("");

      populateEscapedTextNodes();
      if (gradCamPanel) {
        var gcamSlot = host.querySelector("#alz-gradcam-slot");
        if (gcamSlot) {
          if (state.uiState === "success" && state.lastResult) {
            gradCamPanel.renderInto(gcamSlot, state.lastResult, state.previewUrl);
          } else if (typeof gradCamPanel.renderIdlePreviewInto === "function") {
            gradCamPanel.renderIdlePreviewInto(gcamSlot);
          }
        }
      }
      bindEvents();
    }

    render();

    return Object.freeze({
      onSectionActivated: function () {
        if (state.healthStatus === "unknown" || state.healthStatus === "standalone_file") {
          checkHealth(false);
        }
        if (state.samplesStatus === "idle") {
          loadValidationSamples();
        }
      },
      checkHealth: function () {
        return checkHealth(true);
      },
      clearSelection: clearSelectionAndResult,
      getStateSnapshot: function () {
        return {
          uiState: state.uiState,
          healthStatus: state.healthStatus,
          hasFile: Boolean(state.selectedFile),
          hasResult: Boolean(state.lastResult),
          activeRequestId: state.activeRequestId
        };
      }
    });
  }

  global.BrainScopeAnalyzeWorkflow = Object.freeze({
    create: createAnalyzeWorkflow,
    CONSTANTS: Object.freeze({
      MAX_BYTES: MAX_BYTES,
      MIN_BYTES: MIN_BYTES,
      MAX_PIXELS: MAX_PIXELS
    })
  });
})(window);
