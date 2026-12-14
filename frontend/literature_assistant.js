/**
 * BrainScope-XAI — Stage 08 Optional Secondary Research Literature Helper
 *
 * Strictly secondary, collapsed by default inside #section-story:
 *  - Performs ZERO requests on initial page load (checks /api/literature/status only when expanded)
 *  - Accepts text-only questions (3..500 chars); zero MRI scan / run_id / file context attached
 *  - Fails closed whenever Ollama loopback runtime or index is unavailable
 *  - Zero persistence (in-memory thread cleared cleanly on Clear chat / reload)
 *  - All model text and citations rendered escaped without raw HTML execution
 */
(function (global) {
  "use strict";

  var MAX_LEN = 500;

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function createLiteratureHelper(options) {
    var opts = options || {};
    var host = opts.host;
    if (!host) return null;

    var state = {
      isOpen: false,
      statusState: "unverified", // unverified | checking | available | unavailable
      statusDetail: "Expand this optional helper to check whether the local offline literature runtime is running.",
      embedModel: "",
      chatModel: "",
      sourceCount: 0,
      chunkCount: 0,
      isQuerying: false,
      abortController: null,
      sessionToken: 0,
      entries: [], // in-memory Q&A items only
      expandedCitationKey: ""
    };

    function checkStatus(force) {
      if (!force && global.location && global.location.protocol === "file:") {
        state.statusState = "unavailable";
        state.statusDetail =
          "Unavailable in standalone file preview. Launch the local FastAPI server with an active local Ollama instance to query curated papers offline.";
        renderBodyOnly();
        return Promise.resolve();
      }
      state.statusState = "checking";
      state.statusDetail = "Checking local literature index and loopback Ollama runtime...";
      renderBodyOnly();

      return fetch("/api/literature/status", {
        method: "GET",
        cache: "no-store",
        headers: { Accept: "application/json" }
      })
        .then(function (resp) {
          return resp.json().catch(function () { return {}; }).then(function (data) {
            return { resp: resp, data: data };
          });
        })
        .then(function (res) {
          var data = res.data || {};
          if (!res.resp.ok || data.available !== true) {
            state.statusState = "unavailable";
            state.statusDetail =
              data.reason ||
              data.detail ||
              "Local literature assistant unavailable (offline Ollama runtime or built index missing).";
          } else {
            state.statusState = "available";
            state.embedModel = String(data.embed_model || "");
            state.chatModel = String(data.chat_model || "");
            state.sourceCount = Number(data.source_count || 0);
            state.chunkCount = Number(data.chunk_count || 0);
            state.statusDetail =
              "Local offline runtime ready (" +
              state.sourceCount +
              " verified sources, " +
              state.chunkCount +
              " indexed sections/pages; zero external API calls).";
          }
        })
        .catch(function () {
          state.statusState = "unavailable";
          state.statusDetail = "Could not reach /api/literature/status on the local backend.";
        })
        .finally(function () {
          renderBodyOnly();
        });
    }

    function clearChat() {
      state.sessionToken += 1;
      if (state.abortController) {
        try {
          state.abortController.abort();
        } catch (_e) {}
        state.abortController = null;
      }
      state.isQuerying = false;
      state.entries = [];
      state.expandedCitationKey = "";
      renderBodyOnly();
    }

    function submitQuestion(rawQuestion) {
      var q = String(rawQuestion || "").trim();
      if (state.statusState !== "available" || state.isQuerying) return;
      if (q.length < 3 || q.length > MAX_LEN) {
        state.entries.unshift({
          id: "err_" + Date.now(),
          question: q,
          status: "client_error",
          answer: "Enter a question between 3 and " + MAX_LEN + " characters.",
          citations: [],
          nearest_sources: []
        });
        renderBodyOnly();
        return;
      }

      var token = state.sessionToken;
      var ctrl = typeof AbortController === "function" ? new AbortController() : null;
      state.abortController = ctrl;
      state.isQuerying = true;
      renderBodyOnly();

      fetch("/api/literature/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        // Strict text-only payload: zero image, upload, run_id, or scan fields ever attached
        body: JSON.stringify({ question: q }),
        signal: ctrl ? ctrl.signal : undefined
      })
        .then(function (resp) {
          return resp.json().catch(function () { return {}; }).then(function (body) {
            return { resp: resp, body: body };
          });
        })
        .then(function (res) {
          if (token !== state.sessionToken) return;
          state.abortController = null;
          state.isQuerying = false;
          var resp = res.resp;
          var body = res.body || {};

          if (resp.status === 503) {
            state.statusState = "unavailable";
            state.statusDetail =
              body.detail || "Local literature runtime unavailable (HTTP 503).";
            state.entries.unshift({
              id: "unavail_" + Date.now(),
              question: q,
              status: "unavailable",
              answer: state.statusDetail,
              citations: [],
              nearest_sources: []
            });
          } else if (!resp.ok) {
            state.entries.unshift({
              id: "err_" + Date.now(),
              question: q,
              status: "error",
              answer: body.detail || "Request failed (HTTP " + resp.status + ").",
              citations: [],
              nearest_sources: []
            });
          } else {
            state.entries.unshift({
              id: "ans_" + Date.now(),
              question: q,
              status: body.status || "answered",
              answer: String(body.answer || ""),
              citations: Array.isArray(body.citations) ? body.citations : [],
              nearest_sources: Array.isArray(body.nearest_sources) ? body.nearest_sources : []
            });
          }
          renderBodyOnly();
        })
        .catch(function (err) {
          if (err && err.name === "AbortError") return;
          if (token !== state.sessionToken) return;
          state.abortController = null;
          state.isQuerying = false;
          state.entries.unshift({
            id: "net_" + Date.now(),
            question: q,
            status: "error",
            answer: "Could not reach the local assistant endpoint.",
            citations: [],
            nearest_sources: []
          });
          renderBodyOnly();
        });
    }

    function buildBodyHtml() {
      var isReady = state.statusState === "available";
      var badgeCls = isReady ? "is-ready" : state.statusState === "checking" ? "is-neutral" : "is-unavailable";
      var badgeText = isReady
        ? "Offline assistant ready"
        : state.statusState === "checking"
          ? "Checking local runtime..."
          : "Assistant disabled / unavailable";

      var formHtml = [
        '<div class="lit-helper-status-bar">',
        '  <span class="alz-status-badge ' + badgeCls + '">' + escapeHtml(badgeText) + "</span>",
        '  <button type="button" class="btn btn-secondary btn-sm" id="btn-lit-recheck">Recheck local runtime</button>',
        "</div>",
        '<p class="lit-helper-status-detail">' + escapeHtml(state.statusDetail) + "</p>",
        '<div class="lit-helper-scope" role="note">',
        "  <strong>Scope &amp; privacy:</strong> Queries only curated research PDFs (<code>P01–P19, R17–R20</code>) and committed project handoff records using local Ollama. Never accesses uploaded scans, predictions, or clinical records; conversation stays in memory only.",
        "</div>",
        '<form class="lit-helper-form" id="lit-helper-form">',
        '  <label for="lit-question-input" class="lit-helper-label">Ask about the curated literature or BrainScope methods (max 500 chars):</label>',
        '  <div class="lit-helper-input-row">',
        '    <input type="text" id="lit-question-input" class="lit-helper-input" maxlength="' + MAX_LEN + '" placeholder="e.g., What did Base Paper P07 Table 5 report for EfficientNetV2-B3?"' + (!isReady || state.isQuerying ? " disabled" : "") + ">",
        '    <button type="submit" class="btn btn-primary btn-sm" id="btn-lit-ask"' + (!isReady || state.isQuerying ? " disabled" : "") + ">" + (state.isQuerying ? "Querying..." : "Ask") + "</button>",
        '    <button type="button" class="btn btn-outline btn-sm" id="btn-lit-clear">Clear chat</button>',
        "  </div>",
        "</form>"
      ].join("");

      var threadHtml = "";
      if (state.entries.length > 0) {
        threadHtml = state.entries
          .map(function (entry) {
            var citHtml = "";
            if (entry.citations.length > 0) {
              var citChips = entry.citations
                .map(function (cit, idx) {
                  var key = entry.id + "_" + idx;
                  var isSel = state.expandedCitationKey === key;
                  return [
                    '<button type="button" class="lit-cit-chip' + (isSel ? " is-active" : "") + '" data-cit-key="' + escapeHtml(key) + '" aria-expanded="' + (isSel ? "true" : "false") + '">',
                    escapeHtml(cit.source_id + " · " + cit.locator),
                    "</button>"
                  ].join("");
                })
                .join("");

              var expandedCitCard = "";
              entry.citations.forEach(function (cit, idx) {
                var key = entry.id + "_" + idx;
                if (state.expandedCitationKey === key) {
                  expandedCitCard = [
                    '<div class="lit-cit-detail" role="note">',
                    "  <div><strong>" + escapeHtml(cit.source_id) + ":</strong> " + escapeHtml(cit.title) + "</div>",
                    "  <div><strong>Location:</strong> " + escapeHtml(cit.locator) + (cit.doi ? " | <strong>DOI:</strong> <code>" + escapeHtml(cit.doi) + "</code>" : "") + "</div>",
                    "  <div><strong>Source path:</strong> <code>" + escapeHtml(cit.local_rel_path || "") + "</code></div>",
                    "</div>"
                  ].join("");
                }
              });

              citHtml = '<div class="lit-cit-wrap"><div class="lit-cit-row">' + citChips + "</div>" + expandedCitCard + "</div>";
            } else if (entry.nearest_sources && entry.nearest_sources.length > 0) {
              var nearestItems = entry.nearest_sources
                .map(function (ns) {
                  return "<li><code>" + escapeHtml(ns.source_id) + "</code> — " + escapeHtml(ns.title) + " (" + escapeHtml(ns.locator) + ")</li>";
                })
                .join("");
              citHtml = '<div class="lit-nearest-box"><strong>Nearest candidate sources:</strong><ul class="hist-bullet-list">' + nearestItems + "</ul></div>";
            }

            return [
              '<article class="lit-qa-item">',
              '  <div class="lit-qa-q"><strong>Question:</strong> ' + escapeHtml(entry.question) + "</div>",
              '  <div class="lit-qa-a">' + escapeHtml(entry.answer) + "</div>",
              citHtml,
              "</article>"
            ].join("");
          })
          .join("");
      }

      return formHtml + (threadHtml ? '<div class="lit-thread" aria-live="polite">' + threadHtml + "</div>" : "");
    }

    function bindBodyEvents(bodyHost) {
      var recheck = bodyHost.querySelector("#btn-lit-recheck");
      if (recheck) {
        recheck.addEventListener("click", function () {
          checkStatus(true);
        });
      }
      var form = bodyHost.querySelector("#lit-helper-form");
      var inp = bodyHost.querySelector("#lit-question-input");
      if (form && inp) {
        form.addEventListener("submit", function (ev) {
          ev.preventDefault();
          submitQuestion(inp.value);
        });
      }
      var clearBtn = bodyHost.querySelector("#btn-lit-clear");
      if (clearBtn) {
        clearBtn.addEventListener("click", clearChat);
      }
      bodyHost.querySelectorAll("[data-cit-key]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var key = btn.getAttribute("data-cit-key") || "";
          state.expandedCitationKey = state.expandedCitationKey === key ? "" : key;
          renderBodyOnly();
          var sameBtn = bodyHost.querySelector('[data-cit-key="' + key + '"]');
          if (sameBtn) sameBtn.focus();
        });
      });
    }

    function renderBodyOnly() {
      var bodyHost = host.querySelector("#lit-helper-body");
      if (!bodyHost) return;
      bodyHost.innerHTML = buildBodyHtml();
      bindBodyEvents(bodyHost);
    }

    function renderShell() {
      host.innerHTML = [
        '<section class="card lit-helper-card" aria-label="Optional local research literature helper">',
        '  <div class="card-body">',
        '    <details class="compact-disclosure" id="lit-helper-details">',
        "      <summary>Research literature helper (optional offline tool &mdash; not for scan reading)</summary>",
        '      <div class="disclosure-body" id="lit-helper-body"></div>',
        "    </details>",
        "  </div>",
        "</section>"
      ].join("");

      renderBodyOnly();

      var details = host.querySelector("#lit-helper-details");
      if (details) {
        details.addEventListener("toggle", function () {
          state.isOpen = details.open;
          if (details.open && state.statusState === "unverified") {
            checkStatus(false);
          }
        });
      }
    }

    renderShell();

    return Object.freeze({
      checkStatus: function () {
        return checkStatus(true);
      },
      clearChat: clearChat,
      getStateSnapshot: function () {
        return {
          isOpen: state.isOpen,
          statusState: state.statusState,
          isQuerying: state.isQuerying,
          entryCount: state.entries.length
        };
      }
    });
  }

  global.BrainScopeLiteratureHelper = Object.freeze({
    create: createLiteratureHelper
  });
})(window);
