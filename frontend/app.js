/**
 * BrainScope-XAI — Stage 01 Clean Application Shell Controller
 *
 * Manages the 3 primary destinations ("How the project developed",
 * "Final results", "Analyze an MRI"), accessible mobile drawer behavior,
 * and initialization of the finite Story-Player controller without making
 * backend API calls or loading dataset/result artifacts.
 */
(function (global) {
  "use strict";

  var DESTINATIONS = Object.freeze({
    story: {
      sectionId: "section-story",
      headingId: "story-section-heading",
      label: "How the project developed",
      hash: "#how-it-developed"
    },
    results: {
      sectionId: "section-results",
      headingId: "final-results-heading",
      label: "Final results",
      hash: "#final-results"
    },
    analyze: {
      sectionId: "section-analyze",
      headingId: "analyze-mri-heading",
      label: "Analyze MRI & Grad-CAM",
      hash: "#analyze-mri"
    },
    xai: {
      sectionId: "section-xai",
      headingId: "xai-section-heading",
      label: "Explainable AI",
      hash: "#explainable-ai"
    }
  });

  var currentDestination = "story";
  var storyController = null;
  var analyzeController = null;
  var xaiController = null;
  var litController = null;

  var PREFS_KEY = "brainscope_ui_prefs_v1";
  var prefs = { theme: "light", speed: 4500, motion: "auto" };

  function loadPrefs() {
    try {
      var raw = global.localStorage && global.localStorage.getItem(PREFS_KEY);
      if (raw) {
        var p = JSON.parse(raw);
        if (p && (p.theme === "light" || p.theme === "dark")) prefs.theme = p.theme;
        if (p && (p.speed === 3000 || p.speed === 4500 || p.speed === 7000)) prefs.speed = p.speed;
        if (p && (p.motion === "auto" || p.motion === "reduce")) prefs.motion = p.motion;
      }
    } catch (_e) {}
  }

  function savePrefs() {
    try {
      if (global.localStorage) {
        global.localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
      }
    } catch (_e) {}
  }

  function applyPrefsToDom() {
    var root = document.documentElement;
    if (root) {
      root.setAttribute("data-theme", prefs.theme);
      if (prefs.motion === "reduce") {
        root.setAttribute("data-motion", "reduce");
      } else {
        root.removeAttribute("data-motion");
      }
    }
    var tBtn = document.getElementById("btn-theme-toggle");
    if (tBtn) {
      var isDark = prefs.theme === "dark";
      tBtn.textContent = isDark ? "Light mode" : "Dark mode";
      tBtn.setAttribute("aria-pressed", isDark ? "true" : "false");
    }
    document.querySelectorAll("[data-set-theme]").forEach(function (b) {
      var a = b.getAttribute("data-set-theme") === prefs.theme;
      b.classList.toggle("btn-primary", a);
      b.classList.toggle("btn-outline", !a);
    });
    document.querySelectorAll("[data-set-speed]").forEach(function (b) {
      var a = Number(b.getAttribute("data-set-speed")) === prefs.speed;
      b.classList.toggle("btn-primary", a);
      b.classList.toggle("btn-outline", !a);
    });
    document.querySelectorAll("[data-set-motion]").forEach(function (b) {
      var a = b.getAttribute("data-set-motion") === prefs.motion;
      b.classList.toggle("btn-primary", a);
      b.classList.toggle("btn-outline", !a);
    });
    if (storyController) {
      if (typeof storyController.setIntervalMs === "function") {
        storyController.setIntervalMs(prefs.speed);
      }
      if (prefs.motion === "reduce" && typeof storyController.pause === "function") {
        storyController.pause();
      }
      if (typeof storyController.refreshMotionState === "function") {
        storyController.refreshMotionState();
      }
    }
  }

  function initSettingsAndTheme() {
    loadPrefs();
    applyPrefsToDom();

    var themeBtn = document.getElementById("btn-theme-toggle");
    var openBtn = document.getElementById("btn-open-settings");
    var closeBtn = document.getElementById("btn-close-settings");
    var pop = document.getElementById("app-settings-popover");

    function setSettingsOpen(open) {
      if (!pop || !openBtn) return;
      pop.hidden = !open;
      openBtn.setAttribute("aria-expanded", open ? "true" : "false");
    }

    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        prefs.theme = prefs.theme === "dark" ? "light" : "dark";
        savePrefs();
        applyPrefsToDom();
      });
    }
    if (openBtn && pop) {
      openBtn.addEventListener("click", function (ev) {
        ev.stopPropagation();
        setSettingsOpen(pop.hidden);
      });
    }
    if (closeBtn) {
      closeBtn.addEventListener("click", function () {
        setSettingsOpen(false);
        if (openBtn) openBtn.focus();
      });
    }
    document.addEventListener("click", function (ev) {
      if (pop && !pop.hidden && !pop.contains(ev.target) && ev.target !== openBtn) {
        setSettingsOpen(false);
      }
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && pop && !pop.hidden) {
        setSettingsOpen(false);
        if (openBtn) openBtn.focus();
      }
    });

    document.querySelectorAll("[data-set-theme]").forEach(function (b) {
      b.addEventListener("click", function () {
        prefs.theme = b.getAttribute("data-set-theme") === "dark" ? "dark" : "light";
        savePrefs();
        applyPrefsToDom();
      });
    });
    document.querySelectorAll("[data-set-speed]").forEach(function (b) {
      b.addEventListener("click", function () {
        prefs.speed = Number(b.getAttribute("data-set-speed")) || 4500;
        savePrefs();
        applyPrefsToDom();
      });
    });
    document.querySelectorAll("[data-set-motion]").forEach(function (b) {
      b.addEventListener("click", function () {
        prefs.motion = b.getAttribute("data-set-motion") === "reduce" ? "reduce" : "auto";
        savePrefs();
        applyPrefsToDom();
      });
    });
  }

  function setSidebarOpen(open) {
    var sidebar = document.getElementById("sidebar");
    var toggleBtn = document.getElementById("btn-toggle-sidebar");
    var backdrop = document.getElementById("sidebar-backdrop");

    if (!sidebar) return;
    sidebar.classList.toggle("open", open);
    if (toggleBtn) {
      toggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
    }
    if (backdrop) {
      backdrop.hidden = !open;
    }
  }

  function switchDestination(destKey, options) {
    var cfg = DESTINATIONS[destKey];
    if (!cfg) return;
    var opts = options || {};

    if (destKey !== "story" && storyController) {
      // Leaving the story route must clear any active story timers.
      storyController.pause();
    }

    currentDestination = destKey;

    document.querySelectorAll(".sidebar-nav .nav-item").forEach(function (link) {
      var isTarget = link.getAttribute("data-dest") === destKey;
      link.classList.toggle("active", isTarget);
      if (isTarget) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    });

    Object.keys(DESTINATIONS).forEach(function (key) {
      var sectionEl = document.getElementById(DESTINATIONS[key].sectionId);
      if (!sectionEl) return;
      var active = key === destKey;
      sectionEl.classList.toggle("active", active);
      sectionEl.hidden = !active;
    });

    var breadcrumb = document.getElementById("breadcrumb-title");
    if (breadcrumb) {
      breadcrumb.textContent = cfg.label;
    }

    setSidebarOpen(false);

    if (opts.updateHash !== false && global.location && global.history && global.history.replaceState) {
      try {
        global.history.replaceState(null, "", cfg.hash);
      } catch (_err) {
        // Ignore history restrictions under non-standard schemes.
      }
    }

    if (destKey === "analyze" && analyzeController && typeof analyzeController.onSectionActivated === "function") {
      analyzeController.onSectionActivated();
    }
    if (destKey === "xai" && xaiController && typeof xaiController.onSectionActivated === "function") {
      xaiController.onSectionActivated();
    }

    if (opts.focusHeading) {
      var heading = document.getElementById(cfg.headingId);
      if (heading && typeof heading.focus === "function") {
        heading.focus();
      }
    }
  }

  function resolveInitialDestination() {
    var hash = (global.location && global.location.hash) || "";
    var match = Object.keys(DESTINATIONS).find(function (key) {
      return DESTINATIONS[key].hash === hash;
    });
    return match || "story";
  }

  function initNavigation() {
    document.querySelectorAll(".sidebar-nav .nav-item").forEach(function (link) {
      link.addEventListener("click", function (event) {
        event.preventDefault();
        var target = link.getAttribute("data-dest");
        switchDestination(target, { focusHeading: true });
      });
    });

    var toggleBtn = document.getElementById("btn-toggle-sidebar");
    var closeBtn = document.getElementById("btn-close-sidebar");
    var backdrop = document.getElementById("sidebar-backdrop");

    if (toggleBtn) {
      toggleBtn.addEventListener("click", function () {
        var sidebar = document.getElementById("sidebar");
        var isOpen = Boolean(sidebar && sidebar.classList.contains("open"));
        setSidebarOpen(!isOpen);
      });
    }

    if (closeBtn) {
      closeBtn.addEventListener("click", function () {
        setSidebarOpen(false);
        if (toggleBtn) toggleBtn.focus();
      });
    }

    if (backdrop) {
      backdrop.addEventListener("click", function () {
        setSidebarOpen(false);
      });
    }

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape") {
        var sidebar = document.getElementById("sidebar");
        if (sidebar && sidebar.classList.contains("open")) {
          setSidebarOpen(false);
          if (toggleBtn) toggleBtn.focus();
        }
      }
    });

    global.addEventListener("hashchange", function () {
      var target = resolveInitialDestination();
      if (target !== currentDestination) {
        switchDestination(target, { updateHash: false, focusHeading: true });
      }
    });
  }

  function initApp() {
    initNavigation();
    initSettingsAndTheme();

    if (global.BrainScopeStory && typeof global.BrainScopeStory.createController === "function") {
      var combinedScenes = []
        .concat(Array.isArray(global.BrainScopeHistoryScenes) ? global.BrainScopeHistoryScenes : [])
        .concat(Array.isArray(global.BrainScopeResearchScenes) ? global.BrainScopeResearchScenes : [])
        .concat(global.BrainScopeEnsembleScene ? [global.BrainScopeEnsembleScene] : []);
      storyController = global.BrainScopeStory.createController({
        scenes: combinedScenes.length > 0 ? combinedScenes : undefined,
        intervalMs: prefs.speed,
        onSkipToResults: function () {
          switchDestination("results", { focusHeading: true });
        }
      });
      applyPrefsToDom();
    }

    var resultsHost = document.getElementById("final-results-host");
    if (resultsHost && global.BrainScopeFinalResults && typeof global.BrainScopeFinalResults.renderInto === "function") {
      global.BrainScopeFinalResults.renderInto(resultsHost, {
        onGoToStoryScene: function (sceneIndex) {
          switchDestination("story", { focusHeading: true });
          if (storyController && typeof storyController.goToScene === "function") {
            storyController.goToScene(sceneIndex);
          }
        },
        onGoToXai: function () {
          switchDestination("xai", { focusHeading: true });
        }
      });
    }

    var xaiHost = document.getElementById("xai-lab-host");
    if (xaiHost && global.BrainScopeXaiLab && typeof global.BrainScopeXaiLab.create === "function") {
      xaiController = global.BrainScopeXaiLab.create({
        host: xaiHost,
        onGoToAnalyze: function () {
          switchDestination("analyze", { focusHeading: true });
        }
      });
    }

    var analyzeHost = document.getElementById("analyze-workflow-host");
    if (analyzeHost && global.BrainScopeAnalyzeWorkflow && typeof global.BrainScopeAnalyzeWorkflow.create === "function") {
      analyzeController = global.BrainScopeAnalyzeWorkflow.create({
        host: analyzeHost,
        onAnalysisComplete: function (resultPayload) {
          if (xaiController && typeof xaiController.setLatestRun === "function") {
            xaiController.setLatestRun(resultPayload);
          }
        },
        onClearResult: function () {
          if (xaiController && typeof xaiController.clearRun === "function") {
            xaiController.clearRun();
          }
        },
        onOpenXaiLab: function (resultPayload) {
          switchDestination("xai", { focusHeading: true });
          if (xaiController && resultPayload && resultPayload.run_id && typeof xaiController.inspectRun === "function") {
            xaiController.inspectRun(resultPayload.run_id, resultPayload.filename);
          }
        }
      });
      if (global.location && (global.location.protocol === "http:" || global.location.protocol === "https:")) {
        analyzeController.onSectionActivated();
      }
    }

    var litHost = document.getElementById("lit-helper-host");
    if (litHost && global.BrainScopeLiteratureHelper && typeof global.BrainScopeLiteratureHelper.create === "function") {
      litController = global.BrainScopeLiteratureHelper.create({
        host: litHost
      });
    }

    var initialDest = resolveInitialDestination();
    switchDestination(initialDest, { updateHash: false, focusHeading: false });

    global.BrainScopeShell = Object.freeze({
      switchDestination: switchDestination,
      getCurrentDestination: function () {
        return currentDestination;
      },
      getStoryController: function () {
        return storyController;
      },
      getAnalyzeController: function () {
        return analyzeController;
      },
      getXaiController: function () {
        return xaiController;
      },
      getLiteratureController: function () {
        return litController;
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
})(window);
