/**
 * BrainScope-XAI — Finite Storyboard Scene Controller (Stage 01 Shell)
 *
 * Keeps all scene content strictly declarative and separated from timing logic.
 * Initialized paused at Scene 1 with zero autoplay, zero auto-looping, and
 * single-owner timer cleanup across manual stepping, tab hide, route switch,
 * reduced-motion preference changes, and page unmount.
 */
(function (global) {
  "use strict";

  var DEFAULT_INTERVAL_MS = 4500;

  /**
   * Explicit Stage 01 scene record shape:
   * {
   *   id: string,
   *   title: string,
   *   shortText: string,
   *   evidenceRef: string,
   *   visualComponent: string,
   *   descriptiveText: string,
   *   details: string,
   *   isTemporaryFixture: boolean
   * }
   *
   * TEMPORARY STAGE 01 SHELL FIXTURE:
   * Contains zero model scores, zero literature numbers, and zero inference data.
   * Replaced by approved Stage 00 storyboard scenes in Stage 02.
   */
  var TEMPORARY_SHELL_SCENES = Object.freeze([
    Object.freeze({
      id: "shell-fixture-01",
      title: "Shell Preview — Initial Paused Story Frame",
      shortText:
        "Temporary Stage 01 shell fixture. The story controller initializes paused on Scene 1 with separate visual and text regions and a compact evidence disclosure below. Approved project-history content is populated in Stage 02.",
      evidenceRef: "Stage 01 Shell Fixture (no metrics loaded)",
      visualComponent: "shell-layout-overview",
      descriptiveText:
        "Schematic diagram showing the story player layout with separated diagram region, short explanatory text region, and keyboard-operable scene controls.",
      details:
        "Stage 01 verifies page structure, three primary destinations, system typography, keyboard focus rings, and non-overlapping layout before any storyboard metrics or figures are inserted.",
      isTemporaryFixture: true
    }),
    Object.freeze({
      id: "shell-fixture-02",
      title: "Shell Preview — Bounded Step & Progress Indicator",
      shortText:
        "Temporary Stage 01 shell fixture. Advancing to Scene 2 updates the scene counter, step progressbar, linked details disclosure, and polite screen-reader announcement without overlaying text on figures.",
      evidenceRef: "Stage 01 Shell Fixture (step mechanics only)",
      visualComponent: "shell-step-mechanics",
      descriptiveText:
        "Schematic sequence diagram representing finite step transitions from Scene 1 to Scene 2 with deterministic timer clearing between transitions.",
      details:
        "Progress indicators encode only step position (Scene X of Y) and never imply accuracy percentages or calibration thresholds.",
      isTemporaryFixture: true
    }),
    Object.freeze({
      id: "shell-fixture-03",
      title: "Shell Preview — Finite Completion & Skip Path",
      shortText:
        "Temporary Stage 01 shell fixture. Playback reaches the final scene and stops automatically in a paused state without looping. Users can restart at Scene 1 or skip directly to Final results.",
      evidenceRef: "Stage 01 Shell Fixture (stop-at-end contract)",
      visualComponent: "shell-stop-contract",
      descriptiveText:
        "Schematic state diagram showing playback stopping automatically at the last scene and a focus-safe skip control pointing to the Final results heading.",
      details:
        "Browser tab hide, navigation to another section, page unload, or active prefers-reduced-motion settings clear all pending timers immediately.",
      isTemporaryFixture: true
    })
  ]);

  function escapeSvgText(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderFixtureSvg(scene, index, total) {
    var activeBox = index % 3;
    var labels = ["1. Start (Paused)", "2. Finite Step", "3. Stop / Skip"];
    var boxesHtml = "";

    for (var i = 0; i < 3; i++) {
      var x = 28 + i * 124;
      var isCurrent = i === activeBox;
      var fill = isCurrent ? "#EFF6FF" : "#F8FAFC";
      var stroke = isCurrent ? "#1D4ED8" : "#CBD5E1";
      var textColor = isCurrent ? "#1E40AF" : "#475569";

      boxesHtml +=
        '<rect x="' +
        x +
        '" y="58" width="106" height="68" rx="6" fill="' +
        fill +
        '" stroke="' +
        stroke +
        '" stroke-width="' +
        (isCurrent ? "2.5" : "1.5") +
        '"/>' +
        '<text x="' +
        (x + 53) +
        '" y="96" text-anchor="middle" font-size="11" font-weight="700" fill="' +
        textColor +
        '">' +
        escapeSvgText(labels[i]) +
        "</text>";

      if (i < 2) {
        boxesHtml +=
          '<line x1="' +
          (x + 106) +
          '" y1="92" x2="' +
          (x + 124) +
          '" y2="92" stroke="#64748B" stroke-width="2" stroke-linecap="round"/>';
      }
    }

    return (
      '<svg class="story-schematic-svg" viewBox="0 0 400 180" role="img" aria-labelledby="story-svg-title story-svg-desc">' +
      '<title id="story-svg-title">' +
      escapeSvgText(scene.title) +
      "</title>" +
      '<desc id="story-svg-desc">' +
      escapeSvgText(scene.descriptiveText) +
      "</desc>" +
      '<rect x="6" y="6" width="388" height="168" rx="8" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>' +
      '<text x="20" y="34" font-size="11" font-weight="700" fill="#475569">STAGE 01 SHELL FIXTURE · SCENE ' +
      (index + 1) +
      " OF " +
      total +
      "</text>" +
      boxesHtml +
      '<text x="20" y="154" font-size="10.5" fill="#64748B">Schematic placeholder only — approved history diagrams added in Stage 02+</text>' +
      "</svg>"
    );
  }

  function createStoryController(options) {
    var cfg = options || {};
    var scenes =
      Array.isArray(cfg.scenes) && cfg.scenes.length > 0
        ? cfg.scenes.slice()
        : TEMPORARY_SHELL_SCENES;
    var intervalMs =
      typeof cfg.intervalMs === "number" && cfg.intervalMs >= 500
        ? cfg.intervalMs
        : DEFAULT_INTERVAL_MS;
    var onSkipToResults =
      typeof cfg.onSkipToResults === "function" ? cfg.onSkipToResults : function () {};

    var dom = {
      prevBtn: document.getElementById("story-prev"),
      nextBtn: document.getElementById("story-next"),
      playBtn: document.getElementById("story-play-toggle"),
      playLabel: document.getElementById("story-play-label"),
      restartBtn: document.getElementById("story-restart"),
      replayBtn: document.getElementById("story-replay-anim"),
      skipBtn: document.getElementById("story-skip-results"),
      counter: document.getElementById("story-counter"),
      progressTrack: document.getElementById("story-progress-track"),
      progressFill: document.getElementById("story-progress-fill"),
      sceneIndexNav: document.getElementById("story-scene-dots"),
      fixtureTag: document.getElementById("story-fixture-tag"),
      title: document.getElementById("story-scene-title"),
      shortText: document.getElementById("story-scene-text"),
      evidenceRef: document.getElementById("story-evidence-ref"),
      caveatBox: document.getElementById("story-caveat-box"),
      caveatText: document.getElementById("story-caveat-text"),
      visualHost: document.getElementById("story-visual-host"),
      visualCaption: document.getElementById("story-visual-caption"),
      detailsEl: document.getElementById("story-details"),
      detailsBody: document.getElementById("story-details-body"),
      liveRegion: document.getElementById("story-live-region"),
      motionNotice: document.getElementById("story-motion-notice")
    };

    var reducedMotionQuery =
      typeof global.matchMedia === "function"
        ? global.matchMedia("(prefers-reduced-motion: reduce)")
        : null;

    var state = {
      currentIndex: 0,
      isPlaying: false,
      timerId: null,
      destroyed: false
    };

    function isReducedMotion() {
      var manualReduce =
        typeof document !== "undefined" &&
        document.documentElement &&
        document.documentElement.getAttribute("data-motion") === "reduce";
      return manualReduce || Boolean(reducedMotionQuery && reducedMotionQuery.matches);
    }

    function clearPendingTimer() {
      if (state.timerId !== null) {
        global.clearTimeout(state.timerId);
        state.timerId = null;
      }
    }

    function announceScene(scene, index) {
      if (!dom.liveRegion) return;
      dom.liveRegion.textContent = "";
      dom.liveRegion.textContent =
        "Scene " + (index + 1) + " of " + scenes.length + ": " + scene.title + ".";
    }

    function announceStatus(message) {
      if (!dom.liveRegion) return;
      dom.liveRegion.textContent = message;
    }

    function pausePlayback(reasonText) {
      clearPendingTimer();
      state.isPlaying = false;
      updateControlState();
      if (reasonText) {
        announceStatus(reasonText);
      }
    }

    function updateControlState() {
      var idx = state.currentIndex;
      var total = scenes.length;
      var atFirst = idx <= 0;
      var atLast = idx >= total - 1;
      var pct = total > 0 ? Math.round(((idx + 1) / total) * 100) : 100;

      if (dom.prevBtn) dom.prevBtn.disabled = atFirst;
      if (dom.nextBtn) dom.nextBtn.disabled = atLast;
      if (dom.replayBtn) dom.replayBtn.disabled = isReducedMotion();

      if (dom.playBtn) {
        dom.playBtn.setAttribute(
          "aria-label",
          state.isPlaying ? "Pause story sequence" : "Play story sequence"
        );
      }
      if (dom.playLabel) {
        dom.playLabel.textContent = state.isPlaying ? "Pause" : "Play";
      }

      if (dom.counter) {
        dom.counter.textContent = "Scene " + (idx + 1) + " of " + total;
      }

      if (dom.progressTrack) {
        dom.progressTrack.setAttribute("aria-valuemin", "1");
        dom.progressTrack.setAttribute("aria-valuemax", String(total));
        dom.progressTrack.setAttribute("aria-valuenow", String(idx + 1));
        dom.progressTrack.setAttribute("aria-valuetext", "Scene " + (idx + 1) + " of " + total);
      }
      if (dom.progressFill) {
        dom.progressFill.style.width = pct + "%";
      }

      if (dom.sceneIndexNav) {
        var dotBtns = dom.sceneIndexNav.querySelectorAll("button[data-scene-index]");
        dotBtns.forEach(function (btn) {
          var bIdx = Number(btn.getAttribute("data-scene-index"));
          if (bIdx === idx) {
            btn.classList.add("is-current");
            btn.setAttribute("aria-current", "step");
          } else {
            btn.classList.remove("is-current");
            btn.removeAttribute("aria-current");
          }
        });
      }

      if (dom.motionNotice) {
        if (isReducedMotion()) {
          dom.motionNotice.hidden = false;
          dom.motionNotice.textContent =
            "Reduced motion is active: visual transitions are disabled and playback remains paused; step scenes manually.";
        } else {
          dom.motionNotice.hidden = true;
          dom.motionNotice.textContent = "";
        }
      }
    }

    function handleSceneSubInteraction() {
      if (state.isPlaying || state.timerId !== null) {
        pausePlayback("Playback paused while inspecting scene details.");
      }
    }

    function renderScene(shouldAnnounce) {
      var scene = scenes[state.currentIndex];
      var total = scenes.length;
      if (!scene) return;

      if (dom.fixtureTag) {
        dom.fixtureTag.hidden = !scene.isTemporaryFixture;
        if (dom.fixtureTag.parentElement) {
          dom.fixtureTag.parentElement.hidden = !scene.isTemporaryFixture;
        }
      }
      if (dom.title) {
        dom.title.textContent = scene.title;
      }
      if (dom.shortText) {
        dom.shortText.textContent = scene.shortText;
      }
      if (dom.evidenceRef) {
        dom.evidenceRef.textContent = scene.evidenceRef;
      }
      if (dom.caveatBox && dom.caveatText) {
        if (scene.caveat) {
          dom.caveatBox.hidden = false;
          dom.caveatText.textContent = scene.caveat;
        } else {
          dom.caveatBox.hidden = true;
          dom.caveatText.textContent = "";
        }
      }
      if (dom.detailsEl) {
        dom.detailsEl.open = false;
      }
      if (dom.detailsBody) {
        if (scene.detailsHtml) {
          dom.detailsBody.innerHTML = scene.detailsHtml;
        } else {
          dom.detailsBody.textContent = scene.details || "";
        }
      }
      if (dom.visualCaption) {
        dom.visualCaption.textContent = scene.descriptiveText;
      }
      if (dom.visualHost) {
        dom.visualHost.classList.remove("wb-animate");
        if (typeof scene.renderVisual === "function") {
          dom.visualHost.innerHTML = scene.renderVisual();
          if (typeof scene.bindControls === "function") {
            scene.bindControls(dom.visualHost, {
              onInteraction: handleSceneSubInteraction
            });
          }
        } else {
          dom.visualHost.innerHTML = renderFixtureSvg(scene, state.currentIndex, total);
        }
        // Force reflow once so CSS whiteboard keyframe transitions replay on scene entry.
        void dom.visualHost.offsetWidth;
        dom.visualHost.classList.add("wb-animate");
      }

      updateControlState();
      if (shouldAnnounce) {
        announceScene(scene, state.currentIndex);
      }
    }

    function buildSceneIndex() {
      if (!dom.sceneIndexNav) return;
      dom.sceneIndexNav.innerHTML = "";
      scenes.forEach(function (scene, idx) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "story-step-pill";
        btn.setAttribute("data-scene-index", String(idx));
        btn.setAttribute("aria-label", "Go to Scene " + (idx + 1) + " of " + scenes.length + ": " + scene.title);
        btn.textContent = String(idx + 1);
        btn.addEventListener("click", function () {
          goToScene(idx);
        });
        dom.sceneIndexNav.appendChild(btn);
      });
    }

    function scheduleNextTick() {
      clearPendingTimer();
      if (!state.isPlaying || state.destroyed || isReducedMotion()) {
        return;
      }
      if (state.currentIndex >= scenes.length - 1) {
        pausePlayback("Reached the final scene; playback stopped.");
        return;
      }
      state.timerId = global.setTimeout(function () {
        state.timerId = null;
        if (!state.isPlaying || state.destroyed || isReducedMotion()) {
          return;
        }
        if (state.currentIndex < scenes.length - 1) {
          state.currentIndex += 1;
          renderScene(true);
          if (state.currentIndex >= scenes.length - 1) {
            pausePlayback(
              "Scene " +
                scenes.length +
                " of " +
                scenes.length +
                ": " +
                scenes[state.currentIndex].title +
                ". Playback stopped at final scene."
            );
          } else {
            scheduleNextTick();
          }
        } else {
          pausePlayback();
        }
      }, intervalMs);
    }

    function goToScene(targetIndex) {
      if (state.destroyed) return;
      var clamped = Math.max(0, Math.min(scenes.length - 1, targetIndex));
      clearPendingTimer();
      state.isPlaying = false;
      state.currentIndex = clamped;
      renderScene(true);
    }

    function nextScene() {
      if (state.currentIndex >= scenes.length - 1) {
        pausePlayback();
        return;
      }
      goToScene(state.currentIndex + 1);
    }

    function prevScene() {
      if (state.currentIndex <= 0) {
        pausePlayback();
        return;
      }
      goToScene(state.currentIndex - 1);
    }

    function play() {
      if (state.destroyed) return;
      if (state.isPlaying) {
        // Prevent duplicate timers on repeated play clicks.
        return;
      }
      if (isReducedMotion()) {
        clearPendingTimer();
        state.isPlaying = false;
        updateControlState();
        announceStatus("Reduced motion is enabled; use Next, Previous, or scene buttons to step manually.");
        return;
      }
      if (state.currentIndex >= scenes.length - 1) {
        clearPendingTimer();
        state.isPlaying = false;
        updateControlState();
        announceStatus("Reached final scene; activate Restart to return to Scene 1.");
        return;
      }
      state.isPlaying = true;
      updateControlState();
      announceStatus("Story playback started at Scene " + (state.currentIndex + 1) + " of " + scenes.length + ".");
      scheduleNextTick();
    }

    function togglePlay() {
      if (state.isPlaying) {
        pausePlayback("Story playback paused at Scene " + (state.currentIndex + 1) + " of " + scenes.length + ".");
      } else {
        play();
      }
    }

    function restart() {
      clearPendingTimer();
      state.isPlaying = false;
      state.currentIndex = 0;
      renderScene(true);
    }

    function replayCurrentScene() {
      if (state.destroyed || isReducedMotion()) return;
      pausePlayback("Replaying current scene sequence.");
      if (dom.visualHost) {
        dom.visualHost.classList.remove("wb-animate");
        void dom.visualHost.offsetWidth;
        dom.visualHost.classList.add("wb-animate");
      }
    }

    function handleVisibilityChange() {
      if (document.hidden && (state.isPlaying || state.timerId !== null)) {
        pausePlayback("Playback paused when tab lost focus.");
      }
    }

    function handleReducedMotionChange() {
      if (isReducedMotion()) {
        pausePlayback("Playback stopped because reduced-motion preference became active.");
      } else {
        updateControlState();
      }
    }

    function destroy() {
      clearPendingTimer();
      state.isPlaying = false;
      state.destroyed = true;
      document.removeEventListener("visibilitychange", handleVisibilityChange);
      global.removeEventListener("pagehide", destroy);
      if (reducedMotionQuery) {
        if (typeof reducedMotionQuery.removeEventListener === "function") {
          reducedMotionQuery.removeEventListener("change", handleReducedMotionChange);
        } else if (typeof reducedMotionQuery.removeListener === "function") {
          reducedMotionQuery.removeListener(handleReducedMotionChange);
        }
      }
    }

    if (dom.prevBtn) dom.prevBtn.addEventListener("click", prevScene);
    if (dom.nextBtn) dom.nextBtn.addEventListener("click", nextScene);
    if (dom.playBtn) dom.playBtn.addEventListener("click", togglePlay);
    if (dom.restartBtn) dom.restartBtn.addEventListener("click", restart);
    if (dom.replayBtn) dom.replayBtn.addEventListener("click", replayCurrentScene);
    if (dom.skipBtn) {
      dom.skipBtn.addEventListener("click", function () {
        pausePlayback();
        onSkipToResults();
      });
    }

    document.addEventListener("visibilitychange", handleVisibilityChange);
    global.addEventListener("pagehide", destroy);

    if (reducedMotionQuery) {
      if (typeof reducedMotionQuery.addEventListener === "function") {
        reducedMotionQuery.addEventListener("change", handleReducedMotionChange);
      } else if (typeof reducedMotionQuery.addListener === "function") {
        reducedMotionQuery.addListener(handleReducedMotionChange);
      }
    }

    buildSceneIndex();
    renderScene(false);

    return {
      getState: function () {
        return {
          currentIndex: state.currentIndex,
          totalScenes: scenes.length,
          isPlaying: state.isPlaying,
          hasActiveTimer: state.timerId !== null,
          destroyed: state.destroyed
        };
      },
      getScenes: function () {
        return scenes.slice();
      },
      nextScene: nextScene,
      prevScene: prevScene,
      goToScene: goToScene,
      play: play,
      pause: function () {
        pausePlayback("Story playback paused.");
      },
      togglePlay: togglePlay,
      restart: restart,
      replayCurrentScene: replayCurrentScene,
      setIntervalMs: function (nextMs) {
        if (typeof nextMs === "number" && nextMs >= 1000) {
          intervalMs = nextMs;
          if (state.isPlaying) {
            scheduleNextTick();
          }
        }
      },
      refreshMotionState: updateControlState,
      destroy: destroy
    };
  }

  global.BrainScopeStory = Object.freeze({
    createController: createStoryController,
    TEMPORARY_SHELL_SCENES: TEMPORARY_SHELL_SCENES
  });
})(window);
