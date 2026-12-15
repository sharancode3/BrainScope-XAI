/**
 * BrainScope-XAI — Stage 15 Ensemble Flow (Scene 7) & Visual Final Results
 *
 * Keeps validation (956/960 = 99.58%, repeatedly reused) cleanly separated from
 * previously consulted internal test (951/960 = 99.06%, Wilson 98.23%-99.51%).
 */
(function (global) {
  "use strict";

  var CLASS_ORDER = Object.freeze(["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"]);
  var CLASS_SHORT = Object.freeze(["Mild", "Mod", "Non", "Very Mild"]);

  var ENSEMBLE_EVIDENCE = Object.freeze({
    modelName: "Stage 15 Three-Seed ResNet-18 Ensemble",
    architecture: "torchvision.models.resnet18 (nn.Linear(512, 4), 11,178,564 params/seed)",
    aggregationName: "mean of three softmax probability vectors",
    aggregationFormula: "p_ens(c) = (p_17(c) + p_42(c) + p_2026(c)) / 3; y_pred = argmax_c p_ens(c)",
    seeds: Object.freeze([
      Object.freeze({ seed: 17, label: "Seed 17", bestEpoch: 8, sha256: "acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343" }),
      Object.freeze({ seed: 42, label: "Seed 42", bestEpoch: 7, sha256: "1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f" }),
      Object.freeze({ seed: 2026, label: "Seed 2026", bestEpoch: 8, sha256: "f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d" })
    ]),
    validation: Object.freeze({
      id: "validation",
      heading: "Development / Validation",
      provenanceTag: "Repeatedly reused · Exploratory",
      scopeSummary: "Used for model selection across 80+ development runs.",
      correct: 956,
      total: 960,
      errors: 4,
      balancedAccuracyRaw: 0.9961253997867804,
      macroF1Raw: 0.9969064346481918,
      nllRaw: 0.035788791143964986,
      brierRaw: 0.013674250941953492,
      singleSeedPooledCorrect: 2847,
      singleSeedPooledTotal: 2880,
      singleSeedSdRaw: 0.003755782578608278,
      confusionMatrix: Object.freeze([
        Object.freeze([133, 0, 1, 0]),
        Object.freeze([0, 10, 0, 0]),
        Object.freeze([0, 0, 479, 1]),
        Object.freeze([0, 0, 2, 334])
      ]),
      perClass: Object.freeze([
        Object.freeze({ className: "Mild Demented", tp: 133, predSupport: 133, actualSupport: 134 }),
        Object.freeze({ className: "Moderate Demented", tp: 10, predSupport: 10, actualSupport: 10 }),
        Object.freeze({ className: "Non Demented", tp: 479, predSupport: 482, actualSupport: 480 }),
        Object.freeze({ className: "Very Mild Demented", tp: 334, predSupport: 335, actualSupport: 336 })
      ])
    }),
    internalTest: Object.freeze({
      id: "internalTest",
      heading: "Internal Test (Stage 18)",
      provenanceTag: "Previously consulted · Image-level",
      scopeSummary: "Consulted earlier in Phase 0 & 1; not untouched or external.",
      correct: 951,
      total: 960,
      errors: 9,
      wilsonLowRaw: 0.9822791090735729,
      wilsonHighRaw: 0.995060049124272,
      balancedAccuracyRaw: 0.9906498015873015,
      macroF1Raw: 0.9779729926230977,
      nllRaw: 0.04057400616215214,
      brierRaw: 0.016152921147591485,
      confusionMatrix: Object.freeze([
        Object.freeze([132, 1, 2, 0]),
        Object.freeze([0, 9, 0, 0]),
        Object.freeze([2, 0, 477, 1]),
        Object.freeze([1, 0, 2, 333])
      ]),
      perClass: Object.freeze([
        Object.freeze({ className: "Mild Demented", tp: 132, predSupport: 135, actualSupport: 135 }),
        Object.freeze({ className: "Moderate Demented", tp: 9, predSupport: 10, actualSupport: 9 }),
        Object.freeze({ className: "Non Demented", tp: 477, predSupport: 481, actualSupport: 480 }),
        Object.freeze({ className: "Very Mild Demented", tp: 333, predSupport: 334, actualSupport: 336 })
      ])
    })
  });

  function formatPctFromRatio(n, d) { return ((n / d) * 100).toFixed(2) + "%"; }
  function formatPctFromFloat(v) { return (v * 100).toFixed(2) + "%"; }
  function formatFixed(v, d) { return v.toFixed(d); }
  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  /* Scene 8: Clean Animated 3-Seed Neural Convergence (Zero nested buttons) */
  function buildScene7Visual() {
    return [
      '<div class="wb-board" data-wb="ensemble">',
      '  <svg class="wb-svg-wide" viewBox="0 0 880 262" role="img" aria-label="Animated 3-seed ResNet-18 ensemble averaging p1, p2, p3 into Stage 15 Validation 99.58% and Stage 18 Internal Test 99.06%">',
      '    <path class="wb-flow-line is-blue" d="M 136 122 C 184 122, 194 50, 244 50" fill="none" stroke="#2563EB" stroke-width="2.6"/>',
      '    <path class="wb-flow-line is-blue" d="M 136 122 L 244 122" fill="none" stroke="#2563EB" stroke-width="2.6"/>',
      '    <path class="wb-flow-line is-blue" d="M 136 122 C 184 122, 194 194, 244 194" fill="none" stroke="#2563EB" stroke-width="2.6"/>',
      '    <path class="wb-flow-line is-violet" d="M 436 50 C 474 50, 480 122, 514 122" fill="none" stroke="#7C3AED" stroke-width="2.6"/>',
      '    <path class="wb-flow-line is-violet" d="M 436 122 L 514 122" fill="none" stroke="#7C3AED" stroke-width="2.6"/>',
      '    <path class="wb-flow-line is-violet" d="M 436 194 C 474 194, 480 122, 514 122" fill="none" stroke="#7C3AED" stroke-width="2.6"/>',
      '    <path class="wb-flow-line is-emerald" d="M 624 122 C 655 122, 660 72, 694 72" fill="none" stroke="#2563EB" stroke-width="2.6"/>',
      '    <path class="wb-flow-line is-amber" d="M 624 122 C 655 122, 660 176, 694 176" fill="none" stroke="#D97706" stroke-width="2.6"/>',
      '    <rect x="14" y="76" width="122" height="92" rx="12" fill="var(--bg-surface)" stroke="var(--action-blue)" stroke-width="2"/>',
      '    <text x="75" y="114" text-anchor="middle" font-size="13" font-weight="800" fill="var(--text-primary)">224² × 3</text>',
      '    <text x="75" y="133" text-anchor="middle" font-size="10" fill="var(--text-secondary)">Prepared Raw Slice</text>',
      '    <text x="75" y="150" text-anchor="middle" font-size="9" fill="var(--action-blue)">AdamW Cos Recipe</text>',
      '    <rect x="244" y="20" width="192" height="58" rx="10" fill="var(--bg-surface)" stroke="var(--border-blue)" stroke-width="1.8"/>',
      '    <text x="340" y="43" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--text-primary)">Seed 17 &middot; ep 8 &rarr; 99.27%</text>',
      '    <text x="340" y="61" text-anchor="middle" font-size="10" fill="var(--action-blue)">953/960 (7 err) &middot; p1 softmax</text>',
      '    <rect x="244" y="93" width="192" height="58" rx="10" fill="var(--bg-surface)" stroke="var(--border-blue)" stroke-width="1.8"/>',
      '    <text x="340" y="116" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--text-primary)">Seed 42 &middot; ep 7 &rarr; 98.75%</text>',
      '    <text x="340" y="134" text-anchor="middle" font-size="10" fill="var(--action-blue)">948/960 (12 err) &middot; p2 softmax</text>',
      '    <rect x="244" y="166" width="192" height="58" rx="10" fill="var(--bg-surface)" stroke="var(--border-blue)" stroke-width="1.8"/>',
      '    <text x="340" y="189" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--text-primary)">Seed 2026 &middot; ep 8 &rarr; 98.54%</text>',
      '    <text x="340" y="207" text-anchor="middle" font-size="10" fill="var(--action-blue)">946/960 (14 err) &middot; p3 softmax</text>',
      '    <text x="340" y="246" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--text-muted)">Single-seed Val mean: 98.85% ± 0.38pp (2,847 / 2,880)</text>',
      '    <circle cx="569" cy="122" r="54" fill="var(--surface-purple)" stroke="#7C3AED" stroke-width="2.5"/>',
      '    <text x="569" y="116" text-anchor="middle" font-size="12" font-weight="800" fill="var(--accent-purple)">(p1+p2+p3)/3</text>',
      '    <text x="569" y="134" text-anchor="middle" font-size="9.5" fill="var(--text-secondary)">mean softmax &gt; vote</text>',
      '    <text x="569" y="148" text-anchor="middle" font-size="8.8" fill="var(--text-muted)">argmax · uncalibrated</text>',
      '    <rect x="696" y="28" width="172" height="84" rx="12" fill="var(--surface-blue)" stroke="#2563EB" stroke-width="2"/>',
      '    <text x="782" y="54" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--action-blue)">VALIDATION (REUSED)</text>',
      '    <text x="782" y="80" text-anchor="middle" font-size="22" font-weight="800" fill="var(--text-primary)">99.58%</text>',
      '    <text x="782" y="99" text-anchor="middle" font-size="10.5" fill="var(--text-secondary)">956 / 960 (4 errors)</text>',
      '    <rect x="696" y="134" width="172" height="86" rx="12" fill="var(--surface-amber)" stroke="#D97706" stroke-width="2"/>',
      '    <text x="782" y="158" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--warning-amber)">INTERNAL TEST (STG 18)</text>',
      '    <text x="782" y="185" text-anchor="middle" font-size="22" font-weight="800" fill="var(--text-primary)">99.06%</text>',
      '    <text x="782" y="205" text-anchor="middle" font-size="10.5" fill="var(--text-secondary)">951 / 960 · CI 98.2–99.5%</text>',
      "  </svg>",
      "</div>"
    ].join("");
  }

  var ENSEMBLE_SCENE = Object.freeze({
    id: "stage15-ensemble-aggregation",
    title: "8. Final Stage 15 3-Seed Ensemble: (p₁ + p₂ + p₃) / 3",
    shortText: "Averaging softmax vectors across three Stage 15 ResNet-18 runs achieved 956/960 (99.58%) validation and 951/960 (99.06%) internal test.",
    evidenceRef: "CLM-03, CLM-16 | stage15 report, stage17 freeze, stage18/run_manifest.json",
    descriptiveText: "Animated 3-seed neural ensemble combining ResNet-18 seeds 17, 42, 2026 via mean softmax probabilities.",
    caveat: "Internal test was consulted in Phase 0/1; Moderate test support is 9 slices; scores remain uncalibrated.",
    renderVisual: buildScene7Visual,
    detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Split</th><th>Correct / Total</th><th>Accuracy</th><th>Balanced Acc</th><th>Macro-F1</th></tr></thead><tbody><tr><td>Stage 15 Validation (Reused)</td><td>956 / 960</td><td>99.58%</td><td>99.61%</td><td>99.69%</td></tr><tr><td>Stage 18 Internal Test (Previously Consulted)</td><td>951 / 960</td><td>99.06%</td><td>99.06%</td><td>97.80%</td></tr></tbody></table>'
  });

  function buildRingSvg(pctVal, ringColor) {
    var r = 42;
    var c = 2 * Math.PI * r;
    var off = c * (1 - pctVal);
    return [
      '<svg class="res-ring-svg" viewBox="0 0 104 104" aria-hidden="true">',
      '  <circle class="res-ring-bg" cx="52" cy="52" r="' + r + '"/>',
      '  <circle class="res-ring-val" cx="52" cy="52" r="' + r + '" stroke="' + ringColor + '" stroke-dasharray="' + c.toFixed(1) + '" stroke-dashoffset="' + off.toFixed(1) + '" style="--res-circ:' + c.toFixed(1) + ';--res-offset:' + off.toFixed(1) + '"/>',
      "</svg>"
    ].join("");
  }

  function buildSplitHeroCard(splitData, isInternalTest) {
    var ratio = splitData.correct / splitData.total;
    var accPct = formatPctFromRatio(splitData.correct, splitData.total);
    var balPct = formatPctFromFloat(splitData.balancedAccuracyRaw);
    var f1Pct = formatPctFromFloat(splitData.macroF1Raw);
    var color = isInternalTest ? "#D97706" : "#2563EB";
    var ciText = isInternalTest
      ? "95% Wilson CI: " + formatPctFromFloat(splitData.wilsonLowRaw) + " – " + formatPctFromFloat(splitData.wilsonHighRaw)
      : "Single-seed Val mean: " + formatPctFromRatio(splitData.singleSeedPooledCorrect, splitData.singleSeedPooledTotal) + " (±" + formatFixed(splitData.singleSeedSdRaw * 100, 2) + " pp)";

    return [
      '<article class="card res-visual-card' + (isInternalTest ? " is-test" : " is-val") + '">',
      '  <div class="card-header"><h3>' + escapeHtml(splitData.heading) + '</h3><span class="wb-chip ' + (isInternalTest ? "is-amber" : "is-blue") + '">' + escapeHtml(splitData.provenanceTag) + "</span></div>",
      '  <div class="card-body res-hero-body">',
      '    <div class="res-ring-wrap">' + buildRingSvg(ratio, color) + '<div class="res-ring-center"><strong>' + escapeHtml(accPct) + "</strong><span>" + splitData.correct + "/" + splitData.total + "</span></div></div>",
      '    <div class="res-hero-metrics">',
      '      <div class="res-pill-row"><span class="res-mini-pill">Balanced Acc <strong>' + escapeHtml(balPct) + '</strong></span><span class="res-mini-pill">Macro-F1 <strong>' + escapeHtml(f1Pct) + '</strong></span><span class="res-mini-pill">Errors <strong>' + splitData.errors + "</strong></span></div>",
      '      <div class="res-ci-chip">' + escapeHtml(ciText) + "</div>",
      '      <p class="res-short-scope">' + escapeHtml(splitData.scopeSummary) + "</p>",
      "    </div>",
      "  </div>",
      "</article>"
    ].join("");
  }

  function buildConfusionMatrixBlock(splitData) {
    var cmRows = splitData.confusionMatrix.map(function (row, rIdx) {
      var sum = row.reduce(function (a, b) { return a + b; }, 0) || 1;
      var cells = row.map(function (val, cIdx) {
        var diag = rIdx === cIdx;
        var cls = diag ? "res-cm-diag" : val > 0 ? "res-cm-err" : "res-cm-zero";
        var a = diag ? (0.14 + 0.55 * (val / sum)).toFixed(2) : val > 0 ? "0.24" : "0";
        var st = val > 0 ? ' style="background-color:rgba(' + (diag ? "37,99,235" : "217,119,6") + "," + a + ')"' : "";
        return '<td class="' + cls + '"' + st + ">" + val + "</td>";
      }).join("");
      return "<tr><th>" + escapeHtml(CLASS_SHORT[rIdx]) + "</th>" + cells + "</tr>";
    }).join("");

    var chips = splitData.perClass.map(function (c, i) {
      return '<div class="res-cls-chip"><span>' + escapeHtml(CLASS_SHORT[i]) + " (n=" + c.actualSupport + ")</span><strong>Rec " + c.tp + "/" + c.actualSupport + " · Prec " + c.tp + "/" + c.predSupport + "</strong></div>";
    }).join("");

    return [
      '<article class="card res-cm-card">',
      '  <div class="card-header"><h3>' + escapeHtml(splitData.heading) + ' · Matrix</h3><span class="wb-spec-mono">Rows=Actual · Cols=Pred</span></div>',
      '  <div class="card-body">',
      '    <table class="res-cm-table" aria-label="' + escapeHtml(splitData.heading) + ' confusion matrix"><thead><tr><th>Actual \\ Pred</th><th>Mild</th><th>Mod</th><th>Non</th><th>V.Mild</th></tr></thead><tbody>' + cmRows + "</tbody></table>",
      '    <div class="res-cls-strip">' + chips + "</div>",
      "  </div>",
      "</article>"
    ].join("");
  }

  function renderFinalResults(container, hooks) {
    if (!container) return;
    var testMod = ENSEMBLE_EVIDENCE.internalTest.perClass[1];
    var modRec = testMod.tp + "/" + testMod.actualSupport + " (" + formatPctFromRatio(testMod.tp, testMod.actualSupport) + ")";
    var modPrec = testMod.tp + "/" + testMod.predSupport + " (" + formatPctFromRatio(testMod.tp, testMod.predSupport) + ")";
    var seedRows = ENSEMBLE_EVIDENCE.seeds.map(function (s) {
      return "<tr><td>" + escapeHtml(s.label) + "</td><td>ep " + s.bestEpoch + "</td><td><code>" + escapeHtml(s.sha256.slice(0, 12)) + "...</code></td></tr>";
    }).join("");

    container.innerHTML = [
      '<!-- Visual Recipe Strip: How We Got 99.06% -->',
      '<div class="res-recipe-strip">',
      '  <div class="res-recipe-step"><strong>1. Input</strong><span>Grayscale 224² · Train ±5°</span></div>',
      '  <span class="res-recipe-arrow" aria-hidden="true">&rarr;</span>',
      '  <div class="res-recipe-step"><strong>2. Recipe</strong><span>ResNet-18 · wCE · AdamW Cos</span></div>',
      '  <span class="res-recipe-arrow" aria-hidden="true">&rarr;</span>',
      '  <div class="res-recipe-step"><strong>3. Ensemble</strong><span>Seeds 17, 42, 2026 Mean</span></div>',
      '  <span class="res-recipe-arrow" aria-hidden="true">&rarr;</span>',
      '  <div class="res-recipe-step is-highlight"><strong>4. Outcome</strong><span>99.58% Val | 99.06% Internal Test</span></div>',
      "</div>",

      '<div class="res-twin-grid">',
      buildSplitHeroCard(ENSEMBLE_EVIDENCE.validation, false),
      buildSplitHeroCard(ENSEMBLE_EVIDENCE.internalTest, true),
      "</div>",

      '<div class="res-mod-strip">',
      '  <strong>Scope &amp; Minority Class (n=' + testMod.actualSupport + " Moderate test):</strong>",
      "  <span>Recall " + escapeHtml(modRec) + " · Precision " + escapeHtml(modPrec) + " (±11.1 pp/slice) · No patient IDs · Uncalibrated softmax · Not external/clinical</span>",
      "</div>",

      '<div class="res-twin-grid">',
      buildConfusionMatrixBlock(ENSEMBLE_EVIDENCE.validation),
      buildConfusionMatrixBlock(ENSEMBLE_EVIDENCE.internalTest),
      "</div>",

      '<section class="card res-disclosures-card">',
      '  <div class="card-body">',
      '    <details class="compact-disclosure">',
      "      <summary>Checkpoints, uncalibrated NLL/Brier &amp; Phase 1 history (97.50%)</summary>",
      '      <div class="disclosure-body">',
      '        <p><strong>Formula:</strong> <code>' + escapeHtml(ENSEMBLE_EVIDENCE.aggregationFormula) + "</code> · Class order: <code>[" + escapeHtml(CLASS_ORDER.join(", ")) + "]</code></p>",
      '        <p class="mt-2"><strong>Uncalibrated NLL / Brier:</strong> Val <code>0.0358 / 0.0137</code> · Internal Test <code>0.0406 / 0.0162</code> · Note: Validation results reflect exploratory development reuse.</p>',
      '        <div class="ens-table-scroll mt-2"><table class="hist-detail-table" aria-label="Checkpoint hashes"><thead><tr><th>Seed</th><th>Epoch</th><th>SHA-256 Prefix</th></tr></thead><tbody>' + seedRows + "</tbody></table></div>",
      '        <div class="res-cross-links mt-2">',
      '          <button type="button" class="btn btn-secondary btn-xs" id="btn-res-to-phase1">Phase 1 Staircase (Scene 4 &middot; 97.50% historic)</button>',
      '          <button type="button" class="btn btn-outline btn-xs" id="btn-res-to-ensemble-scene">Ensemble Flow (Scene 8)</button>',
      '          <button type="button" class="btn btn-primary btn-xs" id="btn-res-to-xai">Explainable AI &amp; Stage 08 Sanity</button>',
      "        </div>",
      "      </div>",
      "    </details>",
      "  </div>",
      "</section>"
    ].join("");

    var p1 = container.querySelector("#btn-res-to-phase1");
    if (p1) p1.addEventListener("click", function () { if (hooks && hooks.onGoToStoryScene) hooks.onGoToStoryScene(3); });
    var es = container.querySelector("#btn-res-to-ensemble-scene");
    if (es) es.addEventListener("click", function () { if (hooks && hooks.onGoToStoryScene) hooks.onGoToStoryScene(7); });
    var xi = container.querySelector("#btn-res-to-xai");
    if (xi) xi.addEventListener("click", function () { if (hooks && hooks.onGoToXai) hooks.onGoToXai(); });
  }

  global.BrainScopeEnsembleEvidence = ENSEMBLE_EVIDENCE;
  global.BrainScopeEnsembleScene = ENSEMBLE_SCENE;
  global.BrainScopeFinalResults = Object.freeze({ renderInto: renderFinalResults });
})(window);
