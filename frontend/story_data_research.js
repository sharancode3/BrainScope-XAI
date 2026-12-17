/**
 * BrainScope-XAI — Whiteboard Scenes 6-7 (Scaled Continuation Benchmarks + Honest 6-Gap Matrix)
 * Uses linear Y-axis math (65%–100%) and audited disposition counts.
 */
(function (global) {
  "use strict";

  var RESEARCH_GAPS = [
    {
      num: "01",
      title: "Pre-Split Leakage Hygiene",
      status: "Solved (2D Scope)",
      cls: "is-scoped",
      paper: "Pre-split aug (R19, P18) & unverified slice splits (P19).",
      solved: "Fixed 70/15/15 split (seed 42) before aug; 0 byte dupes, 543 dHash audit & HTTP 403 test block.",
      scope: "Public 2D JPEGs lack DICOM patient IDs; all metrics stay scoped strictly to 2D slices."
    },
    {
      num: "02",
      title: "Split Isolation & External Pack",
      status: "Solved + OASIS Set",
      cls: "is-solved",
      paper: "Internal sets mislabeled external (P14, P18); only 7/44 external in P19.",
      solved: "Separated Val (99.58%) vs PC-Test (99.06%) per CLAIM 2024 + added 48 OASIS-1 slices (test_2/).",
      scope: "Independent hospital multi-site cohorts remain future clinical scope beyond test_2/."
    },
    {
      num: "03",
      title: "Engineered Metrics & Stats",
      status: "Fully Solved",
      cls: "is-solved",
      paper: "Single-seed cherry-picking, binary-only masks & conflicting totals (P01, P03).",
      solved: "3 fixed seeds (17,42,2026), exact k/n, 4x4 CM, Macro-F1 (97.80%), Bal-Acc (99.06%), Wilson CI & McNemar.",
      scope: "Complete 4-class evaluation standard across Validation and Stage 18 Internal Test."
    },
    {
      num: "04",
      title: "Pipeline Parity & Ablations",
      status: "Fully Solved",
      cls: "is-solved",
      paper: "Bundled multi-step changes (P03, P04) & unverified contrast gains (P07).",
      solved: "Single-factor Stage 3-15 ablations, fixed ±10° leak & cv2→PIL 224² parity (0/960 diff), non-voting HE/CLAHE.",
      scope: "Eliminated CLAHE 2.0==2.5 redundancy and verified train-to-serve transform parity."
    },
    {
      num: "05",
      title: "50:1 Imbalance & Guardrails",
      status: "Solved (Training)",
      cls: "is-solved",
      paper: "50x SMOTE overfitting (P13) & GAN val drops (P12: 88.7%→58.5%).",
      solved: "Train-only 24.89x class weights (0 GAN/SMOTE), recall guardrails & 9/9 Mod test recall (9/10 prec).",
      scope: "Exact n=9 Moderate test denominator kept explicit; synthetic scan generation avoided."
    },
    {
      num: "06",
      title: "Verified XAI & Softmax Safety",
      status: "Solved (XAI & Safety)",
      cls: "is-solved",
      paper: "Qualitative Grad-CAM (1/8 verified in P19), hook leaks & overclaimed confidence.",
      solved: "try/finally hook cleanup on 3 seeds, Stage 08 Adebayo sanity, 5-zone masking (Δ%) & uncalibrated NLL/Brier.",
      scope: "Expert ROI Dice masks and fitted hospital deferral thresholds await clinical data."
    }
  ];

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* Scene 6: Crisp Proportional Linear Scale Columns (Stages 13-15) + Base Paper P07 */
  function buildScene5Visual() {
    var minPct = 65;
    var cols = [
      { label: "Swin-Tiny", sub: "27.5M Transf.", pct: 73.23, val: "73.23%", col: "#DC2626", tag: "Rejected" },
      { label: "EffNet-B0", sub: "4.0M Depth.", pct: 95.17, val: "95.17%", col: "#64748B", tag: "Rejected" },
      { label: "ResNet-18", sub: "11.2M CNN", pct: 96.91, val: "96.91%", col: "#2563EB", tag: "Retained" },
      { label: "Label Smooth", sub: "LS 0.05", pct: 94.13, val: "94.13%", col: "#D97706", tag: "Mod Prec 20%" },
      { label: "AdamW + Cos", sub: "Stage 15", pct: 98.85, val: "98.85%", col: "#059669", tag: "Promoted" }
    ];

    var gridHtml = [70, 80, 90, 100].map(function (tick) {
      var bottomPct = ((tick - minPct) / (100 - minPct)) * 100;
      return '<div class="wb-vchart-line" style="--tick-bottom:' + bottomPct.toFixed(1) + '%"><span>' + tick + '%</span></div>';
    }).join("");

    var barsHtml = cols.map(function (c, i) {
      var barH = Math.max(8, ((c.pct - minPct) / (100 - minPct)) * 100);
      var bDelay = 160 + i * 380;
      return [
        '<div class="wb-vcol-slot wb-seq" style="--wb-delay:' + bDelay + 'ms;--bar-h:' + barH.toFixed(1) + '%">',
        '  <div class="wb-vbar-val" style="color:' + c.col + '">' + c.val + "</div>",
        '  <div class="wb-vbar-fill" style="--bar-h:' + barH.toFixed(1) + '%;--bar-col:' + c.col + ';--wb-delay:' + (bDelay + 80) + 'ms"></div>',
        "</div>"
      ].join("");
    }).join("");

    var labelsHtml = cols.map(function (c) {
      return '<div class="wb-vchart-lbl"><strong>' + c.label + "</strong><span>" + c.tag + "</span></div>";
    }).join("");

    return [
      '<div class="wb-board wb-bridge-grid" data-wb="col-race">',
      '  <div class="wb-exp-lane wb-seq" style="--wb-delay:80ms">',
      '    <span class="wb-chip is-project">Stages 13–15 Linear Scale (Val n=2,880 · RTX 3050)</span>',
      '    <div class="wb-vchart" role="img" aria-label="Proportional validation comparison: Swin-Tiny 73.23%, EffNet-B0 95.17%, ResNet-18 96.91%, Arm B LS 94.13%, Stage 15 AdamW Cosine 98.85%">',
      '      <div class="wb-vchart-plot">',
      '        <div class="wb-vchart-grid">' + gridHtml + "</div>",
      '        <div class="wb-vchart-cols">' + barsHtml + "</div>",
      "      </div>",
      '      <div class="wb-vchart-labels">' + labelsHtml + "</div>",
      "    </div>",
      '    <div class="wb-callout wb-seq" style="--wb-delay:2150ms">Label smoothing (0.05) &times; 24.89&times; Moderate weight caused 12–40 false Moderate alerts/seed (Macro-F1 80.80%). Stage 15 constant-LR control scored 96.77%.</div>',
      "  </div>",
      '  <div class="wb-paper-lane wb-seq" style="--wb-delay:1150ms">',
      '    <span class="wb-chip is-paper">Base Paper P07 (Literature Only)</span>',
      '    <div class="wb-paper-title">Salsabila et al. (2025)</div>',
      '    <div class="wb-mini-kvs">',
      "      <div><span>Paper Models</span><strong>EffNet-B3 / V2-B3</strong></div>",
      "      <div><span>Paper Split</span><strong>80 : 10 : 10 (Kaggle)</strong></div>",
      "      <div><span>Table 5</span><strong>V2-B3 98% Orig == CLAHE</strong></div>",
      "      <div><span>Our Runs</span><strong>ResNet-18 / EffNet-B0 / Swin-T</strong></div>",
      "    </div>",
      '    <div class="wb-doi-tag">DOI: 10.1016/j.jcmds.2025.100129</div>',
      '    <div class="wb-callout">P07 EffNet-B3 was never executed in BrainScope; MixUp excluded (0 supporting papers).</div>',
      "  </div>",
      "</div>"
    ].join("");
  }

  /* Scene 7: Six Literature Gaps Addressed by BrainScope-XAI (Staggered Reveal) */
  function buildScene6Visual() {
    var cards = RESEARCH_GAPS.map(function (g, idx) {
      var cDelay = 120 + idx * 240;
      return [
        '<article class="wb-gap-card wb-seq ' + g.cls + '" style="--wb-delay:' + cDelay + 'ms">',
        '  <div class="wb-gap-top">',
        '    <span class="wb-gap-num">' + g.num + "</span>",
        '    <span class="wb-status-badge ' + g.cls + '">' + escapeHtml(g.status) + "</span>",
        "  </div>",
        '  <h4 class="wb-gap-title">' + escapeHtml(g.title) + "</h4>",
        '  <div class="wb-gap-line"><span class="wb-gl-k">Paper Gap:</span> ' + escapeHtml(g.paper) + "</div>",
        '  <div class="wb-gap-line is-open"><span class="wb-gl-k is-solved-k">We Solved:</span> ' + escapeHtml(g.solved) + "</div>",
        "</article>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board" data-wb="gaps">',
      '  <div class="wb-gap-summary wb-seq" style="--wb-delay:60ms">',
      '    <span class="wb-chip is-project">6 / 6 Literature Methodology Gaps Addressed Across Engineering &amp; XAI</span>',
      '    <span class="wb-chip is-blue">Engineered Metrics: 3-Seed &middot; Macro-F1 &middot; Bal-Acc &middot; 95% Wilson CI &middot; McNemar &middot; NLL/Brier</span>',
      "  </div>",
      '  <div class="wb-gap-grid">' + cards + "</div>",
      "</div>"
    ].join("");
  }

  var RESEARCH_SCENES = Object.freeze([
    Object.freeze({
      id: "research-col-race",
      title: "6. Continuation Benchmarks (Stages 13–15) & Paper P07",
      shortText: "Under matched 8-epoch training on 4,480 slices, ResNet-18 outperformed EfficientNet-B0 and Swin-Tiny; switching to AdamW + Cosine lifted single-seed validation to 98.85%.",
      evidenceRef: "CLM-10..15 | Stage 13-15 reports, P07 DOI 10.1016/j.jcmds.2025.100129",
      descriptiveText: "Proportionally scaled (65%-100%) validation comparison across Stages 13-15 alongside Base Paper P07 metadata.",
      caveat: "BrainScope evaluated ResNet-18, EfficientNet-B0 & Swin-Tiny (70:15:15) — never P07's EfficientNet-B3.",
      renderVisual: buildScene5Visual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Model / Optimization Run</th><th>Val Correct / 2,880</th><th>Accuracy</th><th>Decision</th></tr></thead><tbody><tr><td>Stage 13 Swin-Tiny Transformer</td><td>2,109</td><td>73.23% &plusmn; 10.07pp</td><td>Rejected (Mod 22/30)</td></tr><tr><td>Stage 13 EfficientNet-B0</td><td>2,741</td><td>95.17% &plusmn; 1.10pp</td><td>Rejected</td></tr><tr><td>Stage 13 ResNet-18 Reference</td><td>2,791</td><td>96.91% &plusmn; 1.11pp</td><td>Retained</td></tr><tr><td>Stage 15 Constant-LR Control (Min Loss)</td><td>2,787</td><td>96.77% &plusmn; 1.35pp</td><td>Matched Control</td></tr><tr><td>Stage 15 Label Smoothing (0.05)</td><td>2,711</td><td>94.13% (F1 80.80%)</td><td>Rejected (Mod Prec 20%)</td></tr><tr><td>Stage 15 AdamW + Cosine LR</td><td>2,847</td><td>98.85% &plusmn; 0.38pp</td><td>Promoted to Ensemble</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "research-six-gaps",
      title: "7. Six Literature Gaps Solved in BrainScope-XAI",
      shortText: "How our pipeline resolved pre-split leakage risks, confounder bugs, minority overfitting, inconsistent reporting, split overclaiming, and unverified Grad-CAM hooks.",
      evidenceRef: "CLM-18..25 | P01, P03, P04, P07, P12, P13, P18, P19, R17, R18, R19, R20 + test_2/ANSWER_KEY.csv",
      descriptiveText: "Six compact cards matching each research-paper weakness to the exact engineering, statistical metric, and XAI fix built in BrainScope-XAI.",
      caveat: "Dataset boundary: Public 2D Kaggle JPEGs lack DICOM patient IDs, expert ROI masks, and fitted hospital calibrators; test_2/ provides 48 external OASIS-1 slices for live upload checks.",
      renderVisual: buildScene6Visual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Literature Gap</th><th>Status</th><th>Paper Drawback</th><th>How BrainScope-XAI Solved It</th><th>Dataset / Clinical Scope</th></tr></thead><tbody>' +
        RESEARCH_GAPS.map(function (g) {
          return "<tr><td>" + g.num + " " + escapeHtml(g.title) + "</td><td>" + escapeHtml(g.status) + "</td><td>" + escapeHtml(g.paper) + "</td><td>" + escapeHtml(g.solved) + "</td><td>" + escapeHtml(g.scope) + "</td></tr>";
        }).join("") +
        "</tbody></table>"
    })
  ]);

  global.BrainScopeResearchScenes = RESEARCH_SCENES;
})(window);
