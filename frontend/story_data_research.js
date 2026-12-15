/**
 * BrainScope-XAI — Whiteboard Scenes 6-7 (Scaled Continuation Benchmarks + Honest 6-Gap Matrix)
 * Uses linear Y-axis math (65%–100%) and audited disposition counts.
 */
(function (global) {
  "use strict";

  var RESEARCH_GAPS = [
    { num: "01", title: "Patient Split", status: "Not Resolvable", cls: "is-assess", done: "Fixed 70/15/15 split; 0 exact byte dupes.", gap: "0 patient IDs; 543 coarse dHash groups." },
    { num: "02", title: "External Cohort", status: "Not Addressed", cls: "is-unaddressed", done: "Internal test labeled; sample API Val-only.", gap: "0 external hospital scans exist." },
    { num: "03", title: "Metric Standards", status: "Partly Addressed", cls: "is-partly", done: "Exact k/n, Macro-F1, Bal-Acc & McNemar.", gap: "No CDR/MMSE metadata or 3D volumes." },
    { num: "04", title: "Prep Confounders", status: "Partly Addressed", cls: "is-partly", done: "PIL 224² parity + single-factor ablations.", gap: "-1.04 pp T2000 GPU diff unresolved." },
    { num: "05", title: "50:1 Minority Bias", status: "Partly Addressed", cls: "is-partly", done: "24.89× wCE; rejected jitter & LS=0.05.", gap: "n=9 Moderate test (±11.1 pp per slice)." },
    { num: "06", title: "Grad-CAM & Calib", status: "Partly Addressed", cls: "is-partly", done: "Hook safety + Stage 08 Adebayo + uncal.", gap: "0 ROI masks (Dice); 0 fitted calibrators." }
  ];

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* Scene 6: Strictly Scaled 65%-100% Continuation Benchmarks (Stages 13-15) + Base Paper P07 */
  function buildScene5Visual() {
    var baseY = 212;
    var topY = 44;
    var minPct = 65;
    var spanY = baseY - topY; // 168px for 35% range (65%..100%)

    var cols = [
      { label: "Swin-Tiny", sub: "27.5M Transformer", pct: 73.23, val: "73.23%", col: "#DC2626", tag: "Rejected" },
      { label: "EffNet-B0", sub: "4.0M Depthwise", pct: 95.17, val: "95.17%", col: "#64748B", tag: "Rejected" },
      { label: "ResNet-18", sub: "11.2M CNN", pct: 96.91, val: "96.91%", col: "#2563EB", tag: "Retained" },
      { label: "Label Smooth", sub: "LS 0.05 (F1 80.8)", pct: 94.13, val: "94.13%", col: "#D97706", tag: "Mod Prec 20%" },
      { label: "AdamW + Cos", sub: "Stage 15 Winner", pct: 98.85, val: "98.85%", col: "#059669", tag: "Promoted" }
    ];

    var gridY = [70, 80, 90, 100].map(function (tick) {
      var y = baseY - ((tick - minPct) / (100 - minPct)) * spanY;
      return '<line x1="34" y1="' + y.toFixed(1) + '" x2="546" y2="' + y.toFixed(1) + '" stroke="var(--border-color)" stroke-dasharray="4 4"/>' +
        '<text x="4" y="' + (y + 3).toFixed(1) + '" font-size="9" fill="var(--text-muted)">' + tick + '%</text>';
    }).join("");

    var barsSvg = cols.map(function (c, i) {
      var x = 52 + i * 98;
      var bh = Math.max(8, ((c.pct - minPct) / (100 - minPct)) * spanY);
      var y = baseY - bh;
      return [
        '<rect class="wb-vcol" x="' + x + '" y="' + y.toFixed(1) + '" width="58" height="' + bh.toFixed(1) + '" rx="6" fill="' + c.col + '" style="--wb-y:' + y.toFixed(1) + ';--wb-h:' + bh.toFixed(1) + '"/>',
        '<text x="' + (x + 29) + '" y="' + (y - 7).toFixed(1) + '" text-anchor="middle" font-size="11" font-weight="800" fill="' + c.col + '">' + c.val + "</text>",
        '<text x="' + (x + 29) + '" y="229" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--text-primary)">' + c.label + "</text>",
        '<text x="' + (x + 29) + '" y="244" text-anchor="middle" font-size="9" fill="var(--text-secondary)">' + c.tag + "</text>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board wb-bridge-grid" data-wb="col-race">',
      '  <div class="wb-exp-lane">',
      '    <span class="wb-chip is-project">Stages 13–15 Linear Scale (Val n=2,880 · RTX 3050)</span>',
      '    <svg class="wb-svg-wide" viewBox="0 0 560 258" role="img" aria-label="Proportional validation comparison: Swin-Tiny 73.23%, EffNet-B0 95.17%, ResNet-18 96.91%, Arm B LS 94.13%, Stage 15 AdamW Cosine 98.85%">',
      gridY,
      '      <line x1="34" y1="' + baseY + '" x2="546" y2="' + baseY + '" stroke="var(--border-dark)" stroke-width="1.5"/>',
      barsSvg,
      "    </svg>",
      '    <div class="wb-callout">Label smoothing (0.05) &times; 24.89&times; Moderate weight caused 12–40 false Moderate alerts/seed (Macro-F1 80.80%). Stage 15 constant-LR control scored 96.77%.</div>',
      "  </div>",
      '  <div class="wb-paper-lane">',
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

  /* Scene 7: Six Methodological Gaps with Explicit Disposition Header */
  function buildScene6Visual() {
    var cards = RESEARCH_GAPS.map(function (g) {
      return [
        '<article class="wb-gap-card is-instant ' + g.cls + '">',
        '  <div class="wb-gap-top">',
        '    <span class="wb-gap-num">' + g.num + "</span>",
        '    <span class="wb-status-badge ' + g.cls + '">' + escapeHtml(g.status) + "</span>",
        "  </div>",
        '  <h4 class="wb-gap-title">' + escapeHtml(g.title) + "</h4>",
        '  <div class="wb-gap-line"><span class="wb-gl-k">Done:</span> ' + escapeHtml(g.done) + "</div>",
        '  <div class="wb-gap-line is-open"><span class="wb-gl-k">Gap:</span> ' + escapeHtml(g.gap) + "</div>",
        "</article>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board" data-wb="gaps">',
      '  <div class="wb-gap-summary">',
      '    <span class="wb-chip is-blue">4 / 6 Partly Addressed (Engineering &amp; Metrics)</span>',
      '    <span class="wb-chip is-amber">2 / 6 Blocked on Data (0 Patient IDs · 0 External Hospital Scans)</span>',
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
      title: "7. Six Methodological Gaps: Addressed vs. Remaining",
      shortText: "Engineering resolved resize parity, dangling Grad-CAM hooks, class weights, and reporting standards; clinical generalization still needs external patient cohorts.",
      evidenceRef: "CLM-18..25 | P01, P07, P12, P13, P19, R17, R18, R20",
      descriptiveText: "Six compact audit cards separating engineering mitigations from data-blocked clinical prerequisites.",
      caveat: "Zero patient IDs, zero external scanners, zero expert ROI masks, and zero fitted probability calibrators exist today.",
      renderVisual: buildScene6Visual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Gap</th><th>Status</th><th>Done / Remaining</th></tr></thead><tbody>' +
        RESEARCH_GAPS.map(function (g) {
          return "<tr><td>" + g.num + " " + escapeHtml(g.title) + "</td><td>" + escapeHtml(g.status) + "</td><td>" + escapeHtml(g.done + " / " + g.gap) + "</td></tr>";
        }).join("") +
        "</tbody></table>"
    })
  ]);

  global.BrainScopeResearchScenes = RESEARCH_SCENES;
})(window);
