/**
 * BrainScope-XAI — Whiteboard Scenes 5-6 (Vertical Backbone Chart + Instant 6-Gap Grid)
 * Zero nested inner tabs, instant card visibility, minimal concise copy.
 */
(function (global) {
  "use strict";

  var RESEARCH_GAPS = [
    { num: "01", title: "Patient Split", status: "Not Assessable", cls: "is-assess", done: "Fixed 70/15/15 split; 0 byte dupes.", gap: "0 patient IDs; 543 dHash pairs." },
    { num: "02", title: "External Cohort", status: "Not Addressed", cls: "is-unaddressed", done: "Internal test flagged consulted.", gap: "0 external hospital scans." },
    { num: "03", title: "Metric Standards", status: "Partly Addressed", cls: "is-partly", done: "Fixed k/n, Macro-F1 & Bal-Acc.", gap: "No CDR/MMSE or 3D volumes." },
    { num: "04", title: "Prep Confounders", status: "Partly Addressed", cls: "is-partly", done: "PIL 224² parity + 3-seed ablations.", gap: "-1.04pp T2000 GPU variance." },
    { num: "05", title: "50:1 Minority Bias", status: "Partly Addressed", cls: "is-partly", done: "wCE [1.79..24.89]; rejected jitter/ls005.", gap: "Only n=9 Mod test (±11.1pp/slice)." },
    { num: "06", title: "Grad-CAM & Calib", status: "Partly Addressed", cls: "is-partly", done: "Adebayo r=-0.1223 + uncal notice.", gap: "0 ROI masks; uncalibrated." }
  ];

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* Scene 5: Vertical Animated Histogram Comparison (Stages 13-15 vs Paper P07) */
  function buildScene5Visual() {
    var cols = [
      { label: "Swin-Tiny", sub: "Stage 13 · 27.5M", val: "73.23%", h: 120, col: "#DC2626", tag: "Rejected" },
      { label: "EffNet-B0", sub: "Stage 13 · 4.0M", val: "95.17%", h: 162, col: "#64748B", tag: "Rejected" },
      { label: "ResNet-18", sub: "Stage 13 · 11.2M", val: "96.91%", h: 172, col: "#2563EB", tag: "Retained" },
      { label: "Arm B ls005", sub: "Stage 15 Smooth", val: "94.13%", h: 156, col: "#D97706", tag: "Rejected" },
      { label: "AdamW Cos", sub: "Stage 15 · 1-seed", val: "98.85%", h: 184, col: "#059669", tag: "Promoted" }
    ];

    var barsSvg = cols.map(function (c, i) {
      var x = 36 + i * 102;
      var y = 212 - c.h;
      return [
        '<rect class="wb-vcol" x="' + x + '" y="' + y + '" width="62" height="' + c.h + '" rx="6" fill="' + c.col + '" style="--wb-y:' + y + ';--wb-h:' + c.h + '"/>',
        '<text x="' + (x + 31) + '" y="' + (y - 8) + '" text-anchor="middle" font-size="11.5" font-weight="800" fill="' + c.col + '">' + c.val + "</text>",
        '<text x="' + (x + 31) + '" y="229" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text-primary)">' + c.label + "</text>",
        '<text x="' + (x + 31) + '" y="244" text-anchor="middle" font-size="9.5" fill="var(--text-secondary)">' + c.tag + "</text>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board wb-bridge-grid" data-wb="col-race">',
      '  <div class="wb-exp-lane">',
      '    <span class="wb-chip is-project">BrainScope Stages 13–15 (Val n=2,880 · RTX 3050)</span>',
      '    <svg class="wb-svg-wide" viewBox="0 0 560 258" role="img" aria-label="Vertical validation comparison: Swin-Tiny 73.23%, EfficientNet-B0 95.17%, ResNet-18 96.91%, Stage 15 AdamW Cosine 98.85%">',
      '      <line x1="20" y1="212" x2="540" y2="212" stroke="var(--border-dark)" stroke-width="1.5"/>',
      '      <line x1="20" y1="70" x2="540" y2="70" stroke="var(--border-color)" stroke-dasharray="4 4"/>',
      barsSvg,
      "    </svg>",
      '    <div class="wb-callout">Stage 14 bcg06 jitter rejected (Mod F1 -4.76 pp vs. raw ±5° control).</div>',
      "  </div>",
      '  <div class="wb-paper-lane">',
      '    <span class="wb-chip is-paper">Base Paper P07 (Literature Context)</span>',
      '    <div class="wb-paper-title">Salsabila et al. (2025)</div>',
      '    <div class="wb-mini-kvs">',
      "      <div><span>Paper Models</span><strong>EffNet-B3 / V2-B3</strong></div>",
      "      <div><span>Paper Split</span><strong>80 : 10 : 10 (Kaggle)</strong></div>",
      "      <div><span>Table 5</span><strong>V2-B3 98% Orig == CLAHE</strong></div>",
      "      <div><span>Own Runs</span><strong>ResNet-18 + EffNet-B0 + Swin-T</strong></div>",
      "    </div>",
      '    <div class="wb-doi-tag">DOI: 10.1016/j.jcmds.2025.100129</div>',
      '    <div class="wb-callout">MixUp stays unexecuted (0 supporting AD MRI citations).</div>',
      "  </div>",
      "</div>"
    ].join("");
  }

  /* Scene 6: Compact Instant 6-Tile Matrix (No slow opacity delays) */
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

    return '<div class="wb-board" data-wb="gaps"><div class="wb-gap-grid">' + cards + "</div></div>";
  }

  var RESEARCH_SCENES = Object.freeze([
    Object.freeze({
      id: "research-col-race",
      title: "6. Continuation Benchmarks (Stages 13–15) & Paper P07",
      shortText: "ResNet-18 outperformed EfficientNet-B0 and Swin-Tiny; AdamW Cosine reached 98.85% single-seed validation (P07 EffNet-B3 separate).",
      evidenceRef: "CLM-10..15 | Stage 13-15 reports, P07 DOI 10.1016/j.jcmds.2025.100129",
      descriptiveText: "Vertical comparison chart of Stage 13-15 models alongside Base Paper P07 metadata.",
      caveat: "BrainScope ran ResNet-18, EfficientNet-B0 & Swin-Tiny (70:15:15) — never P07's EfficientNet-B3.",
      renderVisual: buildScene5Visual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Model / Arm</th><th>Val Correct / 2,880</th><th>Accuracy</th><th>Decision</th></tr></thead><tbody><tr><td>Stage 13 Swin-Tiny</td><td>2,109</td><td>73.23% ± 10.07pp</td><td>Rejected</td></tr><tr><td>Stage 13 EfficientNet-B0</td><td>2,741</td><td>95.17% ± 1.10pp</td><td>Rejected</td></tr><tr><td>Stage 13 ResNet-18</td><td>2,791</td><td>96.91% ± 1.11pp</td><td>Retained</td></tr><tr><td>Stage 15 Arm A AdamW Cos</td><td>2,847</td><td>98.85% ± 0.38pp</td><td>Promoted</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "research-six-gaps",
      title: "7. Six Methodological Gaps: Addressed vs. Remaining",
      shortText: "Engineering reduced confounders, minority instability, and Grad-CAM hooks; clinical generalization still requires patient-linked external cohorts.",
      evidenceRef: "CLM-18..25 | P01, P07, P12, P13, P19, R17, R18, R20",
      descriptiveText: "Six compact visual cards categorizing literature challenges as Not Assessable, Not Addressed, or Partly Addressed.",
      caveat: "Patient overlap, external cohorts, ROI Dice masks, and calibrated risk thresholds remain unresolved with slice-only data.",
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
