/**
 * BrainScope-XAI — Whiteboard Scenes 1-5:
 *   1. Dataset (6,400 slices) & 70/15/15 Split Stream
 *   2. Preprocessing Deep Dive (Histograms, Pixel Effects & Scores: Raw vs HE vs CLAHE)
 *   3. Augmentation & Class Weighting Deep Dive (0°, ±5°, ±10°, Affine, BCG Jitter)
 *   4. Phase 0 -> Phase 1 Ascent (97.50%) & Separate Phase 2 Check
 *   5. Deep ResNet-18 (2.5D Isometric Tensor Pyramid + Residual Block Anatomy)
 */
(function (global) {
  "use strict";

  function buildIsoSlab(x, y, w, h, d, fillFront, fillTop, fillSide, stroke) {
    var tx = x + d;
    var ty = y - Math.round(d * 0.55);
    return [
      '<polygon points="' + x + "," + y + " " + tx + "," + ty + " " + (tx + w) + "," + ty + " " + (x + w) + "," + y + '" fill="' + fillTop + '" stroke="' + stroke + '" stroke-width="1.2" stroke-linejoin="round"/>',
      '<polygon points="' + (x + w) + "," + y + " " + (tx + w) + "," + ty + " " + (tx + w) + "," + (ty + h) + " " + (x + w) + "," + (y + h) + '" fill="' + fillSide + '" stroke="' + stroke + '" stroke-width="1.2" stroke-linejoin="round"/>',
      '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="2" fill="' + fillFront + '" stroke="' + stroke + '" stroke-width="1.5"/>'
    ].join("");
  }

  /* Scene 1: Dataset Mosaic + Flowing 70/15/15 Split Streams */
  function buildScene1Visual() {
    var groups = [
      { cls: "is-non", count: 50 },
      { cls: "is-vm", count: 35 },
      { cls: "is-mild", count: 14 },
      { cls: "is-mod is-highlighted", count: 1 }
    ];
    var tiles = [];
    groups.forEach(function (g) {
      for (var i = 0; i < g.count; i += 1) {
        tiles.push('<span class="wb-tile ' + g.cls + '"></span>');
      }
    });

    return [
      '<div class="wb-board wb-board-split" data-wb="dataset-split">',
      '  <div class="wb-pane">',
      '    <div class="wb-tile-grid" role="img" aria-label="10 by 10 grid: 50% Non, 35% Very Mild, 14% Mild, 1% Moderate">' + tiles.join("") + "</div>",
      '    <div class="wb-legend">',
      '      <span><i class="wb-dot is-non"></i>Non 3,200 (50%)</span>',
      '      <span><i class="wb-dot is-vm"></i>V.Mild 2,240 (35%)</span>',
      '      <span><i class="wb-dot is-mild"></i>Mild 896 (14%)</span>',
      '      <span><i class="wb-dot is-mod"></i>Mod 64 (1% · 50:1)</span>',
      "    </div>",
      "  </div>",
      '  <div class="wb-pane">',
      '    <svg class="wb-svg-wide" viewBox="0 0 560 250" role="img" aria-label="Stratified 70/15/15 split flow: 4480 train, 960 val, 960 internal test">',
      '      <rect x="8" y="75" width="126" height="96" rx="12" fill="var(--surface-blue)" stroke="var(--action-blue)" stroke-width="2"/>',
      '      <text x="71" y="114" text-anchor="middle" font-size="22" font-weight="800" fill="var(--action-blue)">6,400</text>',
      '      <text x="71" y="135" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text-primary)">128² Gray JPEGs</text>',
      '      <text x="71" y="153" text-anchor="middle" font-size="10" fill="var(--text-secondary)">0 Patient IDs · 543 dHash</text>',
      '      <path class="wb-flow-line is-blue" d="M 134 102 C 185 102, 190 42, 240 42" fill="none" stroke="#2563EB" stroke-width="3"/>',
      '      <path class="wb-flow-line is-violet" d="M 134 123 L 240 123" fill="none" stroke="#7C3AED" stroke-width="3"/>',
      '      <path class="wb-flow-line is-amber" d="M 134 144 C 185 144, 190 204, 240 204" fill="none" stroke="#D97706" stroke-width="3"/>',
      '      <rect x="242" y="14" width="308" height="58" rx="10" fill="var(--bg-surface)" stroke="var(--border-blue)" stroke-width="1.6"/>',
      '      <rect class="wb-grow-rect" x="252" y="48" width="210" height="12" rx="6" fill="#2563EB" style="--wb-rect-w:210px"/>',
      '      <text x="254" y="36" font-size="12.5" font-weight="800" fill="var(--text-primary)">Train · 4,480 (70%) — Mod 45</text>',
      '      <rect x="242" y="94" width="308" height="58" rx="10" fill="var(--bg-surface)" stroke="var(--border-purple)" stroke-width="1.6"/>',
      '      <rect class="wb-grow-rect" x="252" y="128" width="46" height="12" rx="6" fill="#7C3AED" style="--wb-rect-w:46px"/>',
      '      <text x="254" y="116" font-size="12.5" font-weight="800" fill="var(--text-primary)">Val · 960 (15%) — Reused</text>',
      '      <rect x="242" y="174" width="308" height="62" rx="10" fill="var(--surface-amber)" stroke="#F59E0B" stroke-width="1.6"/>',
      '      <rect class="wb-grow-rect" x="252" y="210" width="46" height="12" rx="6" fill="#D97706" style="--wb-rect-w:46px"/>',
      '      <text x="254" y="196" font-size="12.5" font-weight="800" fill="var(--text-primary)">Internal Test · 960 (15%) — Mod 9</text>',
      '      <text x="312" y="220" font-size="10.5" font-weight="700" fill="var(--warning-amber)">Consulted Ph 0/1 (±11.1 pp/slice)</text>',
      "    </svg>",
      "  </div>",
      "</div>"
    ].join("");
  }

  /* Scene 2: Preprocessing Deep Dive — Raw vs Global HE vs CLAHE Histograms & Pixel Grids */
  function buildScene2PreprocVisual() {
    var cols = [
      {
        title: "Raw Grayscale (Winner)",
        badge: "Selected · Clean Tissue Contrast",
        cls: "is-winner",
        val: "96.91%",
        sub: "With ±5° (2,791/2,880 Val) · 95.49% at 0°",
        note: "Keeps natural MRI black background & sharp ventricular tissue contrast.",
        sliceFill: "#475569",
        ventFill: "#1E293B",
        bgNoise: false,
        tileGrid: false,
        histBars: [22, 6, 8, 18, 28, 34, 24, 14, 8, 4]
      },
      {
        title: "Global HE (EqualizeHist)",
        badge: "Harmful · Background Over-Stretch",
        cls: "is-rejected",
        val: "95.21%",
        sub: "Val 2,742/2,880 · Phase 0 dropped to 78.23%",
        note: "Flattens histogram globally — amplifies dark skull/air grain and blurs soft tissue.",
        sliceFill: "#94A3B8",
        ventFill: "#475569",
        bgNoise: true,
        tileGrid: false,
        histBars: [18, 18, 17, 19, 17, 18, 18, 17, 18, 17]
      },
      {
        title: "CLAHE (8×8 Tiles)",
        badge: "Tested · clip 1.5 vs 2.0 == 2.5",
        cls: "is-tested",
        val: "95.69%",
        sub: "clip 1.5 + ±5° (Val 2,756) · 2.0 == 2.5 tied 95.56%",
        note: "Clips local histograms per 8×8 patch, but slight tile edges failed to beat Raw ±5°.",
        sliceFill: "#64748B",
        ventFill: "#263344",
        bgNoise: false,
        tileGrid: true,
        histBars: [20, 11, 14, 22, 24, 24, 21, 16, 11, 7]
      }
    ];

    var cardsHtml = cols.map(function (c, cIdx) {
      var hBars = c.histBars.map(function (bh, i) {
        return '<rect class="wb-hcol" x="' + (12 + i * 16) + '" y="' + (48 - bh) + '" width="12" height="' + bh + '" rx="2" fill="' + (cIdx === 0 ? "#2563EB" : cIdx === 1 ? "#D97706" : "#0D9488") + '"/>';
      }).join("");
      var gridLines = c.tileGrid
        ? '<line x1="25" y1="6" x2="25" y2="64" stroke="#38BDF8" stroke-width="0.7" opacity="0.5"/><line x1="45" y1="6" x2="45" y2="64" stroke="#38BDF8" stroke-width="0.7" opacity="0.5"/><line x1="6" y1="25" x2="64" y2="25" stroke="#38BDF8" stroke-width="0.7" opacity="0.5"/><line x1="6" y1="45" x2="64" y2="45" stroke="#38BDF8" stroke-width="0.7" opacity="0.5"/>'
        : "";
      var noiseDots = c.bgNoise
        ? '<circle cx="14" cy="14" r="1.4" fill="#CBD5E1"/><circle cx="55" cy="18" r="1.6" fill="#CBD5E1"/><circle cx="16" cy="54" r="1.5" fill="#CBD5E1"/><circle cx="56" cy="52" r="1.4" fill="#CBD5E1"/>'
        : "";

      return [
        '<div class="wb-method-card ' + c.cls + '">',
        '  <div class="wb-method-head"><strong>' + c.title + '</strong><span class="wb-chip ' + (cIdx === 0 ? "is-blue" : cIdx === 1 ? "is-amber" : "") + '">' + c.badge + "</span></div>",
        '  <div class="wb-method-viz">',
        '    <svg viewBox="0 0 70 70" class="wb-slice-icon" aria-hidden="true">',
        '      <rect x="3" y="3" width="64" height="64" rx="8" fill="#0F172A" stroke="#334155" stroke-width="1.5"/>',
        noiseDots,
        '      <ellipse cx="35" cy="35" rx="22" ry="25" fill="' + c.sliceFill + '"/>',
        '      <ellipse cx="29" cy="33" rx="4" ry="8" fill="' + c.ventFill + '"/>',
        '      <ellipse cx="41" cy="33" rx="4" ry="8" fill="' + c.ventFill + '"/>',
        gridLines,
        "    </svg>",
        '    <svg viewBox="0 0 180 54" class="wb-hist-svg" aria-hidden="true">',
        '      <line x1="8" y1="48" x2="174" y2="48" stroke="var(--border-dark)" stroke-width="1.2"/>',
        hBars,
        '      <text x="90" y="12" text-anchor="middle" font-size="8.5" font-weight="700" fill="var(--text-muted)">Intensity CDF Histogram</text>',
        "    </svg>",
        "  </div>",
        '  <div class="wb-method-score"><strong>' + c.val + "</strong><span>" + c.sub + "</span></div>",
        '  <p class="wb-method-note">' + c.note + "</p>",
        "</div>"
      ].join("");
    }).join("");

    return '<div class="wb-board" data-wb="preprocessing"><div class="wb-method-grid">' + cardsHtml + "</div></div>";
  }

  /* Scene 3: Augmentation & Minority Class Weighting Showcase */
  function buildScene3AugVisual() {
    var augs = [
      { name: "0° Clean Baseline", val: "95.49%", mod: "30/30 Mod", col: "#64748B", deg: 0, scale: 1, tag: "Baseline" },
      { name: "±5° Rotate (Winner)", val: "96.91%", mod: "30/30 Mod", col: "#2563EB", deg: 5, scale: 1, tag: "Selected (Val Win)", tilt: true },
      { name: "±10° Over-Rotation", val: "96.15%", mod: "29/30 Mod!", col: "#D97706", deg: 12, scale: 1, tag: "Seed 42 Mod Drop" },
      { name: "Affine (±5° + Scale)", val: "94.31%", mod: "Size Warped", col: "#DC2626", deg: -6, scale: 0.82, tag: "Rejected" },
      { name: "±6% BCG Jitter (Stg 14)", val: "97.42% F1", mod: "Mod F1 -4.76pp", col: "#B91C1C", deg: 0, scale: 1, tag: "Rejected (Intensity)" }
    ];

    var cards = augs.map(function (a) {
      var tr = "rotate(" + a.deg + " 35 35) scale(" + a.scale + ")";
      var clsTilt = a.tilt ? ' class="wb-tilt-group"' : "";
      var jitBg = a.name.indexOf("BCG") >= 0 ? "#CBD5E1" : "#64748B";
      return [
        '<div class="wb-aug-card' + (a.tilt ? " is-winner" : "") + '">',
        '  <svg viewBox="0 0 70 70" class="wb-aug-icon" aria-hidden="true">',
        '    <rect x="4" y="4" width="62" height="62" rx="8" fill="#0F172A" stroke="#334155"/>',
        '    <g' + clsTilt + ' transform="' + tr + '">',
        '      <ellipse cx="35" cy="35" rx="20" ry="24" fill="' + jitBg + '" stroke="' + a.col + '" stroke-width="2"/>',
        '      <ellipse cx="29" cy="33" rx="3.5" ry="7" fill="#1E293B"/>',
        '      <ellipse cx="41" cy="33" rx="3.5" ry="7" fill="#1E293B"/>',
        "    </g>",
        "  </svg>",
        '  <div class="wb-aug-title">' + a.name + "</div>",
        '  <div class="wb-aug-val" style="color:' + a.col + '">' + a.val + "</div>",
        '  <div class="wb-aug-mod">' + a.mod + " · " + a.tag + "</div>",
        "</div>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board" data-wb="augmentation">',
      '  <div class="wb-aug-grid">' + cards + "</div>",
      '  <div class="wb-weight-bar">',
      '    <span class="wb-chip is-blue">Train-Only Inverse Class Weights</span>',
      '    <span><code>wCE = [Mild: 1.79, Moderate: 24.89×, Non: 0.50, Very Mild: 0.71]</code> — kept <strong>30/30 Moderate recall</strong> (unweighted CE dropped to 27/30).</span>',
      "  </div>",
      "</div>"
    ].join("");
  }

  /* Scene 4: Phase 0 -> Phase 1 Seven-Stage Staircase (Reaching 97.50%) */
  function buildScene4Phase1Visual() {
    var pts = [
      { x: 90, y: 176, label: "Phase 0", sub: "94.38% (Rot10)", col: "#64748B", split: "PC-Test" },
      { x: 230, y: 152, label: "Ph1 · S2 Clean", sub: "95.49% No-Aug", col: "#3B82F6", split: "Val 3-seed" },
      { x: 380, y: 146, label: "Ph1 · S3 CLAHE", sub: "95.66% CLAHE 1.5", col: "#0D9488", split: "Val 3-seed" },
      { x: 530, y: 112, label: "Ph1 · S4 Winner", sub: "96.91% Raw ±5°", col: "#2563EB", split: "Val 3-seed" },
      { x: 690, y: 84, label: "Ph1 · S6/7 Seed 17", sub: "97.50% (936/960)", col: "#059669", split: "Single Historic" }
    ];

    var polyPoints = pts.map(function (p) { return p.x + "," + p.y; }).join(" ");
    var nodesSvg = pts.map(function (p, i) {
      return [
        '<line x1="' + p.x + '" y1="220" x2="' + p.x + '" y2="' + p.y + '" stroke="' + p.col + '" stroke-width="2" stroke-dasharray="3 3" opacity="0.6"/>',
        '<circle class="wb-plot-dot" cx="' + p.x + '" cy="' + p.y + '" r="' + (i === 4 ? "10" : "7.5") + '" fill="' + p.col + '" stroke="#FFFFFF" stroke-width="2.5"/>',
        '<text x="' + p.x + '" y="' + (p.y - 28) + '" text-anchor="middle" font-size="11.5" font-weight="800" fill="var(--text-primary)">' + p.label + "</text>",
        '<text x="' + p.x + '" y="' + (p.y - 14) + '" text-anchor="middle" font-size="10.5" font-weight="700" fill="' + p.col + '">' + p.sub + "</text>",
        '<text x="' + p.x + '" y="238" text-anchor="middle" font-size="10" fill="var(--text-secondary)">' + p.split + "</text>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board" data-wb="phase1-staircase">',
      '  <svg class="wb-svg-wide" viewBox="0 0 820 290" role="img" aria-label="Phase 0 94.38% through Phase 1 7-stage ablations reaching Seed 17 historical 97.50%">',
      '    <line x1="50" y1="220" x2="770" y2="220" stroke="var(--border-dark)" stroke-width="1.5"/>',
      '    <line x1="50" y1="84" x2="770" y2="84" stroke="var(--border-color)" stroke-dasharray="4 4"/>',
      '    <line x1="50" y1="152" x2="770" y2="152" stroke="var(--border-color)" stroke-dasharray="4 4"/>',
      '    <text x="16" y="88" font-size="10" fill="var(--text-muted)">97.5%</text>',
      '    <text x="16" y="156" font-size="10" fill="var(--text-muted)">95.5%</text>',
      '    <text x="16" y="222" font-size="10" fill="var(--text-muted)">90%</text>',
      '    <polyline class="wb-draw-line" points="' + polyPoints + '" fill="none" stroke="#2563EB" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>',
      nodesSvg,
      '    <rect x="26" y="252" width="346" height="28" rx="6" fill="var(--bg-surface)" stroke="var(--border-color)"/>',
      '    <text x="199" y="270" text-anchor="middle" font-size="10" fill="var(--text-secondary)">Single-seed 97.50% historic (3-seed PC-Test mean 96.56%)</text>',
      '    <rect x="392" y="252" width="392" height="28" rx="6" fill="var(--surface-purple)" stroke="var(--border-purple)"/>',
      '    <text x="588" y="270" text-anchor="middle" font-size="10" font-weight="700" fill="var(--accent-purple)">Phase 2 (T2000): ResNet-18 95.87% · 0 ViT / 0 CBAM</text>',
      "  </svg>",
      "</div>"
    ].join("");
  }

  /* Scene 5: Detailed Deep ResNet-18 (2.5D Tensor Pyramid + Inside Residual Block) */
  function buildScene5ResNetVisual() {
    var slabs = [
      buildIsoSlab(26, 98, 12, 74, 22, "#CBD5E1", "#E2E8F0", "#94A3B8", "#475569") +
        '<text x="42" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">128²×1</text><text x="42" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Raw</text>',
      buildIsoSlab(100, 84, 20, 90, 26, "#93C5FD", "#DBEAFE", "#60A5FA", "#1D4ED8") +
        '<text x="122" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">224²×3</text><text x="122" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">RGB Copy</text>',
      buildIsoSlab(194, 94, 28, 76, 20, "#60A5FA", "#BFDBFE", "#3B82F6", "#1D4ED8") +
        '<text x="218" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">112²×64</text><text x="218" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Conv1 7×7</text>',
      buildIsoSlab(294, 102, 32, 64, 18, "#38BDF8", "#BAE6FD", "#0284C7", "#0369A1") +
        '<text x="318" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">56²×64</text><text x="318" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Layer 1</text>',
      buildIsoSlab(394, 112, 40, 50, 15, "#2DD4BF", "#99F6E4", "#0D9488", "#0F766E") +
        '<text x="420" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">28²×128</text><text x="420" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Layer 2</text>',
      buildIsoSlab(496, 120, 48, 38, 12, "#A78BFA", "#DDD6FE", "#7C3AED", "#5B21B6") +
        '<text x="526" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">14²×256</text><text x="526" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Layer 3</text>',
      buildIsoSlab(602, 126, 58, 28, 10, "#10B981", "#A7F3D0", "#059669", "#047857") +
        '<text x="636" y="190" text-anchor="middle" font-size="10" font-weight="800" fill="#047857">7×7×512</text><text x="636" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Layer 4 [-1]</text>'
    ].join("");

    return [
      '<div class="wb-board" data-wb="resnet-3d-detail">',
      '  <svg class="wb-svg-wide" viewBox="0 0 900 288" role="img" aria-label="2.5D isometric ResNet-18 tensor stack plus internal Residual Block F(x)+x anatomy and Grad-CAM tap">',
      '    <line class="wb-flow-line is-blue" x1="50" y1="142" x2="770" y2="142" stroke="#2563EB" stroke-width="2.5"/>',
      '    <path class="wb-flow-line is-violet" d="M 318 94 Q 368 48 420 104" fill="none" stroke="#7C3AED" stroke-width="2"/>',
      '    <path class="wb-flow-line is-violet" d="M 420 104 Q 472 48 526 112" fill="none" stroke="#7C3AED" stroke-width="2"/>',
      '    <path class="wb-flow-line is-violet" d="M 526 112 Q 582 54 636 118" fill="none" stroke="#7C3AED" stroke-width="2"/>',
      '    <text x="375" y="46" text-anchor="middle" font-size="10.5" font-weight="800" fill="var(--accent-purple)">2 BasicBlocks per Stage · Identity Shortcuts F(x) + x</text>',
      slabs,
      '    <path class="wb-flow-line is-amber" d="M 636 116 L 636 42" fill="none" stroke="#D97706" stroke-width="2.4"/>',
      '    <rect x="572" y="10" width="130" height="32" rx="8" fill="var(--surface-amber)" stroke="#F59E0B" stroke-width="1.5"/>',
      '    <text x="637" y="30" text-anchor="middle" font-size="10.5" font-weight="800" fill="#B45309">Grad-CAM (7×7×512)</text>',
      '    <rect x="712" y="114" width="44" height="54" rx="8" fill="var(--bg-surface)" stroke="var(--action-blue)" stroke-width="1.8"/>',
      '    <text x="734" y="138" text-anchor="middle" font-size="10" font-weight="800" fill="var(--text-primary)">GAP</text>',
      '    <text x="734" y="152" text-anchor="middle" font-size="9" fill="var(--text-secondary)">512-d</text>',
      '    <line class="wb-flow-line is-emerald" x1="756" y1="142" x2="796" y2="142" stroke="#059669" stroke-width="2.2"/>',
      '    <rect x="798" y="84" width="88" height="118" rx="10" fill="var(--surface-emerald)" stroke="#059669" stroke-width="1.8"/>',
      '    <text x="842" y="104" text-anchor="middle" font-size="10" font-weight="800" fill="#047857">FC (512→4)</text>',
      '    <text x="842" y="124" text-anchor="middle" font-size="9.5" fill="var(--text-primary)">0 · Mild</text>',
      '    <text x="842" y="142" text-anchor="middle" font-size="9.5" fill="var(--text-primary)">1 · Moderate</text>',
      '    <text x="842" y="160" text-anchor="middle" font-size="9.5" fill="var(--text-primary)">2 · Non</text>',
      '    <text x="842" y="178" text-anchor="middle" font-size="9.5" fill="var(--text-primary)">3 · Very Mild</text>',
      '    <!-- Bottom Inset: Inside One ResNet-18 BasicBlock -->',
      '    <rect x="26" y="218" width="860" height="62" rx="10" fill="var(--bg-surface)" stroke="var(--border-dark)" stroke-width="1.4"/>',
      '    <text x="42" y="242" font-size="10.5" font-weight="800" fill="var(--action-blue)">Inside Each Residual Block:</text>',
      '    <rect x="205" y="236" width="80" height="28" rx="6" fill="var(--surface-blue)" stroke="var(--border-blue)"/>',
      '    <text x="245" y="254" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">Input x</text>',
      '    <line x1="285" y1="250" x2="316" y2="250" stroke="var(--action-blue)" stroke-width="2"/>',
      '    <rect x="316" y="236" width="128" height="28" rx="6" fill="var(--bg-surface-subtle)" stroke="var(--border-dark)"/>',
      '    <text x="380" y="254" text-anchor="middle" font-size="9.5" font-weight="700" fill="var(--text-primary)">Conv 3×3 → BN → ReLU</text>',
      '    <line x1="444" y1="250" x2="470" y2="250" stroke="var(--action-blue)" stroke-width="2"/>',
      '    <rect x="470" y="236" width="114" height="28" rx="6" fill="var(--bg-surface-subtle)" stroke="var(--border-dark)"/>',
      '    <text x="527" y="254" text-anchor="middle" font-size="9.5" font-weight="700" fill="var(--text-primary)">Conv 3×3 → BN</text>',
      '    <line x1="584" y1="250" x2="622" y2="250" stroke="var(--action-blue)" stroke-width="2"/>',
      '    <circle cx="634" cy="250" r="12" fill="var(--surface-purple)" stroke="var(--accent-purple)" stroke-width="2"/>',
      '    <text x="634" y="254" text-anchor="middle" font-size="13" font-weight="800" fill="var(--accent-purple)">+</text>',
      '    <path class="wb-flow-line is-violet" d="M 245 236 L 245 225 L 634 225 L 634 238" fill="none" stroke="#7C3AED" stroke-width="2"/>',
      '    <line x1="646" y1="250" x2="676" y2="250" stroke="#059669" stroke-width="2"/>',
      '    <rect x="676" y="236" width="190" height="28" rx="6" fill="var(--surface-emerald)" stroke="#059669"/>',
      '    <text x="771" y="254" text-anchor="middle" font-size="9.5" font-weight="700" fill="#047857">ReLU(F(x)+x) · 11.18M Params</text>',
      "  </svg>",
      "</div>"
    ].join("");
  }

  var HISTORY_SCENES = Object.freeze([
    Object.freeze({
      id: "hist-dataset-split",
      title: "1. Dataset (6,400 Slices) & 70 / 15 / 15 Split",
      shortText: "6,400 axial 128×128 grayscale JPEGs (50:1 imbalance) partitioned once by slice path — 0 patient IDs.",
      evidenceRef: "CLM-01..04 | Dataset/splits/splits.csv (d11d3a62...), data_audit_report.md",
      descriptiveText: "100-tile class imbalance mosaic paired with 70/15/15 split flow.",
      caveat: "Internal Test (960 slices, 9 Moderate) was consulted in Phase 0/1 and has no patient IDs.",
      renderVisual: buildScene1Visual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Split</th><th>Mild</th><th>Mod</th><th>Non</th><th>V.Mild</th><th>Total</th></tr></thead><tbody><tr><td>Train (70%)</td><td>627</td><td>45</td><td>2,240</td><td>1,568</td><td>4,480</td></tr><tr><td>Val (15% reused)</td><td>134</td><td>10</td><td>480</td><td>336</td><td>960</td></tr><tr><td>PC-Test (15%)</td><td>135</td><td>9</td><td>480</td><td>336</td><td>960</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "hist-preprocessing",
      title: "2. Preprocessing Deep Dive: Raw Grayscale vs. HE vs. CLAHE",
      shortText: "Raw grayscale beat global HE (background grain amplification) and tiled CLAHE across 3-seed validation.",
      evidenceRef: "CLM-06 | preprocessing_ablation_report.md, check_clahe_distinctness.py, results/experiments/",
      descriptiveText: "Side-by-side schematic slice intensity, histogram CDFs, and validation accuracy across Raw, HE, and CLAHE.",
      caveat: "CLAHE 2.0 and 2.5 produced identical pixels (95.56%); neither outperformed clean Raw + ±5° rotation (96.91%).",
      renderVisual: buildScene2PreprocVisual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Preprocessing</th><th>Aug</th><th>Val Correct / 2,880</th><th>Accuracy</th></tr></thead><tbody><tr><td>Raw Grayscale</td><td>0°</td><td>2,750</td><td>95.49%</td></tr><tr><td>Global HE</td><td>0°</td><td>2,742</td><td>95.21% (Ph0 78.23%)</td></tr><tr><td>CLAHE 1.5</td><td>0° / ±5°</td><td>2,755 / 2,756</td><td>95.66% / 95.69%</td></tr><tr><td>CLAHE 2.0 == 2.5</td><td>0°</td><td>2,752</td><td>95.56% (identical pixels)</td></tr><tr><td>Raw Grayscale (Winner)</td><td>±5°</td><td>2,791</td><td>96.91%</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "hist-augmentation",
      title: "3. Augmentation & Class Weighting: Why Only ±5° Won",
      shortText: "Train-only ±5° rotation + inverse class weights protected Moderate slices (30/30), while ±10°, affine, and intensity jitter failed.",
      evidenceRef: "CLM-06, CLM-10 | augmentation_ablation_report.md, imbalance_stability_report.md, stage14_aug_benchmark.py",
      descriptiveText: "Visual geometric transforms and recall impact across 0°, ±5°, ±10°, Affine, and ±6% BCG jitter plus class weights.",
      caveat: "Stage 5 imbalance tested on CLAHE 1.5 + ±5° proved unweighted CE missed Moderate slices (27/30 vs 30/30 wCE).",
      renderVisual: buildScene3AugVisual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Augmentation / Imbalance</th><th>Val / 2,880</th><th>Mod Recall</th><th>Decision</th></tr></thead><tbody><tr><td>Raw + 0° (Clean)</td><td>95.49%</td><td>30 / 30</td><td>Baseline</td></tr><tr><td>Raw + ±5° (Train Only)</td><td>96.91%</td><td>30 / 30</td><td>Winner</td></tr><tr><td>Raw + ±10°</td><td>96.15%</td><td>29 / 30 (S42 9/10)</td><td>High variance</td></tr><tr><td>Raw + Affine (±5°, scale)</td><td>94.31%</td><td>30 / 30</td><td>Degraded Acc</td></tr><tr><td>Stage 14 ±6% BCG Jitter</td><td>97.05% Acc / 97.42% F1</td><td>Mod F1 -4.76pp</td><td>Rejected</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "hist-phase1-staircase",
      title: "4. Phase 0 → Phase 1 Seven Stages (Reaching 97.50%)",
      shortText: "Controlled ablations resolved Phase 0 confounders and produced the historic single-seed 97.50% checkpoint.",
      evidenceRef: "CLM-04..08 | experiment_ledger.csv, final_test_aggregates.csv, origin/phase2 @ 214e0a1",
      descriptiveText: "Animated staircase chart from Phase 0 baseline through Phase 1 to Seed 17 97.50% historic accuracy.",
      caveat: "Phase 1 97.50% is single-seed history; Phase 2 branch tested ResNet-18 on Quadro T2000 with 0 ViT/CBAM.",
      renderVisual: buildScene4Phase1Visual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Milestone</th><th>Split</th><th>Correct / Total</th><th>Acc</th></tr></thead><tbody><tr><td>Phase 0 Baseline (Rot10)</td><td>PC-Test</td><td>906 / 960</td><td>94.38%</td></tr><tr><td>Phase 1 Seed 17 Historic</td><td>Val &amp; PC-Test</td><td>936 / 960</td><td>97.50%</td></tr><tr><td>Phase 1 Raw ±5° (3-seed mean)</td><td>Val / PC-Test</td><td>2,791 / 2,880 · 2,781 / 2,880</td><td>96.91% / 96.56%</td></tr><tr><td>Phase 2 Quadro Control</td><td>Val (3-seed)</td><td>2,761 / 2,880</td><td>95.87%</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "mech-resnet-3d",
      title: "5. Deep ResNet-18 Architecture & Residual Block Anatomy",
      shortText: "11.18M-parameter ResNet-18 downsamples 224²×3 tensors through four residual stages to 7×7×512 (Layer4 Grad-CAM).",
      evidenceRef: "CLM-17, CLM-28 | src/models/resnet.py, src/inference/input_pipeline.py, src/explainability/gradcam.py",
      descriptiveText: "2.5D isometric tensor stack paired with internal Residual Block Conv3x3-BN-ReLU+Skip diagram.",
      caveat: "Channel copy R=G=B and bilinear resize to 224×224 adapt image representation without adding MRI anatomy.",
      renderVisual: buildScene5ResNetVisual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Layer</th><th>Shape</th><th>Role</th></tr></thead><tbody><tr><td>Input Transform</td><td>[1, 3, 224, 224]</td><td>Gray decode -> 3x copy -> PIL Resize -> ImageNet norm</td></tr><tr><td>Conv1 + L1–L3</td><td>112²×64 → 14²×256</td><td>Residual BasicBlocks F(x) + x</td></tr><tr><td>Layer4[-1] → FC</td><td>7×7×512 → 512 → 4</td><td>Grad-CAM target layer + Linear(512,4) uncalibrated logits</td></tr></tbody></table>'
    })
  ]);

  global.BrainScopeHistoryScenes = HISTORY_SCENES;
})(window);
