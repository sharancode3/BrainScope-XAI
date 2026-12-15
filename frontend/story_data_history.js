/**
 * BrainScope-XAI — Whiteboard Scenes 1-5 (Upgraded Visuals & Audited Metrics):
 *   1. Dataset (6,400 slices) & 70/15/15 Split Stream + Per-Class Breakdown
 *   2. Preprocessing Deep Dive (Controlled 0° vs ±5°, Intensity LUTs & Pixel Effects)
 *   3. Augmentation & Class Weighting Deep Dive (All Accuracy + Guardrail Outcomes)
 *   4. Phase 0 -> All 7 Phase 1 Stages (97.50%) + Isolated Phase 2 T2000 Track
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

  /* Scene 1: Dataset Mosaic + Detailed 70/15/15 Split Flows */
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
      '      <span><i class="wb-dot is-mod"></i>Mod 64 (1% &middot; 50:1)</span>',
      "    </div>",
      "  </div>",
      '  <div class="wb-pane">',
      '    <svg class="wb-svg-wide" viewBox="0 0 600 272" role="img" aria-label="Stratified 70/15/15 split flow: 4480 train, 960 val, 960 internal test with per-class counts">',
      '      <rect x="6" y="78" width="128" height="112" rx="12" fill="var(--surface-blue)" stroke="var(--action-blue)" stroke-width="2"/>',
      '      <text x="70" y="112" text-anchor="middle" font-size="22" font-weight="800" fill="var(--action-blue)">6,400</text>',
      '      <text x="70" y="132" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text-primary)">128&sup2; Gray JPEGs</text>',
      '      <text x="70" y="149" text-anchor="middle" font-size="9.8" fill="var(--text-secondary)">0 Patient IDs</text>',
      '      <text x="70" y="164" text-anchor="middle" font-size="9.8" fill="var(--text-secondary)">543 dHash Pairs</text>',
      '      <path class="wb-flow-line is-blue" d="M 134 106 C 184 106, 190 44, 238 44" fill="none" stroke="#2563EB" stroke-width="3"/>',
      '      <path class="wb-flow-line is-violet" d="M 134 134 L 238 134" fill="none" stroke="#7C3AED" stroke-width="3"/>',
      '      <path class="wb-flow-line is-amber" d="M 134 162 C 184 162, 190 226, 238 226" fill="none" stroke="#D97706" stroke-width="3"/>',
      '      <rect x="240" y="8" width="352" height="74" rx="10" fill="var(--bg-surface)" stroke="var(--border-blue)" stroke-width="1.6"/>',
      '      <text x="254" y="28" font-size="12" font-weight="800" fill="var(--text-primary)">Train &middot; 4,480 (70%)</text>',
      '      <text x="254" y="45" font-size="10" font-weight="700" fill="var(--action-blue)">Mild 627 &middot; Mod 45 &middot; Non 2,240 &middot; Very Mild 1,568</text>',
      '      <rect class="wb-grow-rect" x="254" y="56" width="224" height="9" rx="4.5" fill="#2563EB" style="--wb-rect-w:224px"/>',
      '      <text x="488" y="64" font-size="9.2" fill="var(--text-muted)">&plusmn;5&deg; Aug</text>',
      '      <rect x="240" y="96" width="352" height="74" rx="10" fill="var(--bg-surface)" stroke="var(--border-purple)" stroke-width="1.6"/>',
      '      <text x="254" y="116" font-size="12" font-weight="800" fill="var(--text-primary)">Validation &middot; 960 (15%)</text>',
      '      <text x="254" y="133" font-size="10" font-weight="700" fill="var(--accent-purple)">Mild 134 &middot; Mod 10 &middot; Non 480 &middot; Very Mild 336</text>',
      '      <rect class="wb-grow-rect" x="254" y="144" width="48" height="9" rx="4.5" fill="#7C3AED" style="--wb-rect-w:48px"/>',
      '      <text x="312" y="152" font-size="9.2" fill="var(--text-muted)">Reused across 80+ development runs</text>',
      '      <rect x="240" y="184" width="352" height="78" rx="10" fill="var(--surface-amber)" stroke="#F59E0B" stroke-width="1.6"/>',
      '      <text x="254" y="204" font-size="12" font-weight="800" fill="var(--text-primary)">Internal Test &middot; 960 (15%)</text>',
      '      <text x="254" y="221" font-size="10" font-weight="700" fill="var(--warning-amber)">Mild 135 &middot; Mod 9 &middot; Non 480 &middot; Very Mild 336</text>',
      '      <rect class="wb-grow-rect" x="254" y="233" width="48" height="9" rx="4.5" fill="#D97706" style="--wb-rect-w:48px"/>',
      '      <text x="312" y="241" font-size="9.5" font-weight="700" fill="var(--warning-amber)">Consulted Ph 0/1 &middot; 1 Mod slice = &plusmn;11.1 pp</text>',
      "    </svg>",
      "  </div>",
      "</div>"
    ].join("");
  }

  /* Scene 2: Preprocessing Deep Dive — Clean Controlled 0° vs Combined ±5° Outcomes + LUT Curve */
  function buildScene2PreprocVisual() {
    var cols = [
      {
        title: "Raw Grayscale (Winner)",
        badge: "Selected · Clean Tissue",
        cls: "is-winner",
        val: "95.49% (0°)",
        sub: "With ±5°: 96.91% (2,791/2,880 Val · Rank 1)",
        note: "Identity tone curve preserves dark background & ventricle edges without amplifying noise.",
        sliceFill: "#475569",
        ventFill: "#1E293B",
        bgNoise: false,
        tileGrid: false,
        lutPts: "12,48 166,12",
        histBars: [22, 6, 8, 18, 28, 34, 24, 14, 8, 4]
      },
      {
        title: "Global HE (EqualizeHist)",
        badge: "Eliminated · Noise Stretch",
        cls: "is-rejected",
        val: "95.21% (0°)",
        sub: "Phase 0 Test: 78.23% (751/960) — Severe Drop",
        note: "Steep early CDF maps near-black background specks into bright gray textures around skull.",
        sliceFill: "#94A3B8",
        ventFill: "#475569",
        bgNoise: true,
        tileGrid: false,
        lutPts: "12,48 28,16 58,13 115,12 166,12",
        histBars: [18, 18, 17, 19, 17, 18, 18, 17, 18, 17]
      },
      {
        title: "CLAHE (8×8 Tiles)",
        badge: "Tested · 2.0 == 2.5 Bytes",
        cls: "is-tested",
        val: "95.66% (0°)",
        sub: "clip 1.5 + ±5°: 95.69% (2.0==2.5 tied 95.56%)",
        note: "Clips local histograms inside 8×8 patches; failed to beat Raw when ±5° was added (-1.22 pp).",
        sliceFill: "#64748B",
        ventFill: "#263344",
        bgNoise: false,
        tileGrid: true,
        lutPts: "12,48 40,30 85,22 130,15 166,12",
        histBars: [20, 11, 14, 22, 24, 24, 21, 16, 11, 7]
      }
    ];

    var cardsHtml = cols.map(function (c, cIdx) {
      var colHex = cIdx === 0 ? "#2563EB" : cIdx === 1 ? "#D97706" : "#0D9488";
      var hBars = c.histBars.map(function (bh, i) {
        return '<rect class="wb-hcol" x="' + (12 + i * 16) + '" y="' + (48 - bh) + '" width="12" height="' + bh + '" rx="2" fill="' + colHex + '" opacity="0.72"/>';
      }).join("");
      var gridLines = c.tileGrid
        ? '<line x1="25" y1="6" x2="25" y2="64" stroke="#38BDF8" stroke-width="0.8" opacity="0.55"/><line x1="45" y1="6" x2="45" y2="64" stroke="#38BDF8" stroke-width="0.8" opacity="0.55"/><line x1="6" y1="25" x2="64" y2="25" stroke="#38BDF8" stroke-width="0.8" opacity="0.55"/><line x1="6" y1="45" x2="64" y2="45" stroke="#38BDF8" stroke-width="0.8" opacity="0.55"/>'
        : "";
      var noiseDots = c.bgNoise
        ? '<circle cx="14" cy="14" r="1.7" fill="#E2E8F0"/><circle cx="55" cy="18" r="1.8" fill="#E2E8F0"/><circle cx="16" cy="54" r="1.6" fill="#E2E8F0"/><circle cx="56" cy="52" r="1.6" fill="#E2E8F0"/><circle cx="12" cy="36" r="1.2" fill="#CBD5E1"/><circle cx="58" cy="34" r="1.2" fill="#CBD5E1"/>'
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
        '    <svg viewBox="0 0 180 56" class="wb-hist-svg" aria-hidden="true">',
        '      <line x1="8" y1="48" x2="174" y2="48" stroke="var(--border-dark)" stroke-width="1.2"/>',
        hBars,
        '      <polyline points="' + c.lutPts + '" fill="none" stroke="var(--text-primary)" stroke-width="1.8" stroke-dasharray="3 2"/>',
        '      <text x="90" y="10" text-anchor="middle" font-size="8.2" font-weight="700" fill="var(--text-muted)">Pixel Histogram + Dashed Tone Curve</text>',
        "    </svg>",
        "  </div>",
        '  <div class="wb-method-score"><strong>' + c.val + "</strong><span>" + c.sub + "</span></div>",
        '  <p class="wb-method-note">' + c.note + "</p>",
        "</div>"
      ].join("");
    }).join("");

    return '<div class="wb-board" data-wb="preprocessing"><div class="wb-method-grid">' + cardsHtml + "</div></div>";
  }

  /* Scene 3: Augmentation & Class Weighting — Uniform Accuracy + Guardrails */
  function buildScene3AugVisual() {
    var augs = [
      { name: "0° Clean Baseline", val: "95.49% Acc", mod: "30/30 Mod", col: "#64748B", deg: 0, scale: 1, tag: "Control (0 Aug)" },
      { name: "±5° Rotate (Winner)", val: "96.91% Acc", mod: "30/30 Mod", col: "#2563EB", deg: 5, scale: 1, tag: "Selected (97.66% F1)", tilt: true },
      { name: "±10° Over-Rotation", val: "96.15% Acc", mod: "29/30 Mod!", col: "#D97706", deg: 12, scale: 1, tag: "Seed 42 Mod Drop" },
      { name: "Affine (±5° + Scale)", val: "94.31% Acc", mod: "30/30 Mod", col: "#DC2626", deg: -6, scale: 0.82, tag: "Geometry Distorted" },
      { name: "Intensity Jitter (±6%)", val: "97.05% Acc", mod: "Mod F1 -4.76pp", col: "#B91C1C", deg: 0, scale: 1, tag: "Rejected (Lower F1)" }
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
        '  <div class="wb-aug-mod">' + a.mod + " &middot; " + a.tag + "</div>",
        "</div>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board" data-wb="augmentation">',
      '  <div class="wb-aug-grid">' + cards + "</div>",
      '  <div class="wb-weight-visual">',
      '    <div class="wb-weight-head"><span class="wb-chip is-blue">Inverse Class Weights = N_train / (4 &times; Class Count)</span><span>Class-Weighted Loss kept <strong>30/30 Moderate recall</strong> vs. Unweighted Loss (27/30 on CLAHE; 29/30 on Raw).</span></div>',
      '    <div class="wb-weight-pills">',
      '      <div><span>Non (2,240)</span><strong>0.50&times;</strong></div>',
      '      <div><span>Very Mild (1,568)</span><strong>0.71&times;</strong></div>',
      '      <div><span>Mild (627)</span><strong>1.79&times;</strong></div>',
      '      <div class="is-mod-w"><span>Moderate (45)</span><strong>24.89&times;</strong></div>',
      "    </div>",
      "  </div>",
      "</div>"
    ].join("");
  }

  /* Scene 4: All 7 Phase 1 Stages -> 97.50% Historic + Separate Phase 2 T2000 Track */
  function buildScene4Phase1Visual() {
    var nodes = [
      { x: 58, y: 176, label: "Phase 0", sub: "94.38%", note: "±10° Internal Test", col: "#64748B", r: 6.5 },
      { x: 162, y: 170, label: "Stage 1", sub: "Audit", note: "543 dHash Pairs", col: "#475569", r: 6.5 },
      { x: 266, y: 152, label: "Stage 2", sub: "95.49%", note: "Raw 0° Val", col: "#3B82F6", r: 7 },
      { x: 372, y: 146, label: "Stage 3", sub: "95.66%", note: "CLAHE 1.5", col: "#0D9488", r: 7 },
      { x: 478, y: 112, label: "Stage 4", sub: "96.91%", note: "Raw ±5°", col: "#2563EB", r: 7.5 },
      { x: 584, y: 130, label: "Stage 5", sub: "30/30 Mod", note: "24.89× Weight", col: "#7C3AED", r: 7 },
      { x: 700, y: 82, label: "Stage 6/7", sub: "97.50%", note: "Seed 17 Frozen", col: "#059669", r: 9.5 }
    ];

    var polyPoints = nodes.map(function (p) { return p.x + "," + p.y; }).join(" ");
    var nodesSvg = nodes.map(function (p) {
      return [
        '<line x1="' + p.x + '" y1="210" x2="' + p.x + '" y2="' + p.y + '" stroke="' + p.col + '" stroke-width="1.8" stroke-dasharray="3 3" opacity="0.55"/>',
        '<circle class="wb-plot-dot" cx="' + p.x + '" cy="' + p.y + '" r="' + p.r + '" fill="' + p.col + '" stroke="#FFFFFF" stroke-width="2.2"/>',
        '<text x="' + p.x + '" y="' + (p.y - 26) + '" text-anchor="middle" font-size="10.5" font-weight="800" fill="var(--text-primary)">' + p.label + "</text>",
        '<text x="' + p.x + '" y="' + (p.y - 13) + '" text-anchor="middle" font-size="10" font-weight="700" fill="' + p.col + '">' + p.sub + "</text>",
        '<text x="' + p.x + '" y="228" text-anchor="middle" font-size="9.5" fill="var(--text-secondary)">' + p.note + "</text>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board" data-wb="phase1-staircase">',
      '  <svg class="wb-svg-wide" viewBox="0 0 800 288" role="img" aria-label="Phase 0 and all 7 Phase 1 stages reaching Seed 17 97.50%, plus separate Phase 2 Quadro T2000 audit">',
      '    <line x1="34" y1="210" x2="762" y2="210" stroke="var(--border-dark)" stroke-width="1.5"/>',
      '    <line x1="34" y1="82" x2="762" y2="82" stroke="var(--border-color)" stroke-dasharray="4 4"/>',
      '    <line x1="34" y1="146" x2="762" y2="146" stroke="var(--border-color)" stroke-dasharray="4 4"/>',
      '    <text x="6" y="86" font-size="9.5" fill="var(--text-muted)">97.5%</text>',
      '    <text x="6" y="150" font-size="9.5" fill="var(--text-muted)">95.5%</text>',
      '    <text x="6" y="213" font-size="9.5" fill="var(--text-muted)">94.0%</text>',
      '    <polyline class="wb-draw-line" points="' + polyPoints + '" fill="none" stroke="#2563EB" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>',
      nodesSvg,
      '    <rect x="20" y="246" width="356" height="32" rx="7" fill="var(--bg-surface)" stroke="var(--border-color)"/>',
      '    <text x="198" y="266" text-anchor="middle" font-size="9.8" fill="var(--text-secondary)">Stage 7 (Raw &plusmn;5°): Seed 17 = 97.50% | 3-Seed Test Mean = 96.56%</text>',
      '    <rect x="388" y="246" width="394" height="32" rx="7" fill="var(--surface-purple)" stroke="var(--border-purple)"/>',
      '    <text x="585" y="266" text-anchor="middle" font-size="9.5" font-weight="700" fill="var(--accent-purple)">Phase 2 (T2000): 95.87% Control &middot; 12-Ep/Decay Rejected &middot; 0 ViT / 0 CBAM</text>',
      "  </svg>",
      "</div>"
    ].join("");
  }

  /* Scene 5: Detailed Deep ResNet-18 (2.5D Tensor Pyramid + Inside Residual Block — Theme-Aware Colors) */
  function buildScene5ResNetVisual() {
    var slabs = [
      buildIsoSlab(26, 98, 12, 74, 22, "#CBD5E1", "#E2E8F0", "#94A3B8", "#475569") +
        '<text x="42" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">128&sup2;&times;1</text><text x="42" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Raw</text>',
      buildIsoSlab(100, 84, 20, 90, 26, "#93C5FD", "#DBEAFE", "#60A5FA", "#1D4ED8") +
        '<text x="122" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">224&sup2;&times;3</text><text x="122" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">RGB Copy</text>',
      buildIsoSlab(194, 94, 28, 76, 20, "#60A5FA", "#BFDBFE", "#3B82F6", "#1D4ED8") +
        '<text x="218" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">112&sup2;&times;64</text><text x="218" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Conv1 7&times;7</text>',
      buildIsoSlab(294, 102, 32, 64, 18, "#38BDF8", "#BAE6FD", "#0284C7", "#0369A1") +
        '<text x="318" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">56&sup2;&times;64</text><text x="318" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Layer 1</text>',
      buildIsoSlab(394, 112, 40, 50, 15, "#2DD4BF", "#99F6E4", "#0D9488", "#0F766E") +
        '<text x="420" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">28&sup2;&times;128</text><text x="420" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Layer 2</text>',
      buildIsoSlab(496, 120, 48, 38, 12, "#A78BFA", "#DDD6FE", "#7C3AED", "#5B21B6") +
        '<text x="526" y="190" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">14&sup2;&times;256</text><text x="526" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Layer 3</text>',
      buildIsoSlab(602, 126, 58, 28, 10, "#10B981", "#A7F3D0", "#059669", "#047857") +
        '<text x="636" y="190" text-anchor="middle" font-size="10" font-weight="800" fill="var(--success-emerald)">7&times;7&times;512</text><text x="636" y="203" text-anchor="middle" font-size="9" fill="var(--text-secondary)">Layer 4 [-1]</text>'
    ].join("");

    return [
      '<div class="wb-board" data-wb="resnet-3d-detail">',
      '  <svg class="wb-svg-wide" viewBox="0 0 900 288" role="img" aria-label="2.5D isometric ResNet-18 tensor stack plus internal Residual Block F(x)+x anatomy and Grad-CAM tap">',
      '    <line class="wb-flow-line is-blue" x1="50" y1="142" x2="770" y2="142" stroke="#2563EB" stroke-width="2.5"/>',
      '    <path class="wb-flow-line is-violet" d="M 318 94 Q 368 48 420 104" fill="none" stroke="#7C3AED" stroke-width="2"/>',
      '    <path class="wb-flow-line is-violet" d="M 420 104 Q 472 48 526 112" fill="none" stroke="#7C3AED" stroke-width="2"/>',
      '    <path class="wb-flow-line is-violet" d="M 526 112 Q 582 54 636 118" fill="none" stroke="#7C3AED" stroke-width="2"/>',
      '    <text x="375" y="46" text-anchor="middle" font-size="10.5" font-weight="800" fill="var(--accent-purple)">2 BasicBlocks per Stage &middot; Identity Shortcuts F(x) + x</text>',
      slabs,
      '    <path class="wb-flow-line is-amber" d="M 636 116 L 636 42" fill="none" stroke="#D97706" stroke-width="2.4"/>',
      '    <rect x="572" y="10" width="130" height="32" rx="8" fill="var(--surface-amber)" stroke="#F59E0B" stroke-width="1.5"/>',
      '    <text x="637" y="30" text-anchor="middle" font-size="10.5" font-weight="800" fill="var(--warning-amber)">Grad-CAM (7&times;7&times;512)</text>',
      '    <rect x="712" y="114" width="44" height="54" rx="8" fill="var(--bg-surface)" stroke="var(--action-blue)" stroke-width="1.8"/>',
      '    <text x="734" y="138" text-anchor="middle" font-size="10" font-weight="800" fill="var(--text-primary)">GAP</text>',
      '    <text x="734" y="152" text-anchor="middle" font-size="9" fill="var(--text-secondary)">512-d</text>',
      '    <line class="wb-flow-line is-emerald" x1="756" y1="142" x2="796" y2="142" stroke="#059669" stroke-width="2.2"/>',
      '    <rect x="798" y="84" width="88" height="118" rx="10" fill="var(--surface-emerald)" stroke="#059669" stroke-width="1.8"/>',
      '    <text x="842" y="104" text-anchor="middle" font-size="10" font-weight="800" fill="var(--success-emerald)">FC (512&rarr;4)</text>',
      '    <text x="842" y="124" text-anchor="middle" font-size="9.5" fill="var(--text-primary)">0 &middot; Mild</text>',
      '    <text x="842" y="142" text-anchor="middle" font-size="9.5" fill="var(--text-primary)">1 &middot; Moderate</text>',
      '    <text x="842" y="160" text-anchor="middle" font-size="9.5" fill="var(--text-primary)">2 &middot; Non</text>',
      '    <text x="842" y="178" text-anchor="middle" font-size="9.5" fill="var(--text-primary)">3 &middot; Very Mild</text>',
      '    <rect x="26" y="218" width="860" height="62" rx="10" fill="var(--bg-surface)" stroke="var(--border-dark)" stroke-width="1.4"/>',
      '    <text x="42" y="242" font-size="10.5" font-weight="800" fill="var(--action-blue)">Inside Each Residual Block:</text>',
      '    <rect x="205" y="236" width="80" height="28" rx="6" fill="var(--surface-blue)" stroke="var(--border-blue)"/>',
      '    <text x="245" y="254" text-anchor="middle" font-size="10" font-weight="700" fill="var(--text-primary)">Input x</text>',
      '    <line x1="285" y1="250" x2="316" y2="250" stroke="var(--action-blue)" stroke-width="2"/>',
      '    <rect x="316" y="236" width="128" height="28" rx="6" fill="var(--bg-surface-subtle)" stroke="var(--border-dark)"/>',
      '    <text x="380" y="254" text-anchor="middle" font-size="9.5" font-weight="700" fill="var(--text-primary)">Conv 3&times;3 &rarr; BN &rarr; ReLU</text>',
      '    <line x1="444" y1="250" x2="470" y2="250" stroke="var(--action-blue)" stroke-width="2"/>',
      '    <rect x="470" y="236" width="114" height="28" rx="6" fill="var(--bg-surface-subtle)" stroke="var(--border-dark)"/>',
      '    <text x="527" y="254" text-anchor="middle" font-size="9.5" font-weight="700" fill="var(--text-primary)">Conv 3&times;3 &rarr; BN</text>',
      '    <line x1="584" y1="250" x2="622" y2="250" stroke="var(--action-blue)" stroke-width="2"/>',
      '    <circle cx="634" cy="250" r="12" fill="var(--surface-purple)" stroke="var(--accent-purple)" stroke-width="2"/>',
      '    <text x="634" y="254" text-anchor="middle" font-size="13" font-weight="800" fill="var(--accent-purple)">+</text>',
      '    <path class="wb-flow-line is-violet" d="M 245 236 L 245 225 L 634 225 L 634 238" fill="none" stroke="#7C3AED" stroke-width="2"/>',
      '    <line x1="646" y1="250" x2="676" y2="250" stroke="#059669" stroke-width="2"/>',
      '    <rect x="676" y="236" width="190" height="28" rx="6" fill="var(--surface-emerald)" stroke="#059669"/>',
      '    <text x="771" y="254" text-anchor="middle" font-size="9.5" font-weight="700" fill="var(--success-emerald)">ReLU(F(x)+x) &middot; 11.18M Params</text>',
      "  </svg>",
      "</div>"
    ].join("");
  }

  var HISTORY_SCENES = Object.freeze([
    Object.freeze({
      id: "hist-dataset-split",
      title: "1. Dataset (6,400 Slices) & 70 / 15 / 15 Split",
      shortText: "6,400 axial 128×128 grayscale JPEGs (50:1 imbalance) partitioned once by file path — 0 patient IDs.",
      evidenceRef: "CLM-01..04 | Dataset/splits/splits.csv (d11d3a62...), data_audit_report.md",
      descriptiveText: "100-tile class imbalance mosaic paired with 70/15/15 split flow and exact per-class slice counts.",
      caveat: "Internal Test (960 slices, only 9 Moderate) was consulted in Phase 0/1; each Moderate flip changes recall by 11.1 pp.",
      renderVisual: buildScene1Visual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Split</th><th>Mild</th><th>Mod</th><th>Non</th><th>V.Mild</th><th>Total</th></tr></thead><tbody><tr><td>Train (70%)</td><td>627</td><td>45</td><td>2,240</td><td>1,568</td><td>4,480</td></tr><tr><td>Val (15% reused)</td><td>134</td><td>10</td><td>480</td><td>336</td><td>960</td></tr><tr><td>Internal Test (Previously Consulted)</td><td>135</td><td>9</td><td>480</td><td>336</td><td>960</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "hist-preprocessing",
      title: "2. Preprocessing Deep Dive: Raw Grayscale vs. HE vs. CLAHE",
      shortText: "At 0° (Stage 3) and ±5° (Stage 4), Raw Grayscale preserved natural CSF/cortex boundaries while Global HE washed out background noise.",
      evidenceRef: "CLM-06 | preprocessing_ablation_report.md, check_clahe_distinctness.py, results/experiments/",
      descriptiveText: "Controlled 0° & ±5° outcomes paired with schematic intensity histograms and transfer curves for Raw, HE, and CLAHE.",
      caveat: "CLAHE 2.0 and 2.5 produced identical uint8 pixels on all 5,440 train/val images (95.56%); neither beat Raw + ±5° (96.91%).",
      renderVisual: buildScene2PreprocVisual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Preprocessing</th><th>Aug</th><th>Val Correct / 2,880</th><th>Accuracy</th></tr></thead><tbody><tr><td>Raw Grayscale (Stg 2/3)</td><td>0°</td><td>2,750</td><td>95.49%</td></tr><tr><td>Global HE (Stg 3)</td><td>0°</td><td>2,742</td><td>95.21% (Ph0 Test 78.23%)</td></tr><tr><td>CLAHE 1.5 (Stg 3 / Stg 4)</td><td>0° / ±5°</td><td>2,755 / 2,756</td><td>95.66% / 95.69%</td></tr><tr><td>CLAHE 2.0 == 2.5 (Stg 3)</td><td>0°</td><td>2,752</td><td>95.56% (identical bytes)</td></tr><tr><td>Raw Grayscale (Winner Stg 4)</td><td>±5°</td><td>2,791</td><td>96.91%</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "hist-augmentation",
      title: "3. Augmentation & Class Weighting: Why Only ±5° Won",
      shortText: "Train-only ±5° rotation + 24.89× Moderate CE weights achieved 96.91% Val & 30/30 Moderate recall while ±10°, Affine, and BCG jitter failed guardrails.",
      evidenceRef: "CLM-06, CLM-10 | augmentation_ablation_report.md, imbalance_stability_report.md, stage14_aug_benchmark.py",
      descriptiveText: "Five augmentation variants shown with uniform Validation Accuracy alongside inverse class-weight multipliers.",
      caveat: "Stage 14 intensity jitter (±6% B/C/G) scored 97.05% Accuracy but dropped Macro-F1 (97.42% vs 97.66%) and breached per-class guardrails (-4.76 pp Moderate F1).",
      renderVisual: buildScene3AugVisual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Augmentation / Class Weight</th><th>Val Acc (/2,880)</th><th>Mod Recall</th><th>Decision</th></tr></thead><tbody><tr><td>Raw + 0° (Unrotated Baseline)</td><td>95.49%</td><td>30 / 30</td><td>Baseline</td></tr><tr><td>Raw + ±5° (Class-Weighted Loss)</td><td>96.91%</td><td>30 / 30</td><td>Winner (Macro-F1 97.66%)</td></tr><tr><td>Raw + ±10°</td><td>96.15%</td><td>29 / 30 (Seed 42 9/10)</td><td>High variance (±2.26pp)</td></tr><tr><td>Raw + Affine (±5°, scale)</td><td>94.31%</td><td>30 / 30</td><td>Degraded Acc</td></tr><tr><td>Intensity Jitter (±6% B/C/G)</td><td>97.05% (2,795)</td><td>Mod F1 -4.76pp</td><td>Rejected (Guardrail fail)</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "hist-phase1-staircase",
      title: "4. Phase 0 → All 7 Phase 1 Stages (97.50%) + Phase 2 Check",
      shortText: "Seven sequential stages (Audit → Baseline → Prep → ±5° → wCE → Freeze Seed 17 → PC-Test) raised performance to 97.50%, followed by an isolated Quadro T2000 Phase 2 audit.",
      evidenceRef: "CLM-04..08 | experiment_ledger.csv, final_test_aggregates.csv, origin/phase2 @ 214e0a1",
      descriptiveText: "Seven-step Phase 1 progression from Phase 0 94.38% to Seed 17 97.50% alongside Phase 2 Quadro T2000 audit.",
      caveat: "Phase 1 97.50% is single-seed (3-seed PC-Test mean 96.56%). Phase 2 branch trained ResNet-18 only — zero ViT or CBAM runs exist in origin/phase2.",
      renderVisual: buildScene4Phase1Visual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Milestone</th><th>Split</th><th>Correct / Total</th><th>Acc</th></tr></thead><tbody><tr><td>Phase 0 Baseline (±10° Rot)</td><td>Internal Test (Consulted)</td><td>906 / 960</td><td>94.38%</td></tr><tr><td>Phase 1 Stages 2–4 (Raw ±5°)</td><td>Validation (3-seed)</td><td>2,791 / 2,880</td><td>96.91% ± 1.11pp</td></tr><tr><td>Phase 1 Stages 6–7 Seed 17</td><td>Val &amp; Internal Test</td><td>936 / 960</td><td>97.50% (3-seed test 96.56%)</td></tr><tr><td>Phase 2 Quadro Control</td><td>Validation (3-seed)</td><td>2,761 / 2,880</td><td>95.87% (12-ep &amp; decay rejected)</td></tr></tbody></table>'
    }),
    Object.freeze({
      id: "mech-resnet-3d",
      title: "5. Deep ResNet-18 Architecture & Residual Block Anatomy",
      shortText: "11.18M-parameter ResNet-18 maps 224²×3 tensors through four residual stages to 7×7×512 (Layer-4 Grad-CAM) and GAP → Linear(512, 4).",
      evidenceRef: "CLM-17, CLM-28 | src/models/resnet.py, src/inference/input_pipeline.py, src/explainability/gradcam.py",
      descriptiveText: "2.5D isometric tensor stack paired with internal BasicBlock Conv3x3-BN-ReLU+Skip diagram.",
      caveat: "Gray→3×RGB channel copy and PIL bilinear 224×224 resize standardize input dimensions without inventing new MRI anatomy.",
      renderVisual: buildScene5ResNetVisual,
      detailsHtml: '<table class="hist-detail-table"><thead><tr><th>Layer</th><th>Shape</th><th>Role</th></tr></thead><tbody><tr><td>Input Transform</td><td>[1, 3, 224, 224]</td><td>cv2 Gray &rarr; 3&times;RGB &rarr; PIL Bilinear &rarr; ImageNet norm</td></tr><tr><td>Conv1 + L1–L3</td><td>112&sup2;&times;64 &rarr; 14&sup2;&times;256</td><td>Residual BasicBlocks F(x) + x</td></tr><tr><td>Layer4[-1] &rarr; FC</td><td>7&times;7&times;512 &rarr; 512 &rarr; 4</td><td>Grad-CAM target layer + Linear(512, 4) uncalibrated logits</td></tr></tbody></table>'
    })
  ]);

  global.BrainScopeHistoryScenes = HISTORY_SCENES;
})(window);
