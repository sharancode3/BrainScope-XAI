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

  /* Scene 1: Dataset Mosaic + Detailed 70/15/15 Split Flows (Staggered Sequential Flow) */
  function buildScene1Visual() {
    var groups = [
      { cls: "is-non", count: 50 },
      { cls: "is-vm", count: 35 },
      { cls: "is-mild", count: 14 },
      { cls: "is-mod is-highlighted", count: 1 }
    ];
    var tiles = [];
    var idx = 0;
    groups.forEach(function (g) {
      for (var i = 0; i < g.count; i += 1) {
        var row = Math.floor(idx / 10);
        var col = idx % 10;
        var delay = 60 + row * 40 + col * 28;
        tiles.push('<span class="wb-tile ' + g.cls + '" style="--wb-delay:' + delay + 'ms"></span>');
        idx += 1;
      }
    });

    return [
      '<div class="wb-board wb-board-split" data-wb="dataset-split">',
      '  <div class="wb-pane">',
      '    <div class="wb-tile-grid wb-3d-plate" role="img" aria-label="10 by 10 grid: 50% Non, 35% Very Mild, 14% Mild, 1% Moderate">' + tiles.join("") + "</div>",
      '    <div class="wb-legend wb-seq" style="--wb-delay:520ms">',
      '      <span><i class="wb-dot is-non"></i>Non 3,200 (50%)</span>',
      '      <span><i class="wb-dot is-vm"></i>V.Mild 2,240 (35%)</span>',
      '      <span><i class="wb-dot is-mild"></i>Mild 896 (14%)</span>',
      '      <span><i class="wb-dot is-mod"></i>Mod 64 (1% &middot; 50:1)</span>',
      "    </div>",
      "  </div>",
      '  <div class="wb-pane">',
      '    <svg class="wb-svg-wide" viewBox="0 0 680 288" role="img" aria-label="Stratified 70/15/15 split flow: 4480 train, 960 val, 960 internal test with per-class counts">',
      '      <g class="wb-seq" style="--wb-delay:280ms">',
      '        <polygon points="10,82 20,74 166,74 156,82" fill="#DBEAFE" stroke="var(--action-blue)" stroke-width="1.2"/>',
      '        <polygon points="156,82 166,74 166,192 156,200" fill="#93C5FD" stroke="var(--action-blue)" stroke-width="1.2"/>',
      '        <rect x="10" y="82" width="146" height="118" rx="10" fill="var(--surface-blue)" stroke="var(--action-blue)" stroke-width="2"/>',
      '        <text x="83" y="118" text-anchor="middle" font-size="25" font-weight="800" fill="var(--action-blue)">6,400</text>',
      '        <text x="83" y="141" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--text-primary)">128&sup2; Gray JPEGs</text>',
      '        <text x="83" y="161" text-anchor="middle" font-size="11" fill="var(--text-secondary)">0 Patient IDs</text>',
      '        <text x="83" y="179" text-anchor="middle" font-size="11" fill="var(--text-secondary)">543 dHash Pairs</text>',
      "      </g>",
      '      <path class="wb-flow-line wb-seq-path is-blue" style="--wb-delay:620ms" d="M 166 112 C 214 112, 222 46, 268 46" fill="none" stroke="#2563EB" stroke-width="3.2"/>',
      '      <path class="wb-flow-line wb-seq-path is-violet" style="--wb-delay:780ms" d="M 166 142 L 268 142" fill="none" stroke="#7C3AED" stroke-width="3.2"/>',
      '      <path class="wb-flow-line wb-seq-path is-amber" style="--wb-delay:940ms" d="M 166 172 C 214 172, 222 238, 268 238" fill="none" stroke="#D97706" stroke-width="3.2"/>',
      '      <g class="wb-seq" style="--wb-delay:900ms">',
      '        <rect x="272" y="8" width="400" height="78" rx="10" fill="var(--bg-surface)" stroke="var(--border-blue)" stroke-width="1.8"/>',
      '        <text x="288" y="30" font-size="13.5" font-weight="800" fill="var(--text-primary)">Train &middot; 4,480 Slices (70%)</text>',
      '        <text x="288" y="49" font-size="11.2" font-weight="700" fill="var(--action-blue)">Mild 627 &middot; Mod 45 &middot; Non 2,240 &middot; Very Mild 1,568</text>',
      '        <rect class="wb-grow-rect" x="288" y="61" width="248" height="10" rx="5" fill="#2563EB" style="--wb-rect-w:248px;--wb-delay:1100ms"/>',
      '        <text x="546" y="70" font-size="10.8" fill="var(--text-muted)">&plusmn;5&deg; Train Aug</text>',
      "      </g>",
      '      <g class="wb-seq" style="--wb-delay:1320ms">',
      '        <rect x="272" y="102" width="400" height="78" rx="10" fill="var(--bg-surface)" stroke="var(--border-purple)" stroke-width="1.8"/>',
      '        <text x="288" y="124" font-size="13.5" font-weight="800" fill="var(--text-primary)">Validation &middot; 960 Slices (15%)</text>',
      '        <text x="288" y="143" font-size="11.2" font-weight="700" fill="var(--accent-purple)">Mild 134 &middot; Mod 10 &middot; Non 480 &middot; Very Mild 336</text>',
      '        <rect class="wb-grow-rect" x="288" y="155" width="54" height="10" rx="5" fill="#7C3AED" style="--wb-rect-w:54px;--wb-delay:1520ms"/>',
      '        <text x="352" y="164" font-size="10.8" fill="var(--text-muted)">Model selection (80+ runs)</text>',
      "      </g>",
      '      <g class="wb-seq" style="--wb-delay:1740ms">',
      '        <rect x="272" y="196" width="400" height="82" rx="10" fill="var(--surface-amber)" stroke="#F59E0B" stroke-width="1.8"/>',
      '        <text x="288" y="218" font-size="13.5" font-weight="800" fill="var(--text-primary)">Internal Test &middot; 960 Slices (15%)</text>',
      '        <text x="288" y="237" font-size="11.2" font-weight="700" fill="var(--warning-amber)">Mild 135 &middot; Mod 9 &middot; Non 480 &middot; Very Mild 336</text>',
      '        <rect class="wb-grow-rect" x="288" y="250" width="54" height="10" rx="5" fill="#D97706" style="--wb-rect-w:54px;--wb-delay:1940ms"/>',
      '        <text x="352" y="259" font-size="10.8" font-weight="700" fill="var(--warning-amber)">Consulted Ph 0/1 &middot; 1 Mod = &plusmn;11.1 pp</text>',
      "      </g>",
      "    </svg>",
      "  </div>",
      "</div>"
    ].join("");
  }

  /* Scene 2: Preprocessing Deep Dive — Sequential Card Reveal + Histogram & Tone Curve Draw */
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
      var cardDelay = 120 + cIdx * 580;
      var hBars = c.histBars.map(function (bh, i) {
        var bDelay = cardDelay + 240 + i * 45;
        return '<rect class="wb-hcol" style="--wb-delay:' + bDelay + 'ms" x="' + (12 + i * 16) + '" y="' + (48 - bh) + '" width="12" height="' + bh + '" rx="2" fill="' + colHex + '" opacity="0.76"/>';
      }).join("");
      var gridLines = c.tileGrid
        ? '<line x1="25" y1="6" x2="25" y2="64" stroke="#38BDF8" stroke-width="0.9" opacity="0.65"/><line x1="45" y1="6" x2="45" y2="64" stroke="#38BDF8" stroke-width="0.9" opacity="0.65"/><line x1="6" y1="25" x2="64" y2="25" stroke="#38BDF8" stroke-width="0.9" opacity="0.65"/><line x1="6" y1="45" x2="64" y2="45" stroke="#38BDF8" stroke-width="0.9" opacity="0.65"/>'
        : "";
      var noiseDots = c.bgNoise
        ? '<circle cx="14" cy="14" r="1.7" fill="#E2E8F0"/><circle cx="55" cy="18" r="1.8" fill="#E2E8F0"/><circle cx="16" cy="54" r="1.6" fill="#E2E8F0"/><circle cx="56" cy="52" r="1.6" fill="#E2E8F0"/><circle cx="12" cy="36" r="1.2" fill="#CBD5E1"/><circle cx="58" cy="34" r="1.2" fill="#CBD5E1"/>'
        : "";

      return [
        '<div class="wb-method-card wb-seq ' + c.cls + '" style="--wb-delay:' + cardDelay + 'ms">',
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
        '      <polyline class="wb-seq-path" style="--wb-delay:' + (cardDelay + 320) + 'ms;--wb-dur:720ms" points="' + c.lutPts + '" fill="none" stroke="var(--text-primary)" stroke-width="2" stroke-dasharray="4 2"/>',
        '      <text x="90" y="10" text-anchor="middle" font-size="8.6" font-weight="700" fill="var(--text-muted)">Pixel Histogram + Dashed Tone Curve</text>',
        "    </svg>",
        "  </div>",
        '  <div class="wb-method-score"><strong>' + c.val + "</strong><span>" + c.sub + "</span></div>",
        '  <p class="wb-method-note">' + c.note + "</p>",
        "</div>"
      ].join("");
    }).join("");

    return '<div class="wb-board" data-wb="preprocessing"><div class="wb-method-grid">' + cardsHtml + "</div></div>";
  }

  /* Scene 3: Augmentation & Class Weighting — Sequential 5-Card Entry + 24.89x Scale Reveal */
  function buildScene3AugVisual() {
    var augs = [
      { name: "0° Clean Baseline", val: "95.49% Acc", mod: "30/30 Mod · Control (0 Aug)", col: "#64748B", deg: 0, scale: 1 },
      { name: "±5° Rotate (Winner)", val: "96.91% Acc", mod: "30/30 Mod · Winner (97.66% F1)", col: "#2563EB", deg: 5, scale: 1, tilt: true },
      { name: "±10° Over-Rotation", val: "96.15% Acc", mod: "29/30 Mod · Seed 42 Drop", col: "#D97706", deg: 12, scale: 1 },
      { name: "Affine (±5° + Scale)", val: "94.31% Acc", mod: "30/30 Mod · Scale Distorted", col: "#DC2626", deg: -6, scale: 0.82 },
      { name: "Intensity Jitter (±6%)", val: "97.05% Acc", mod: "Mod F1 -4.76pp · Rejected", col: "#B91C1C", deg: 0, scale: 1 }
    ];

    var cards = augs.map(function (a, i) {
      var tr = "rotate(" + a.deg + " 35 35) scale(" + a.scale + ")";
      var clsTilt = a.tilt ? ' class="wb-tilt-group"' : "";
      var jitBg = a.name.indexOf("Jitter") >= 0 ? "#CBD5E1" : "#64748B";
      var delay = 100 + i * 420;
      return [
        '<div class="wb-aug-card wb-seq' + (a.tilt ? " is-winner" : "") + '" style="--wb-delay:' + delay + 'ms">',
        '  <svg viewBox="0 0 70 70" class="wb-aug-icon" aria-hidden="true">',
        '    <rect x="4" y="4" width="62" height="62" rx="8" fill="#0F172A" stroke="#334155"/>',
        '    <g' + clsTilt + ' transform="' + tr + '">',
        '      <ellipse cx="35" cy="35" rx="20" ry="24" fill="' + jitBg + '" stroke="' + a.col + '" stroke-width="2.2"/>',
        '      <ellipse cx="29" cy="33" rx="3.5" ry="7" fill="#1E293B"/>',
        '      <ellipse cx="41" cy="33" rx="3.5" ry="7" fill="#1E293B"/>',
        "    </g>",
        "  </svg>",
        '  <div class="wb-aug-title">' + a.name + "</div>",
        '  <div class="wb-aug-val" style="color:' + a.col + '">' + a.val + "</div>",
        '  <div class="wb-aug-mod">' + a.mod + "</div>",
        "</div>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board" data-wb="augmentation">',
      '  <div class="wb-aug-grid">' + cards + "</div>",
      '  <div class="wb-weight-visual wb-seq" style="--wb-delay:2250ms">',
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
      { x: 112, y: 186, label: "Phase 0", sub: "94.38%", note: "±10° Internal Test", col: "#64748B", r: 7.5 },
      { x: 234, y: 178, label: "Stage 1", sub: "Audit", note: "543 dHash Pairs", col: "#475569", r: 7.5 },
      { x: 356, y: 158, label: "Stage 2", sub: "95.49%", note: "Raw 0° Val", col: "#3B82F6", r: 8 },
      { x: 478, y: 150, label: "Stage 3", sub: "95.66%", note: "CLAHE 1.5", col: "#0D9488", r: 8 },
      { x: 600, y: 112, label: "Stage 4", sub: "96.91%", note: "Raw ±5°", col: "#2563EB", r: 8.5 },
      { x: 722, y: 132, label: "Stage 5", sub: "30/30 Mod", note: "24.89× Weight", col: "#7C3AED", r: 8 },
      { x: 856, y: 76, label: "Stage 6/7", sub: "97.50%", note: "Seed 17 Frozen", col: "#059669", r: 10.5 }
    ];

    var polyPoints = nodes.map(function (p) { return p.x + "," + p.y; }).join(" ");
    var nodesSvg = nodes.map(function (p, i) {
      var nDelay = 280 + i * 330;
      return [
        '<g class="wb-seq" style="--wb-delay:' + nDelay + 'ms">',
        '  <line x1="' + p.x + '" y1="224" x2="' + p.x + '" y2="' + p.y + '" stroke="' + p.col + '" stroke-width="2" stroke-dasharray="3 3" opacity="0.6"/>',
        '  <circle class="wb-plot-dot" cx="' + p.x + '" cy="' + p.y + '" r="' + p.r + '" fill="' + p.col + '" stroke="#FFFFFF" stroke-width="2.4"/>',
        '  <text x="' + p.x + '" y="' + (p.y - 31) + '" text-anchor="middle" font-size="12" font-weight="800" fill="var(--text-primary)">' + p.label + "</text>",
        '  <text x="' + p.x + '" y="' + (p.y - 16) + '" text-anchor="middle" font-size="11.5" font-weight="700" fill="' + p.col + '">' + p.sub + "</text>",
        '  <text x="' + p.x + '" y="244" text-anchor="middle" font-size="10.8" fill="var(--text-secondary)">' + p.note + "</text>",
        "</g>"
      ].join("");
    }).join("");

    return [
      '<div class="wb-board" data-wb="phase1-staircase">',
      '  <svg class="wb-svg-wide" viewBox="0 0 960 318" role="img" aria-label="Phase 0 and all 7 Phase 1 stages reaching Seed 17 97.50%, plus separate Phase 2 Quadro T2000 audit">',
      '    <line x1="64" y1="224" x2="932" y2="224" stroke="var(--border-dark)" stroke-width="1.6"/>',
      '    <line x1="64" y1="76" x2="932" y2="76" stroke="var(--border-color)" stroke-dasharray="4 4"/>',
      '    <line x1="64" y1="150" x2="932" y2="150" stroke="var(--border-color)" stroke-dasharray="4 4"/>',
      '    <text x="10" y="80" font-size="11" font-weight="700" fill="var(--text-muted)">97.5%</text>',
      '    <text x="10" y="154" font-size="11" font-weight="700" fill="var(--text-muted)">95.5%</text>',
      '    <text x="10" y="227" font-size="11" font-weight="700" fill="var(--text-muted)">94.0%</text>',
      '    <polyline class="wb-draw-line" style="animation-duration:2.3s;animation-delay:180ms;animation-fill-mode:both" points="' + polyPoints + '" fill="none" stroke="#2563EB" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>',
      nodesSvg,
      '    <g class="wb-seq" style="--wb-delay:2650ms">',
      '      <rect x="34" y="264" width="434" height="38" rx="8" fill="var(--bg-surface)" stroke="var(--border-color)" stroke-width="1.5"/>',
      '      <text x="251" y="287" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--text-secondary)">Stage 7 (Raw &plusmn;5°): Seed 17 = 97.50% | 3-Seed Test Mean = 96.56%</text>',
      "    </g>",
      '    <g class="wb-seq" style="--wb-delay:2950ms">',
      '      <rect x="484" y="264" width="446" height="38" rx="8" fill="var(--surface-purple)" stroke="var(--border-purple)" stroke-width="1.5"/>',
      '      <text x="707" y="287" text-anchor="middle" font-size="11.2" font-weight="700" fill="var(--accent-purple)">Phase 2 (T2000): 95.87% Control &middot; 12-Ep/Decay Rejected &middot; 0 ViT / 0 CBAM</text>',
      "    </g>",
      "  </svg>",
      "</div>"
    ].join("");
  }

  /* Scene 5: Full-Width 3D ResNet-18 Step-by-Step Choreography (Raw 128 -> Resize 224 -> Conv -> Layer4 -> Grad-CAM -> FC 4) */
  function buildScene5ResNetVisual() {
    return [
      '<div class="wb-board" data-wb="resnet-3d-detail">',
      '  <svg class="wb-svg-wide" viewBox="0 0 1020 338" role="img" aria-label="Step-by-step animated 3D ResNet-18 pipeline from 128x128 grayscale slice to 224x224 PIL resize, four residual stages, Layer-4 Grad-CAM, GAP, and 4 output classes">',
      /* Step 1: Raw 128^2 x 1 input slab */
      '    <g class="wb-seq" style="--wb-delay:120ms">',
      buildIsoSlab(18, 102, 18, 92, 24, "#CBD5E1", "#E2E8F0", "#94A3B8", "#475569"),
      '      <text x="38" y="214" text-anchor="middle" font-size="12.5" font-weight="800" fill="var(--text-primary)">128&sup2;&times;1</text>',
      '      <text x="38" y="230" text-anchor="middle" font-size="11" fill="var(--text-secondary)">Raw MRI Slice</text>',
      "    </g>",
      /* Connector 1 -> 2 */
      '    <g class="wb-seq" style="--wb-delay:620ms">',
      '      <line class="wb-seq-path" style="--wb-delay:620ms;--wb-dur:480ms" x1="60" y1="148" x2="108" y2="148" stroke="#2563EB" stroke-width="3" stroke-linecap="round"/>',
      '      <text x="84" y="136" text-anchor="middle" font-size="9.8" font-weight="800" fill="var(--action-blue)">Resize</text>',
      "    </g>",
      /* Step 2: 224^2 x 3 RGB copy + PIL Bilinear + Norm */
      '    <g class="wb-seq" style="--wb-delay:920ms">',
      buildIsoSlab(112, 82, 26, 112, 28, "#93C5FD", "#DBEAFE", "#60A5FA", "#1D4ED8"),
      '      <text x="139" y="214" text-anchor="middle" font-size="12.5" font-weight="800" fill="var(--text-primary)">224&sup2;&times;3</text>',
      '      <text x="139" y="230" text-anchor="middle" font-size="11" fill="var(--action-blue)">PIL RGB + Norm</text>',
      "    </g>",
      /* Connector 2 -> 3 */
      '    <line class="wb-seq-path" style="--wb-delay:1380ms;--wb-dur:420ms" x1="168" y1="148" x2="214" y2="148" stroke="#2563EB" stroke-width="3" stroke-linecap="round"/>',
      /* Step 3: Conv1 Stem 112^2 x 64 */
      '    <g class="wb-seq" style="--wb-delay:1620ms">',
      buildIsoSlab(218, 94, 34, 92, 22, "#60A5FA", "#BFDBFE", "#3B82F6", "#1D4ED8"),
      '      <text x="246" y="214" text-anchor="middle" font-size="12" font-weight="800" fill="var(--text-primary)">112&sup2;&times;64</text>',
      '      <text x="246" y="230" text-anchor="middle" font-size="11" fill="var(--text-secondary)">Conv1 7&times;7</text>',
      "    </g>",
      '    <line class="wb-seq-path" style="--wb-delay:1950ms;--wb-dur:360ms" x1="274" y1="148" x2="320" y2="148" stroke="#2563EB" stroke-width="2.8" stroke-linecap="round"/>',
      /* Step 4a: Layer 1 (56^2 x 64) */
      '    <g class="wb-seq" style="--wb-delay:2120ms">',
      buildIsoSlab(324, 106, 40, 76, 18, "#38BDF8", "#BAE6FD", "#0284C7", "#0369A1"),
      '      <text x="353" y="214" text-anchor="middle" font-size="12" font-weight="800" fill="var(--text-primary)">56&sup2;&times;64</text>',
      '      <text x="353" y="230" text-anchor="middle" font-size="11" fill="var(--text-secondary)">Layer 1</text>',
      "    </g>",
      /* Skip Arc 1->2 */
      '    <path class="wb-seq-path" style="--wb-delay:2380ms;--wb-dur:480ms" d="M 353 96 Q 408 42 464 106" fill="none" stroke="#7C3AED" stroke-width="2.4" stroke-dasharray="5 4"/>',
      '    <line class="wb-seq-path" style="--wb-delay:2380ms;--wb-dur:340ms" x1="382" y1="148" x2="430" y2="148" stroke="#2563EB" stroke-width="2.8"/>',
      /* Step 4b: Layer 2 (28^2 x 128) */
      '    <g class="wb-seq" style="--wb-delay:2540ms">',
      buildIsoSlab(434, 116, 46, 62, 16, "#2DD4BF", "#99F6E4", "#0D9488", "#0F766E"),
      '      <text x="465" y="214" text-anchor="middle" font-size="12" font-weight="800" fill="var(--text-primary)">28&sup2;&times;128</text>',
      '      <text x="465" y="230" text-anchor="middle" font-size="11" fill="var(--text-secondary)">Layer 2</text>',
      "    </g>",
      /* Skip Arc 2->3 */
      '    <path class="wb-seq-path" style="--wb-delay:2800ms;--wb-dur:480ms" d="M 465 106 Q 522 44 580 116" fill="none" stroke="#7C3AED" stroke-width="2.4" stroke-dasharray="5 4"/>',
      '    <line class="wb-seq-path" style="--wb-delay:2800ms;--wb-dur:340ms" x1="496" y1="148" x2="544" y2="148" stroke="#2563EB" stroke-width="2.8"/>',
      /* Step 4c: Layer 3 (14^2 x 256) */
      '    <g class="wb-seq" style="--wb-delay:2960ms">',
      buildIsoSlab(548, 126, 54, 48, 14, "#A78BFA", "#DDD6FE", "#7C3AED", "#5B21B6"),
      '      <text x="582" y="214" text-anchor="middle" font-size="12" font-weight="800" fill="var(--text-primary)">14&sup2;&times;256</text>',
      '      <text x="582" y="230" text-anchor="middle" font-size="11" fill="var(--text-secondary)">Layer 3</text>',
      "    </g>",
      /* Skip Arc 3->4 + Heading label */
      '    <path class="wb-seq-path" style="--wb-delay:3220ms;--wb-dur:480ms" d="M 582 118 Q 642 48 702 124" fill="none" stroke="#7C3AED" stroke-width="2.4" stroke-dasharray="5 4"/>',
      '    <text class="wb-seq" style="--wb-delay:2380ms" x="458" y="42" text-anchor="middle" font-size="12.5" font-weight="800" fill="var(--accent-purple)">2 BasicBlocks per Stage &middot; Identity Shortcuts F(x) + x</text>',
      '    <line class="wb-seq-path" style="--wb-delay:3220ms;--wb-dur:340ms" x1="616" y1="148" x2="660" y2="148" stroke="#059669" stroke-width="2.8"/>',
      /* Step 5: Layer 4 [-1] (7x7x512) + Grad-CAM Tap */
      '    <g class="wb-seq" style="--wb-delay:3380ms">',
      buildIsoSlab(664, 134, 66, 36, 12, "#10B981", "#A7F3D0", "#059669", "#047857"),
      '      <text x="703" y="214" text-anchor="middle" font-size="12" font-weight="800" fill="var(--success-emerald)">7&times;7&times;512</text>',
      '      <text x="703" y="230" text-anchor="middle" font-size="11" fill="var(--text-secondary)">Layer 4 [-1]</text>',
      "    </g>",
      '    <path class="wb-flow-line wb-seq-path is-amber" style="--wb-delay:3720ms;--wb-dur:420ms" d="M 703 124 L 703 52" fill="none" stroke="#D97706" stroke-width="2.8"/>',
      '    <g class="wb-seq" style="--wb-delay:3860ms">',
      '      <rect x="626" y="10" width="154" height="40" rx="9" fill="var(--surface-amber)" stroke="#F59E0B" stroke-width="1.8"/>',
      '      <text x="703" y="34" text-anchor="middle" font-size="12" font-weight="800" fill="var(--warning-amber)">Grad-CAM (7&times;7&times;512)</text>',
      "    </g>",
      /* Step 6: GAP -> FC (512 -> 4) */
      '    <line class="wb-seq-path" style="--wb-delay:4160ms;--wb-dur:320ms" x1="742" y1="152" x2="778" y2="152" stroke="#059669" stroke-width="2.8"/>',
      '    <g class="wb-seq" style="--wb-delay:4280ms">',
      '      <rect x="780" y="120" width="58" height="62" rx="9" fill="var(--bg-surface)" stroke="var(--action-blue)" stroke-width="2"/>',
      '      <text x="809" y="148" text-anchor="middle" font-size="12.5" font-weight="800" fill="var(--text-primary)">GAP</text>',
      '      <text x="809" y="166" text-anchor="middle" font-size="10.8" fill="var(--text-secondary)">512-d</text>',
      "    </g>",
      '    <line class="wb-seq-path" style="--wb-delay:4550ms;--wb-dur:320ms" x1="838" y1="152" x2="874" y2="152" stroke="#059669" stroke-width="2.8"/>',
      '    <g class="wb-seq" style="--wb-delay:4680ms">',
      '      <rect x="876" y="76" width="126" height="148" rx="11" fill="var(--surface-emerald)" stroke="#059669" stroke-width="2"/>',
      '      <text x="939" y="102" text-anchor="middle" font-size="12.5" font-weight="800" fill="var(--success-emerald)">FC (512&rarr;4)</text>',
      '      <text x="939" y="128" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--text-primary)">0 &middot; Mild</text>',
      '      <text x="939" y="152" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--text-primary)">1 &middot; Moderate</text>',
      '      <text x="939" y="176" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--text-primary)">2 &middot; Non</text>',
      '      <text x="939" y="200" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--text-primary)">3 &middot; Very Mild</text>',
      "    </g>",
      /* Step 7: Inside Residual Block micro-architecture strip along full width */
      '    <g class="wb-seq" style="--wb-delay:5050ms">',
      '      <rect x="18" y="252" width="984" height="72" rx="11" fill="var(--bg-surface)" stroke="var(--border-dark)" stroke-width="1.5"/>',
      '      <text x="36" y="293" font-size="12" font-weight="800" fill="var(--action-blue)">Inside Residual Block:</text>',
      '      <rect x="184" y="274" width="90" height="32" rx="7" fill="var(--surface-blue)" stroke="var(--border-blue)"/>',
      '      <text x="229" y="295" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--text-primary)">Input x</text>',
      '      <line x1="274" y1="290" x2="310" y2="290" stroke="var(--action-blue)" stroke-width="2.2"/>',
      '      <rect x="310" y="274" width="166" height="32" rx="7" fill="var(--bg-surface-subtle)" stroke="var(--border-dark)"/>',
      '      <text x="393" y="295" text-anchor="middle" font-size="11.2" font-weight="700" fill="var(--text-primary)">Conv 3&times;3 &rarr; BN &rarr; ReLU</text>',
      '      <line x1="476" y1="290" x2="508" y2="290" stroke="var(--action-blue)" stroke-width="2.2"/>',
      '      <rect x="508" y="274" width="144" height="32" rx="7" fill="var(--bg-surface-subtle)" stroke="var(--border-dark)"/>',
      '      <text x="580" y="295" text-anchor="middle" font-size="11.2" font-weight="700" fill="var(--text-primary)">Conv 3&times;3 &rarr; BN</text>',
      '      <line x1="652" y1="290" x2="692" y2="290" stroke="var(--action-blue)" stroke-width="2.2"/>',
      '      <circle cx="706" cy="290" r="14" fill="var(--surface-purple)" stroke="var(--accent-purple)" stroke-width="2"/>',
      '      <text x="706" y="295" text-anchor="middle" font-size="15" font-weight="800" fill="var(--accent-purple)">+</text>',
      '      <path class="wb-flow-line is-violet" d="M 229 274 L 229 261 L 706 261 L 706 276" fill="none" stroke="#7C3AED" stroke-width="2.2"/>',
      '      <line x1="720" y1="290" x2="754" y2="290" stroke="#059669" stroke-width="2.2"/>',
      '      <rect x="754" y="274" width="228" height="32" rx="7" fill="var(--surface-emerald)" stroke="#059669"/>',
      '      <text x="868" y="295" text-anchor="middle" font-size="11.2" font-weight="700" fill="var(--success-emerald)">ReLU(F(x)+x) &middot; 11.18M Params</text>',
      "    </g>",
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
