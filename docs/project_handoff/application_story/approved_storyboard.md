# BrainScope-XAI — Approved Scene-by-Scene Storyboard Specification

**Stage:** Stage 00 (`01_evidence_audit_and_storyboard.md`)  
**Specification Date:** `2026-12-14`  
**Isolated Worktree / Branch:** `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-app` (`phase3-storytelling-ui` @ `ae476db`)  
**Companion Ledger:** [claim_ledger.md](./claim_ledger.md) (every factual claim maps to a `CLM-*` ID; every visual element is explicitly tagged `verified artifact`, `paper evidence`, or `schematic`)

---

## Global Information Architecture (Target UI Shell — Stages 02–09)

Replaces the current four stale sidebar destinations (`Live MRI Analysis`, `Grad-CAM Tri-View`, `Benchmark Results 97.5%`, `Literature & Phase 2`) with **three clean primary destinations** plus one **optional secondary drawer/panel**:
1. **Development Story (`Scenes 01–08`):** Step-by-step interactive walkthrough of how BrainScope-XAI evolved chronologically from the 6,400-image dataset through Phases 0–2, Literature Bridge (`P07`), ResNet-18 mechanics, and Continuation Stages 13–15 — with explicit step controls, pause/play, reduced-motion instant transitions, and zero fabricated accuracy curves or patient-MRI animation fixtures.
2. **Final Results (`Scene 09`):** Concise frozen **Stage 15 Three-Seed ResNet-18 Ensemble** model card (`956/960 = 99.58%` repeatedly used validation vs. `951/960 = 99.06%` previously consulted internal test, `95%` Wilson CI `[98.23%, 99.51%]`, 4×4 confusion matrix, `Moderate n=9` warning, `0/0` external cohorts, and branch/asset reality).
3. **MRI Scan Analysis & Attribution (`Scenes 10–11`):** Clean, initially empty 2D PNG/JPG/JPEG slice upload workflow reading live `/api/health`, rendering one singular primary **Stage 15 Ensemble** prediction labeled **uncalibrated softmax**, displaying *Original Input → Prepared 224×224 → Stage 15 Layer-4 Grad-CAM*, and isolating optional archived non-voting `HE`/`CLAHE` references cleanly.
4. **Optional Secondary Corpus Explorer (`Scene 12`):** Secondary collapsible/modal reference browser indexing the verified 20-paper corpus & six gaps (`Research Papers/`), omitted from blocking any core workflow.

---

## Scene 01 — Dataset & 70/15/15 Split Foundation (`[Stage 03]`)

- **User Question Answered & Learning Objective:** *What MRI data did BrainScope-XAI start with, how was it divided, and why can't this split prove patient-level generalization?* Understand the 6,400-slice class distribution, image-level 70/15/15 partition, tiny Moderate denominator (`10` val / `9` test), and prior test consultation.
- **Exact Short On-Screen Copy:**
  - Heading: *"1. The Starting Point: 6,400 2D Slices & 50:1 Imbalance"*
  - Body: *"All runs use 6,400 axial 128×128 8-bit grayscale JPEGs split once by image path (4,480 train / 960 val / 960 internal test). Only 64 scans (1%) belong to Moderate Demented (45 train / 10 val / 9 test). Patient IDs are absent, 543 cross-split dHash similarity groups exist, and both evaluation splits were reused/consulted earlier."*
- **Visual Objects & Sequence / State Changes:**
  1. Proportional 4-bar stack showing dataset counts (`Non 3,200 [50%]`, `Very Mild 2,240 [35%]`, `Mild 896 [14%]`, `Moderate 64 [1%]`) — geometric bars (no patient scan thumbnails).
  2. Animated/stepped split divider routing schematic tile blocks into three buckets: `Train (70% = 4,480)`, `Validation (15% = 960, "Reused across 80+ runs")`, and `Internal Test (15% = 960, badge: "Previously Consulted — Not Untouched")`.
  3. Toggleable highlight pin on the `Moderate (9 test / 10 val)` micro-bar showing a callout: *"1 image flip = 11.1 pp test recall swing (1/9)"*.
- **Object Classification:** `verified artifact` (manifest counts, hashes, dHash audit stats) + `schematic` (geometric stacked bars and bucket partition blocks).
- **Fact / Metric & Ledger ID:** `6,400` 2D JPEGs (`896 / 64 / 3,200 / 2,240`), `4,480 / 960 / 960` (`d11d3a62...`), `543` cross-split 64-bit dHash flags, `0` patient/EXIF IDs (`CLM-01`, `CLM-02`, `CLM-03`, `CLM-04`).
- **Source Citation Shown to User:** `Dataset/splits/splits.csv (SHA d11d3a62...), src/data/create_splits.py, results/audit/data_audit_report.md`
- **Adjacent Caveat / Limitation:** *"Image-level 2D slice partition only; patient overlap is unknown (`0` subject IDs). Test partition is previously consulted, not an untouched clinical holdout."*
- **Static Text Equivalent & Screen-Reader Description:** Accessible HTML data table listing `Class | Total | Train (70%) | Val (15%) | Internal Test (15%)` plus `aria-label="Schematic bar diagram of 6,400 image-level MRI slices across 4 classes and 70/15/15 split showing Moderate test support equals 9 images and test partition was previously consulted."`
- **Interaction / Control Behavior:** `Prev / Next` step buttons; hover/focus on Moderate pill displays `10 val / 9 test` exact counts; optional expandable drawer shows exact `SHA-256` & `4` CSV column names.
- **Must NOT Be Inferred From Visual:** Do NOT infer that `543` dHash clusters prove `543` duplicate patients or that audit prevented patient leakage, that Very Mild = clinically adjudicated Early MCI, or that 960 test scans are untouched.

---

## Scene 02 — Phase 0: Initial Unformalized Setup & First Test Consultation (`[Stage 03]`)

- **User Question Answered & Learning Objective:** *What happened at the start of the project before structured ablations?* Learn why three unseeded initial models (`baseline`, `HE`, `CLAHE`) were confounded by hidden `±10°` training rotation and why inspecting `test` early permanently altered test-set status.
- **Exact Short On-Screen Copy:**
  - Heading: *"2. Phase 0 (2026-11-22): Unseeded Setup & First Test Consultation"*
  - Body: *"No formal Phase 0 charter exists. Initial scripts trained unseeded ResNet-18 models with Global `±10°` rotation baked into `dataset.py` (even in `'baseline'`) and evaluated all three directly on the 960 test slices: Baseline 906/960 (94.38%), HE 751/960 (78.23%), CLAHE 913/960 (95.10%)."*
- **Visual Objects & Sequence / State Changes:**
  1. Code-pipeline schematic card (`src/data/dataset.py:36`) highlighting `transforms.RandomRotation(10)` attached to all 3 branches (`Original`, `Global HE`, `CLAHE 2.0`), showing the confounder badge (`Unseeded + Confounded Transform`).
  2. Three side-by-side internal-test result chips (`split == 'test'`, tagged `Previously Consulted Test`): `Baseline 906/960 (94.38%, Mod 9/9)`, `Global HE 751/960 (78.23%, Mod 8/9)`, `CLAHE 913/960 (95.10%, Mod 8/9)`.
  3. State transition stamp updating the `Test (960)` partition icon from *"Created"* to **`"Previously Consulted (Phase 0)"`**.
- **Object Classification:** `verified artifact` (`classification_report.txt` counts, `dataset.py:36`, commits `d7a7882..104e3f6`) + `schematic` (pipeline confounder diagram).
- **Fact / Metric & Ledger ID:** `CLM-04`, `CLM-05`.
- **Source Citation Shown to User:** `Commits d7a7882..104e3f6, src/data/dataset.py:36, results/{baseline,he,clahe}/classification_report.txt`
- **Adjacent Caveat / Limitation:** *"No formal Phase 0 document exists; checkpoints lacked seeds and run manifests. Evaluating `test` here ended untouched holdout status."*
- **Static Text Equivalent & Screen-Reader Description:** HTML table showing Model, Applied Training Transform (`±10°`), Split (`test`), Count (`k/960`), and Accuracy (`%`); `aria-label` describing unseeded initial runs and early test consultation.
- **Interaction / Control Behavior:** Step toggle switches between inspecting the `dataset.py` confounder note and the 3 test score cards.
- **Must NOT Be Inferred From Visual:** Do NOT infer that `baseline` (`resnet18_baseline.pth`) was unaugmented or that legacy `HE`/`CLAHE` scores are directly validated for current use.

---

## Scene 03 — Phase 1: Seven-Stage Systematic ResNet-18 Investigation (`[Stage 03]`)

- **User Question Answered & Learning Objective:** *How did Phase 1 systematically separate path repair, augmentation, contrast filtering, and class weights?* Trace all seven Phase 1 steps (`Stages 1–7`) with fixed seeds (`17, 42, 2026`) leading to single-seed Seed 17 (`97.50%`), without merging validation, test, or later ensemble scores.
- **Exact Short On-Screen Copy:**
  - Heading: *"3. Phase 1 (Stages 1–7): Isolating One Factor at a Time"*
  - Body: *"Across 42 unique seeded runs (seeds 17, 42, 2026; `max Macro-F1` selection), raw grayscale + mild ±5° rotation (`raw_rot5`) led validation at 2,791/2,880 (96.91% ± 1.11 pp), freezing Seed 17 (`936/960 = 97.50%` val; `936/960 = 97.50%` internal test, 3-seed test mean `96.56% ± 1.20 pp`)."*
- **Visual Objects & Sequence / State Changes (7 Explicit Discrete Step States inside an Interactive 1–7 Stepper):**
  - **Step 1 (Audit):** Repaired `C:\HEHAW` paths in `splits.csv`, confirmed `0` exact-byte dupes, `0` EXIF IDs, and flagged `543` cross-split 64-bit dHash similarity groups (*erratum note: originally misnamed pHash*).
  - **Step 2 (Baselines, Val `n=2,880`):** Clean `raw_no_aug` (`2,750/2,880 = 95.49% ± 0.75 pp`, `Mod 30/30`) vs `raw_rot10_legacy` (`2,769/2,880 = 96.15% ± 2.26 pp`, Seed 42 `Mod 9/10`).
  - **Step 3 (Preprocessing, 0 Aug, Val `n=2,880`):** `prep_clahe_1_5` (`2,755/2,880 = 95.66%`) vs `prep_original` (`95.49%`) vs `prep_he` (`2,742/2,880 = 95.21%`) vs redundant `prep_clahe_2_0 == 2_5` (`2,752/2,880 = 95.56%`, pixel-identical uint8 arrays).
  - **Step 4 (Augmentation, Val `n=2,880`):** `raw_rot5` (`2,791/2,880 = 96.91% ± 1.11 pp`, `Mod 30/30`) beats `clahe15_rot5` (`2,756/2,880 = 95.69%`), `raw_affine` (`94.31%`), and `clahe15_rot10` (`94.24%`).
  - **Step 5 (Imbalance on `CLAHE 1.5 + rot5`, Val `n=2,880`):** Explicit erratum badge! Inverse-frequency wCE (`95.69%`, F1 `96.90%`, `Mod 30/30`) beat balanced sampler (`95.63%`, F1 `96.60%`) and unweighted (`96.39%`, `Mod 27/30`, Seed 17 `8/10`).
  - **Step 6 (Validation Freeze):** Locked `raw_rot5` Seed 17 (`epoch 7`, `6396b6c1...`, `936/960 = 97.50%` val Acc, `98.23%` F1).
  - **Step 7 (Historical Internal Test, `PC-Test`):** Frozen Seed 17 scored `936/960 = 97.50%` (Wilson `[96.31%, 98.31%]`, `Mod 9/9`); 3-seed mean `2,781/2,880 = 96.56% ± 1.20 pp` (`Seed 2026 Mod 8/9 = 88.9%`), beating `raw_no_aug` (`94.72%`, McNemar `χ²=10.081, p=0.001498`).
- **Object Classification:** `verified artifact` (all `results/experiments/*` & `results/evaluation/*` tables and manifests) + `schematic` (1–7 factor-isolation card bar).
- **Fact / Metric & Ledger ID:** `CLM-03`, `CLM-06`, `CLM-07`.
- **Source Citation Shown to User:** `validation_leaderboard.csv, frozen_pipeline_config.json, final_test_aggregates.csv, final_test_metrics_summary.csv, metric_reconciliation_ledger.md`
- **Adjacent Caveat / Limitation:** *"Phase 1 single-model historical results (`97.50%` Seed 17 / `96.56%` mean) are distinct from Stage 15's 3-seed ensemble. Equal `936/960` counts on Val and Test come from separate splits; Seed 2026 test dropped to `8/9` Moderate recall."*
- **Static Text Equivalent & Screen-Reader Description:** Tabular breakdown of Stages 1–7 with exact split (`Val` vs `PC-Test`), seed mode (`single` vs `3-seed`), `k/n`, and caveats. Optional link inside Stage 1–7 details to historical `BrainX-XAI_Phase1.pdf` explicitly tagged *"Historical Phase 1 Archive — superseded by Stage 09 erratum"*.
- **Interaction / Control Behavior:** Clicking any `Step 1..7` pill updates the active detail card cleanly without auto-advancing mid-read; split color badge (`amber = Val`, `slate = PC-Test`) prevents visual merging of splits.
- **Must NOT Be Inferred From Visual:** Do NOT infer Phase 1 solved `99.58%` / `99.06%`, do NOT show `README.md` erratum values (`he_rot5`), and do NOT imply guaranteed 100% Moderate recall (`Seed 2026 = 8/9`).

---

## Scene 04 — Separate Phase 2 Team Branch (`origin/phase2`) (`[Stage 03]`)

- **User Question Answered & Learning Objective:** *What did the separate `origin/phase2` team branch build, and were Vision Transformers or CBAM trained there?* Distinguish Sarthak's Phase 2 governance/tuning branch cleanly from both Phase 1 and later Stage 13–20 continuation runs, resolving the ViT misconception directly from Git records.
- **Exact Short On-Screen Copy:**
  - Heading: *"4. Separate Phase 2 Branch (`origin/phase2`): Governance, Tuning & Blocked Gates"*
  - Body: *"Executed on a Quadro T2000 (subphases 2.1–2.7), `origin/phase2` audited Phase 1 errata, marked patient/3D/calibration/external gates 'Not ready', fixed UI/PIL-resize parity for the 97.50% checkpoint, and tested 12-epoch (`96.53%`) and weight-decay (`96.88%`) ResNet-18 tuning—rejecting both under >2.0 pp class-recall guardrails. Zero ViT or CBAM models were trained."*
- **Visual Objects & Sequence / State Changes:**
  1. Two parallel branch tracks visually separated (`Phase 2 branch: origin/phase2 @ 214e0a1, Quadro T2000` vs later continuation track previewed next).
  2. Seven compact status chips (`2.1` Claims errata `Done`, `2.2` Data gates `Blocked`, `2.3` Manifest validator `9 synthetic tests`, `2.4` Single-model UI rewrite `Done`, `2.5` CBAM protocol `Blocked / 0 trained`, `2.6` 3D Volume QC `18 synthetic tests / 0 volumes`, `2.7` Reliability `ECE=0.012 / calibrator_fitted=false`).
  3. Three-bar Quadro T2000 validation comparison (`raw_rot5_control 95.87%` -> `epochs12 96.53% [REJECTED: Seed 42 Very Mild -2.68 pp]` vs `wd1e-4 96.88% [REJECTED: Seed 2026 Very Mild -2.38 pp]`).
  4. Prominent verification callout badge: **`"ViT / CBAM Audit Result: 0 trained ViT/Swin/CBAM models in origin/phase2 (45 Python files verified)"`**.
- **Object Classification:** `verified artifact` (`stage01_phase2_audit_report.md`, `origin/phase2` tree audit) + `schematic` (parallel branch diagram).
- **Fact / Metric & Ledger ID:** `CLM-08`, `CLM-14`.
- **Source Citation Shown to User:** `stage01_phase2_audit_report.md, PHASE0_TO_PHASE3_PROJECT_HANDOFF.md Sec. 2 (Phase 2), origin/phase2 @ 214e0a1`
- **Adjacent Caveat / Limitation:** *"Quadro T2000 control (`95.87%`) differed by `-1.04 pp` from Phase 1 RTX 3050 (`96.91%`); root cause is unresolved due to missing Phase 1 package tags. Synthetic tests (`9 / 18 / 10`) used zero real patient scans."*
- **Static Text Equivalent & Screen-Reader Description:** Complete HTML table of Phase 2 subphases `2.1–2.7` + 3 tuning arms with rejection reasons and explicit ViT/CBAM non-existence notice.
- **Interaction / Control Behavior:** Filter toggle between *Subphases 2.1–2.7* and *Quadro T2000 Tuning Guardrails*.
- **Must NOT Be Inferred From Visual:** Do NOT infer `origin/phase2` trained `Swin-Tiny` (that happened later in Continuation Stage 13) or trained `CBAM` (`phase2_5` was a blocked protocol only), or that the `-1.04 pp` gap proves GPU hardware improves accuracy.

---

## Scene 05 — Base Paper `[6] P07` Literature Bridge & Six Recurring Gaps (`[Stage 05]`)

- **User Question Answered & Learning Objective:** *How does BrainScope-XAI relate to its base paper (`P07`) and the six recurring pitfalls across 20 peer-reviewed neuroimaging papers?* Keep paper-reported results strictly labeled as literature, clarify that `EfficientNetV2-B3` tied at `98% == 98%` in P07 Table 5, and show which of the six research gaps BrainScope partly addressed vs. could not resolve.
- **Exact Short On-Screen Copy:**
  - Heading: *"5. Literature Bridge (`P07`) & Six Methodological Gaps Across 20 Papers"*
  - Body: *"Base paper `[6] P07` (Salsabila et al., 2025) compared Original, HE, and CLAHE (`8×8, clip=2.0`) using EfficientNet-B3 (96% → 98%) and EfficientNetV2-B3 (98% on both Original and CLAHE) on 6,400 Kaggle images (80/10/10). These are P07 literature results—not BrainScope runs. Across 20 curated 2024–2026 papers, two data gaps remain unresolvable without new patient cohorts."*
- **Visual Objects & Sequence / State Changes:**
  1. Two-column **"Literature vs. BrainScope Boundaries"** comparison card: Left column tagged **`[Literature Evidence — P07 Salsabila 2025]`** (`EfficientNet-B3: 96% Orig / 91% HE / 98% CLAHE`; `EfficientNetV2-B3: 98% Orig == 98% CLAHE / 95% HE`, `80/10/10`, Qualitative Grad-CAM); Right column tagged **`[BrainScope Execution — ResNet-18]`** (`ResNet-18`, `70/15/15`, fixed seeds `17/42/2026`, `raw + ±5°` beat `CLAHE 1.5 + ±5°`).
  2. Interactive **Six Recurring Research-Gap Accordion / Matrix (`Gap 1` to `Gap 6`)** with honest color-coded status pills:
     - `Gap 1: Patient-level split leakage` -> **`Not Resolvable With Current Data`** (`[19] P19` Table 1 `p. 6`: `97.1%` high-risk vs `78.5%` low-risk; `[12] P13`; BrainScope: `0` patient IDs, `543` dHash flags).
     - `Gap 2: Absent external test` -> **`Not Resolvable With Current Data`** (`[19] P19`: `7/44 = 15.9%` ext val; `[15] R18`: `-5 to -8 pp` OASIS shift; BrainScope: `0` external scans).
     - `Gap 3: Non-comparable tasks/metrics` -> **`Partly Addressed`** (`[1] P01` Table 3 `98.91%` binary vs `84.37%` 3-class; BrainScope standardized 2D slice metrics, lacks clinical `CDR`).
     - `Gap 4: Pipeline confounding & shortcuts` -> **`Partly Addressed`** (`[20] R17`: binarized mask `~81.6%` Clever Hans shortcut; `[6] P07` V2-B3 tie; BrainScope isolated 2D factors & fixed PIL parity, lacks 3D masks).
     - `Gap 5: Imbalance & synthetic overfitting` -> **`Partly Addressed`** (`[11] P12` Table 6: real-only `88.67%` > GANs; `[12] P13` warns `50×` SMOTE overfitting; BrainScope uses train wCE + guardrails, `n=9` Mod test remains small).
     - `Gap 6: Overclaimed XAI & uncalibrated scores` -> **`Partly Addressed`** (`[19] P19` Table 3: `1/8 = 12.5%` clin XAI; `[15] R18` Dice `0.51–0.55`; `[18] R20`; BrainScope Stage 08 sanity + `uncalibrated_softmax`, lacks ROI masks & calibration cohort).
- **Object Classification:** `paper evidence` (`P07` PDF + `[11],[12],[15],[18],[19],[20]` corpus PDFs & `BrainScope-XAI-Final.pptx` Slide 5) + `verified artifact` (`six_gap_evidence_matrix.md`, `stage21_evidence_ledger.md`).
- **Fact / Metric & Ledger ID:** `CLM-22`, `CLM-23`, `CLM-24`, `CLM-25`, `CLM-26`, `CLM-27`.
- **Source Citation Shown to User:** `Salsabila et al. (2025) DOI 10.1016/j.jcmds.2025.100129 (Table 5 p. 9); Young et al. (2025) DOI 10.3390/diagnostics15182348 (Tables 1 & 3 pp. 6–7, 9); Cao et al. (2025); Tinauer et al. (2025); Wong et al. (2024); Coluzzi et al. (2025); BrainScope-XAI-Final.pptx Slide 5`
- **Adjacent Caveat / Limitation:** *"Reported literature numbers use different datasets, label sets, and 2D/3D units and are not directly comparable. BrainScope-XAI did NOT train EfficientNet-B3 or EfficientNetV2-B3, and two literature gaps (`patient IDs`, `external cohort`) remain unresolvable without new data."*
- **Static Text Equivalent & Screen-Reader Description:** Complete 6-row accessible HTML comparison table matching every gap to its primary citations, BrainScope implementation, status, and open prerequisite.
- **Interaction / Control Behavior:** Accordion / row selector expanding exact paper findings (`DOI + PDF page/table`) and BrainScope evidence paths; includes a clear banner repeating non-comparability of paper scores.
- **Must NOT Be Inferred From Visual:** Do NOT infer BrainScope ran `EfficientNet-B3`, that legacy survey stats (`14/20`, `11/20`, `17/20`, `85%`) are valid, that *Yagis 2021* discovered the `543` dHash clusters, or that BrainScope "overcame" patient leakage or external validation.

---

## Scene 06 — Schematic Input Transform & Class-Weighted ResNet-18 Training (`[Stage 04]`)

- **User Question Answered & Learning Objective:** *How does a 2D grayscale image actually pass through the frozen preprocessing contract, ResNet-18 residual blocks, training-only ±5° rotation, and 24.89× class-weighted loss?* Give non-ML clinicians and students a concrete visual walkthrough without touching patient MRIs or fabricating loss graphs.
- **Exact Short On-Screen Copy:**
  - Heading: *"6. Under the Hood (Schematic): Transform Contract & Weighted Training"*
  - Body: *"Every evaluated slice undergoes deterministic decoding (`GRAY` → `GRAY2RGB` → PIL bilinear `224×224` → `ToTensor` → ImageNet norm) before entering pretrained ResNet-18 (11.18M params; 4 residual stages → 7×7 map → GAP → 4-class linear head). Random ±5° rotation and inverse-frequency weights `[1.79, 24.89, 0.50, 0.71]` apply during training only."*
- **Visual Objects & Sequence / State Changes:**
  1. **Interactive Transform Step-Through (`Step A -> D`):** A strictly **schematic SVG wireframe brain silhouette** (geometric ovals/ventricle contours — zero real patient pixels!) passes cleanly through: (A) *8-bit Grayscale 128×128 (or uploaded PNG/JPG)* → (B) *3-Channel Replication (R=G=B)* → (C) *PIL Bilinear Resize 224×224* → (D) *ImageNet Z-Score Tensor `[3, 224, 224]`*.
  2. **Mode Switch (`Train Mode` vs `Deterministic Eval Mode`):** Toggling `Train Mode` animates subtle bounded `±5°` rotation wireframe (keeping valid tilt range visible and rejecting `±10°` warning badge) AND displays a proportional **`w_c` Penalty Scale** showing `Moderate (w=24.8889)` vs `Non-Demented (w=0.5000)` inside `CrossEntropyLoss`; toggling `Eval Mode` locks `0°` rotation and hides weights (`strictly deterministic`).
  3. **ResNet-18 Block Flow:** Stem → Stage 1–3 → `layer4[-1]` (`512 ch × 7×7`, labeled *"Grad-CAM hook point"*) → `AvgPool` (`512-d`) → `nn.Linear(512, 4)` → `Softmax(logits)` (**tagged `"Uncalibrated"`**).
- **Object Classification:** `schematic` (geometric SVG brain contour, block diagram, weight balance bar) + `verified artifact` (exact constants from `input_pipeline.py`, `resnet.py`, `stage18_test_protocol.json`).
- **Fact / Metric & Ledger ID:** `CLM-17`, `CLM-28`.
- **Source Citation Shown to User:** `src/inference/input_pipeline.py:8-40, src/models/resnet.py:6-12, stage18_test_protocol.json:47-67,106-116`
- **Adjacent Caveat / Limitation:** *"100% Schematic Visualization using synthetic geometric contours — no real patient MRI slice or live training loss curve is fabricated here. Inference normalization uses fixed ImageNet statistics and bilinear PIL resizing."*
- **Static Text Equivalent & Screen-Reader Description:** Linear unordered list of the exact transform calls, parameter count (`11,178,564`), class index order (`0..3`), and class weights `[1.7863, 24.8889, 0.5000, 0.7143]`.
- **Interaction / Control Behavior:** `Train vs Eval Mode` toggle, `Inspect Weighting` tooltip (`w_c = N_train / (4 * N_c)`), interactive `±5°` schematic slider capped visually at `[-5°, +5°]` (disabled when switched to `Eval Mode`). Zero real network calls.
- **Must NOT Be Inferred From Visual:** Do NOT infer real training epoch curves, learned anatomical shapes inside schematic outlines, or that Grad-CAM resolution is finer than `7×7`.

---

## Scene 07 — Continuation Stages 13–14: Architecture Challengers & Rejected Intensity Jitter (`[Stage 06]`)

- **User Question Answered & Learning Objective:** *Were alternative architectures (`EfficientNet-B0`, `Swin-Tiny`) or intensity jitter tested later, and why were they rejected?* Clarify that Stage 13–14 ran later on `RTX 3050` (not in `origin/phase2`), explain why `ResNet-18` stayed champion over `Swin-Tiny`, and show how multi-seed guardrails stopped `bcg06`.
- **Exact Short On-Screen Copy:**
  - Heading: *"7. Later Continuation (Stages 13–14): Testing Other Backbones & Jitter"*
  - Body: *"Separate from Phase 2, Stage 13 compared ResNet-18 (2,791/2,880 = 96.91% val) against EfficientNet-B0 (95.17%) and torchvision Swin-Tiny (73.23%) under the identical 8-epoch CNN schedule—retaining ResNet-18. Stage 14 tested ±6% brightness/contrast/gamma jitter (`97.05%` Acc) and rejected it after Macro-F1 fell (`97.42%`) and two seeds tripped class-recall guardrails."*
- **Visual Objects & Sequence / State Changes:**
  1. Three-backbone validation comparison chart (labeled **`Continuation Stage 13 — Repeatedly Reused Validation (Exploratory)`**): `ResNet-18 (11.18M): 2,791/2,880 = 96.91% ± 1.11 pp [RETAINED]`; `EfficientNet-B0 (4.01M): 2,741/2,880 = 95.17% ± 1.10 pp [NOT PROMOTED]`; `Swin-Tiny torchvision (27.52M): 2,109/2,880 = 73.23% ± 10.07 pp, Mod 22/30 [NOT PROMOTED]`.
  2. Guardrail Inspection Drawer for Stage 14 (`candA_raw_rot5_bcg06`): shows why `97.05%` overall accuracy failed promotion (`Seed 17 Very Mild -2.68 pp`, `Seed 42 Mild -3.73 pp`, `Mod F1 -4.76 pp`) plus `MixUp: Excluded / Not Run (0 corpus support)`.
- **Object Classification:** `verified artifact` (`stage13_architecture_comparison_report.md`, `stage14_augmentation_ablation_report.md`) + `schematic` (comparison bar layout).
- **Fact / Metric & Ledger ID:** `CLM-09`, `CLM-10`.
- **Source Citation Shown to User:** `stage13_architecture_comparison_report.md, stage14_augmentation_ablation_report.md (RTX 3050, test_partition_loaded=false)`
- **Adjacent Caveat / Limitation:** *"Exploratory validation only (`test` unread). `timm` was absent so `Swin-Tiny` ran under the short 8-epoch CNN Adam recipe rather than transformer-tuned pretraining; these runs are NOT Sarthak's Phase 2 branch."*
- **Static Text Equivalent & Screen-Reader Description:** HTML comparison tables listing architecture, parameter count, pooled `k/2,880`, Macro-F1, Moderate `k/30`, and rejection decision.
- **Interaction / Control Behavior:** Switch tabs cleanly between `Stage 13 Architectures` and `Stage 14 BCG Jitter`; click guardrail badge to read exact per-seed recall deltas.
- **Must NOT Be Inferred From Visual:** Do NOT infer transformers generally perform poorly when properly pre-trained/warmed, do NOT confuse `EfficientNet-B0` with `P07`'s `EfficientNet-B3/V2-B3`, and do NOT attribute Stage 13 `Swin-Tiny` to Phase 2.

---

## Scene 08 — Continuation Stage 15: Optimization & 3-Seed Softmax Ensemble (`[Stage 06]`)

- **User Question Answered & Learning Objective:** *Where did the 99.58% validation score come from, and what does "three-seed softmax ensemble" actually mean?* Demystify how `AdamW + warmup/cosine` + `min val_loss` selection lifted single-seed ResNet-18, why weighted label smoothing failed, and how three seeds of the **same** architecture combine by averaging probability vectors.
- **Exact Short On-Screen Copy:**
  - Heading: *"8. Stage 15: Optimizer Upgrade & Three-Seed Probability Averaging"*
  - Body: *"Switching epoch selection to `min val_loss`, `AdamW + warm-up/cosine` (`armA`) lifted ResNet-18 3-seed validation mean to `2,847/2,880` (`98.85% ± 0.38 pp`), while label smoothing `0.05` collapsed Moderate precision (`20–22%`). Averaging the softmax vectors of `armA` seeds `17`, `42`, and `2026` reached **`956/960` (`99.58%`)** on validation."*
- **Visual Objects & Sequence / State Changes:**
  1. Three-arm Stage 15 table (`ctrl_valloss 96.77%`, `armB_ls005 94.13% [REJECTED — Mod F1 0.33–0.36]`, `armA_adamw_cosine 98.85% [PROMOTED]`).
  2. **Schematic Ensemble Math Visualizer:** Shows **three instances of the exact same `ResNet-18` backbone** tagged clearly `Seed 17 (ep 8, 953/960 = 99.27%)`, `Seed 42 (ep 7, 948/960 = 98.75%)`, `Seed 2026 (ep 8, 946/960 = 98.54%)` outputting 4-bar softmax vectors `p_17`, `p_42`, `p_2026`, flowing into `(p_17 + p_42 + p_2026) / 3` → `argmax` → **`956/960 = 99.58%` (`4` errors, Exploratory Validation)**.
- **Object Classification:** `verified artifact` (`stage15_optimization_and_ensemble_report.md`, `stage15_comparison_summary.json`) + `schematic` (vector-averaging flow diagram with verified numbers).
- **Fact / Metric & Ledger ID:** `CLM-11`, `CLM-12`.
- **Source Citation Shown to User:** `stage15_optimization_and_ensemble_report.md, stage15_comparison_summary.json (n=960 validation, repeatedly reused)`
- **Adjacent Caveat / Limitation:** *"Important: This is one architecture (`ResNet-18`) averaged across 3 random seeds via arithmetic mean of softmax probabilities (not 3 different model families and not majority voting). `99.58%` was measured on the repeatedly reused 960-image validation split (`exploratory`)."*
- **Static Text Equivalent & Screen-Reader Description:** Accessible breakdown of all 3 arms, individual seed counts (`953/960`, `948/960`, `946/960`), and exact ensemble validation confusion matrix `[[133,0,1,0],[0,10,0,0],[0,0,479,1],[0,0,2,334]]`.
- **Interaction / Control Behavior:** Toggle highlighting *Why `armB_ls005` failed* (`24.89×` Moderate weight × `0.05` smooth targets caused 12–40 Moderate false positives/seed) vs *Why `3` seeds average probabilities*.
- **Must NOT Be Inferred From Visual:** Do NOT infer `99.58%` is test accuracy, Phase 1 validation, or multi-architecture diversity.

---

## Scene 09 — Final Results: Frozen Stage 15/18 Ensemble & Deployment Reality (`[Stage 06]`)

- **User Question Answered & Learning Objective:** *What is the single finalized performance summary, how do validation and internal test differ, and what code branch serves what today?* Present one uncluttered, crystal-clear final scoreboard keeping `99.58%` validation and `99.06%` previously consulted internal test permanently separated, with branch/clean-clone caveats up front.
- **Exact Short On-Screen Copy:**
  - Heading: *"Final Verified Results: Stage 15 Three-Seed ResNet-18 Ensemble"*
  - Sub-banner: *"Best current image-level candidate — evidence limited to repeatedly reused validation and previously consulted internal test (`0` external clinical scans)."*
  - Key Cards:
    - **Exploratory Validation (`Stage 15`):** `956 / 960 (99.58%)` | Macro-F1 `99.69%` | Moderate `10/10` (`n=10`) *(Repeatedly used development split)*
    - **Previously Consulted Internal Test (`Stage 18` one-time pass):** **`951 / 960 (99.06%)`** | 95% Image-Level Wilson CI **`[98.23%, 99.51%]`** | Macro-F1 `97.80%` | BalAcc `99.06%` | Moderate **`9/9` recall (`100.0%`), `9/10` precision (`90.00%`), `94.74%` F1** | NLL `0.0406`, Brier `0.0162` *(Uncalibrated; same frozen model as Stage 15)*
    - **External Clinical Evaluation:** **`0 / 0`** (`external_clinical_validation = false`) | **Probability Calibration:** **`Not Fitted`** (`calibrator_fitted = false`)
- **Visual Objects & Sequence / State Changes:**
  1. Twin separated KPI cards (`Validation 956/960 = 99.58%` vs `Previously Consulted Internal Test 951/960 = 99.06%`), visually separated with a hairline divider reading *"Identical frozen checkpoints — different split histories (`-0.52 pp` Acc; never combine)"*.
  2. Crisp `4 × 4` Stage 18 Internal-Test Confusion Matrix (`[[132,1,2,0],[0,9,0,0],[2,0,477,1],[1,0,2,333]]`) with per-class precision/recall (`k/n`) and highlighted warning callout next to `Moderate Demented`: **`Only 9 test images; 1 FP lowers precision to 9/10 (90.0%); 1 missed image would cut recall by 11.1 pp`**.
  3. **Branch & Clean-Clone Reality Card:** Exact mini-table comparing `main (4bcbcb6: legacy 94.38% baseline)`, `stage11-selected-backend (ed6c9cb: single 97.50% Seed 17)`, and `final-main / stage20 (ae476db: Stage 15 ensemble backend — clean clones fail closed HTTP 503 until 3 local .pth weights are staged)`.
- **Object Classification:** `verified artifact` (`stage17_freeze_report.md`, `stage18_test_evaluation_report.md`, `stage19_final_model_card_and_report.md`, `README.md`, `src/inference/pipeline.py`).
- **Fact / Metric & Ledger ID:** `CLM-02`, `CLM-04`, `CLM-12`, `CLM-13`, `CLM-14`, `CLM-16`.
- **Source Citation Shown to User:** `stage18_test_evaluation_report.md, stage19_final_model_card_and_report.md, stage18_test_protocol.json (SHA 5b4232bd...)`
- **Adjacent Caveat / Limitation:** *"99.06% (never 99.08%) is an image-level internal score on a previously consulted split lacking patient/exam IDs. Does not prove patient-level generalization, clinical sensitivity, or external scanner performance (CLAIM 2024 internal vs external distinction)."*
- **Static Text Equivalent & Screen-Reader Description:** Complete accessible HTML metrics table + per-class table (`Mild`, `Moderate`, `Non`, `Very Mild` with `k/n`) + branch status table.
- **Interaction / Control Behavior:** Toggle between `Per-Class Test Table (k/n)` and `SHA-256 Checkpoint Manifests (acc928d2 / 1d21e2a4 / f1400738)`; clickable link to review Stage 01–08 Story if user wants historical `97.50%` context.
- **Must NOT Be Inferred From Visual:** Must NEVER infer `99.08%`, untouched external holdout, patient-level CIs, calibrated confidence, or claim `"CLAIM 2024 Certified/Compliant"` badge.

---

## Scene 10 — Present Scan Analysis Workspace (`[Stage 07]`)

- **User Question Answered & Learning Objective:** *How can a user test one 2D axial MRI image safely using the frozen Stage 15 ensemble, and what do the uncalibrated scores mean?* Provide a clean, clinician-respecting, initially empty upload workflow wired to real API readiness (`/api/health`), fail-closed errors, and unambiguous research-only copy.
- **Exact Short On-Screen Copy:**
  - Heading: *"2D Axial MRI Slice Analysis (Research Prototype)"*
  - Empty Upload Prompt: *"Drop a 2D axial brain MRI image (PNG, JPG, or JPEG; ≤ 10 MiB, ≤ 16 MP). Patient DICOM/NIfTI volumes and 3D scans are not supported."*
  - Disclaimers: *"Outputs are uncalibrated softmax scores across four dataset labels on single 2D slices (`calibrator_fitted = false`). Not for clinical diagnosis, screening, triage, or treatment."*
- **Visual Objects & Sequence / State Changes:**
  1. **Live Top Status Pill** driven strictly by real `/api/health`: if `engine_ready && ensemble_loaded` -> green `"Ensemble Ready (${device.toUpperCase()} • Verified 3-Seed SHA-256)"`; if `!engine_ready` (e.g. missing `.pth` weights -> `503`) -> red alert banner `"Ensemble Unavailable: ${ensemble_error} — Model weights required; no single-model fallback"` and Analyze button remains disabled.
  2. **Clean Empty Upload Dock** (zero preselected scan, zero labeled quick-sample gallery chips in the doctor-facing flow, zero `"Standard Test Cohort"`, zero `TEST_IMAGES_FOR_PRESENTATION/` hint, zero `"Open Disk Runs"` debug button).
  3. **In-Flight Honest Status** during `POST /api/analyze`: indeterminate spinner reading *"Running deterministic Stage 15 3-seed ensemble inference on server..."* (zero fake 400ms multi-architecture step timers).
  4. **Singular Primary Ensemble Output Card:** Displays `predicted_class` (*Top Dataset Category*), `confidence_pct%` (**prominently badged `"Uncalibrated Softmax (%)"`**), 4 horizontal score bars (`Mild`, `Moderate`, `Non`, `Very Mild`) summing to 100%, metadata (`ensemble_method = mean_softmax_probabilities`, `seeds = [17, 42, 2026]`, `run_id`), and CTA *"Inspect Attribution (Scene 11)"*. (Any PDF download button is labeled *"Download Research Run PDF"* ONLY if Stage 07 verifies `report_generator.py` caveats are safe/accurate; otherwise flagged/gated.)
  5. **Collapsed Secondary `"Archived Non-Voting Reference Check"` Expander:** Hidden by default; if expanded and `agreement.voting_enabled === false`, displays archived `HE` and `CLAHE` outputs strictly flagged **`"Non-Voting Historical Reference Only (accuracy = Unverified; excluded from prediction)"`**. Removes green `"UNANIMOUS CONSENSUS (3/3)"` banner completely.
- **Object Classification:** `verified artifact` (live FastAPI JSON from `/api/health` and `/api/analyze`).
- **Fact / Metric & Ledger ID:** `CLM-14`, `CLM-16`, `CLM-17`, `CLM-18`, `CLM-19`, `CLM-20`, `CLM-21`.
- **Source Citation Shown to User:** `Stage 15 3-Seed Ensemble API (/api/health, /api/analyze); Stage 20 fail-closed contract`
- **Adjacent Caveat / Limitation:** *"Local disk storage note: Analysis files save locally under `results/app_runs/{run_id}` and up to 25 runs stay in server memory (no remote upload; no server delete-run endpoint exists)."*
- **Static Text Equivalent & Screen-Reader Description:** Standard labeled `<input type="file">`, `aria-live="polite"` status region announcing health failures, analysis start/completion, and accessible score table alongside visual bars.
- **Interaction / Control Behavior:** Selecting a new scan or clicking `Clear Scan` immediately wipes prior `currentAnalysisResult`, DOM prediction cards, and Scene 11 Grad-CAM images so stale predictions can NEVER appear beside a new file (`00A_CURRENT_WEBSITE_AUDIT.md`).
- **Must NOT Be Inferred From Visual:** Must NEVER infer clinical diagnosis, calibrated probability, DICOM/3D volume compatibility, consensus voting among 3 models, or test-cohort validation samples.

---

## Scene 11 — Present Grad-CAM Exploratory Attribution Studio (`[Stage 08]`)

- **User Question Answered & Learning Objective:** *Which spatial areas influenced the Stage 15 ensemble's top predicted label, and what are Grad-CAM's verified methodological limits?* Replace the misleading 3-way anatomical diagnostic studio with a single honest progression (`Original -> Prepared 224×224 -> Stage 15 Layer-4 Grad-CAM`) grounded in Stage 08 sanity checks.
- **Exact Short On-Screen Copy:**
  - Heading: *"Exploratory Model Attribution (`layer4[-1]` 7×7 Grad-CAM)"*
  - Subtitle: *"Visualizes the spatial mean of the 3 seeds' Grad-CAM maps for the top predicted class. Because no ground-truth anatomical ROI masks exist (`Stage 08`), this is coarse model-evidence inspection only—not anatomical localization."*
- **Visual Objects & Sequence / State Changes:**
  1. Three synchronized panels fed strictly from verified API fields for `models.baseline`:
     - **Panel 1 (`Original Uploaded Slice`):** `preprocessing.original.raw_b64` (actual uploaded image before pipeline transform). *(Never labeled "Grad-CAM before preprocessing".)*
     - **Panel 2 (`Prepared Model Input 224×224`):** `models.baseline.visualizations.preprocessed_b64` (showing exact grayscale→RGB BILINEAR 224×224 view prior to ImageNet norm).
     - **Panel 3 (`Ensemble Layer-4 Attribution`):** Switchable strictly between **2 working modes** returning real API images: **`60/40 Overlay`** (`overlay_b64`) and **`Heatmap Only (7×7 upsampled)`** (`heatmap_b64`). *(Removes dead `"Full Pipeline"` quad button and misleading `"Preprocessed"` tri-filter toggle.)*
  2. **Stage 08 Methodological Reality Strip** right beneath the 3 panels summarizing verified sanity checks (`0` dangling hooks; logit target-switch `mean r = -0.1223`; top-block rand `0.1626`; full rand `3/8 NaN` empty-ReLU maps; cross-input FOV overlap `mean r = 0.6826`; `0` ROI masks).
  3. **Optional Collapsed `"Non-Voting Archived HE / CLAHE Visuals"` Accordion:** Shown only if `he`/`clahe` succeeded without errors in `data.models`, labeled strictly as unlinked archival preprocessing comparisons without anatomical biomarker claims.
- **Object Classification:** `verified artifact` (`models.baseline.visualizations.*` from `/api/analyze`, `gradcam.py`, `pipeline.py:428-445`, `stage08_gradcam_method_report.md`).
- **Fact / Metric & Ledger ID:** `CLM-15`, `CLM-21`.
- **Source Citation Shown to User:** `src/explainability/gradcam.py, src/inference/pipeline.py:428-445, stage08_gradcam_method_report.md`
- **Adjacent Caveat / Limitation:** *"Coarse 7×7 spatial map upsampled to 224×224 and min-max normalized per scan. Does not measure hippocampal atrophy, ventricular volume, Dice/IoU overlap, or clinical biomarker localization."*
- **Static Text Equivalent & Screen-Reader Description:** Accessible image `alt` descriptions specifying `Original input scan`, `Resized 224x224 grayscale-RGB input`, and `Exploratory Stage 15 Grad-CAM overlay for predicted class <class>`, plus full text list of Stage 08 sanity metrics.
- **Interaction / Control Behavior:** Two mode buttons (`Overlay` | `Heatmap Only`), optional modal zoom showing clear disclaimer caption (`"Exploratory 7×7 Grad-CAM — Uncalibrated Softmax <pct>%"`), and synchronized empty state until a user scan completes.
- **Must NOT Be Inferred From Visual:** Must NEVER infer clinical pathology biomarkers (*"hippocampal shrinkage"*, *"ventricular enlargement"*), *"Sharp Anatomical Focus on CLAHE"*, or *"Background Noise Blowout"* on user scans without ROI proof.

---

## Scene 12 — Optional Secondary Literature Corpus Explorer (`[Stage 09]`)

- **User Question Answered & Learning Objective:** *Where can reviewers or students quickly look up the 20 curated references, citations, DOIs, and methodological limits locally without affecting scan analysis?* Provide a lightweight, offline, strictly secondary reference drawer/view sourced from local corpus JSON/Markdown.
- **Exact Short On-Screen Copy:**
  - Heading: *"Optional Reference Library: 20 Curated AD MRI Studies (2024–2026)"*
  - Status Banner: *"Optional offline lookup grounded solely in verified local project records (`Research Papers/` & `claim_ledger.md`). No external web or LLM API calls; does not provide medical advice or live scan interpretation."*
- **Visual Objects & Sequence / State Changes:**
  1. Compact searchable/filterable **Topic Filter (`Topic 1: Classification [4]`, `Topic 2: Preprocessing [5]`, `Topic 3: Aug/Imbalance [4]`, `Topic 4: XAI [5]`, `Topic 5: Leakage/Reliability [2]`)** over static embedded verified metadata of `[1]–[20]`.
  2. Each paper card shows Citation, Year, Journal, DOI, Dataset/Split note, Key Result (`e.g. Table 1 / Table 5`), and Explicit Caveat from `FINAL_20_TOPIC_REVIEW.md` / `PPT3_COMPARISON_TABLES.md`.
  3. Explicit Local Assistant Readiness Disclosure: If no verified local assistant endpoint exists in `src/api/app.py`, keeps deterministic offline keyword/topic filtering only (never invokes external chat APIs or assumes Ollama Python bindings are active).
- **Object Classification:** `paper evidence` (`PPT_REFERENCES_FINAL_ORDER.json`, `FINAL_20_TOPIC_REVIEW.md`, `PPT3_COMPARISON_TABLES.md`) + `verified artifact` (host dependency check).
- **Fact / Metric & Ledger ID:** `CLM-22`–`CLM-25`, `CLM-29`.
- **Source Citation Shown to User:** `PPT_REFERENCES_FINAL_ORDER.json, FINAL_20_TOPIC_REVIEW.md, PPT3_COMPARISON_TABLES.md, twenty_paper_evidence_table.md`
- **Adjacent Caveat / Limitation:** *"All 20 papers evaluate heterogeneous cohorts, labels (2/3/4-class), and 2D/3D protocols and must not be ranked directly. Local LLM chat runtime is not active in the backend; deterministic offline filtering is used."*
- **Static Text Equivalent & Screen-Reader Description:** Filterable semantic `<dl>` / `<table>` list of the 20 papers with accessible filter `<button>`s and search `<input>`.
- **Interaction / Control Behavior:** Instant client-side search/filter across author, title, topic, DOI, and caveat; secondary toggle/drawer never blocks initial load or scan analysis.
- **Must NOT Be Inferred From Visual:** Must NEVER infer live LLM clinical Q&A, cloud search, that 20 papers share one benchmark split, or that literature accuracy claims apply to BrainScope-XAI.
