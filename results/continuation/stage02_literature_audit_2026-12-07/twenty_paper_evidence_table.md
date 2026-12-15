# Stage 02 Literature Audit: 20-Paper Primary-Text Evidence Extraction Table

- **Audit Date:** 2026-12-07
- **Corpus Audited:** All 20 primary PDFs in `C:\SHARAN PROJECTS\mini proj\Research Papers\` indexed by `final-20-index.json` and ordered `[1]`–`[20]` by `PPT_REFERENCES_FINAL_ORDER.json` (16 retained papers + 4 replacement papers `R17–R20` replacing set-aside `P02, P08, P09, O01`).
- **Rule of Evidence:** Every metric, split, sample unit, preprocessing step, and author-stated limitation was verified directly against extracted full-text PDFs (no reliance on abstracts or slide decks when methods/results/limitations pages exist). Reviewer inferences are explicitly separated from author-stated limitations.

---

## 1. Corpus Reconciliation Notes (Legacy PDF vs. Supplied 20-Paper Set & Base CLAHE Verification)

### A. Discrepancy Between `BrainX-XAI_Phase1.pdf` (pp. 7–8) and Supplied 20-Paper Index
- `BrainX-XAI_Phase1.pdf` (pp. 7–8) displays a different legacy 20-citation list (*Yagis 2021*, *De Fauw 2018*, *Selvaraju 2017*, *Dosovitskiy 2021*, *Liu 2021*, *Wen 2020*, etc.) paired with unverified prevalence claims (`"14/20"`, `"11/20"`, `"17/20"`, `"85%"`). As documented in `origin/phase2:results/continuation/phase2_1_study_definition_20261127/claim_ledger.md` (`Claim #16`), those prevalence counts lack primary-text extraction and must **not** be repeated or treated as verified.
- The canonical 20-paper literature set supplied in `Research Papers/` (`final-20-index.json`, `FINAL_20_TOPIC_INDEX.csv`, `PPT_REFERENCES_FINAL_ORDER.json`) consists of **20 peer-reviewed 2024–2026 papers** grouped into five topics:
  - **Topic 1 — MRI Classification & CNN/Transformer Backbones (4):** `[1] P01`, `[2] P04`, `[3] P05`, `[4] R19`
  - **Topic 2 — Preprocessing, Filtering & CLAHE Effects (5):** `[5] P03`, `[6] P07` *(Base Paper)*, `[7] P10`, `[8] P17`, `[9] P11`
  - **Topic 3 — Data Augmentation, GANs & Class Imbalance (4):** `[10] P06`, `[11] P12`, `[12] P13`, `[13] P14`
  - **Topic 4 — Explainable AI (Grad-CAM / Attribution / Clinical Validation) (5):** `[14] P15`, `[15] R18`, `[16] P16`, `[17] P18`, `[18] R20`
  - **Topic 5 — Data Leakage, Shortcut Learning & Benchmark Bias (2):** `[19] P19` *(Scoping Review)*, `[20] R17` *(Skull-Stripping Shortcut Study)*
- Primary methodological anchors outside the 20 PDFs verified separately: **Yagis et al. (2021)** (*Sci. Rep.*, DOI `10.1038/s41598-021-01681-w`, showing ~29–30pp accuracy inflation on ADNI/OASIS and ~96% vs 50% on random labels under slice-level splitting) and **Selvaraju et al. (2017)** (*Grad-CAM*, ICCV 2017, establishing Grad-CAM as a coarse gradient-weighted class-discriminative localization map over final conv features).

### B. Full-Text Verification of Base Paper `[6] P07` (CLAHE vs. Abstract Headline)
- **Abstract claim (`P07`, p. 1):** Highlights *"CLAHE + EfficientNetV2-B3"* achieving 99% precision, 99% F1-score, 98% recall, and 98% accuracy.
- **Full-text Table 5 (`P07`, p. 9):** Actually reports **`EfficientNetV2-B3` achieves 98% accuracy on BOTH `Original` (Precision 0.97, Recall 0.97, F1 0.97) AND `CLAHE` (Precision 0.99, Recall 0.98, F1 0.99)**, and 95% on `HE`. Meanwhile, **`EfficientNet-B3` improves from 96% (`Original`) to 98% (`CLAHE`)** and drops to 91% (`HE`). For `EfficientNetV2-B3`, Moderate Demented recall rises from `0.90` (`Original`) to `1.00` (`CLAHE`) on the 10% test split (640 images total; Moderate total cohort = 64, so 10% ≈ 6–7 test images). Therefore, CLAHE did **not** increase `EfficientNetV2-B3` accuracy (`98% == 98%`), and the single-split Moderate improvement reflects a tiny minority denominator (~6–7 images) alongside an 80/10/10 image-level Kaggle split without established subject separation.

---

## 2. Per-Paper Evidence Extraction (`[1]`–`[20]`)

### `[1] P01` — Chen et al. (2024) | Topic 1
- **Citation & DOI:** Chen, Y., Wang, L., Ding, B., Shi, J., Wen, T., Huang, J. and Ye, Y., "Automated Alzheimer's disease classification using deep learning models with Soft-NMS and improved ResNet50 integration", *Journal of Radiation Research and Applied Sciences*, Vol. 17, Art. no. 100782, 2024. DOI: `10.1016/j.jrras.2023.100782`.
- **Disease / Task & Label Definitions:** 3 binary tasks (`AD vs CN`, `AD vs MCI`, `MCI vs CN`) and 1 three-class task (`AD vs CN vs MCI`). Subject groups defined per ADNI1 (`p. 6`, Table 2 CDR scores reported).
- **Dataset & Sample Unit:** ADNI1 (`406 subjects`: 185 CN, 106 MCI, 115 AD; `p. 6`). Sample unit: **multi-axis 2D slices / cropped 3D orientations** (axial, coronal, sagittal; dimensions `192×192` or `192×192×168`, `pp. 6–7`).
- **Partition Unit & Ratio:** `80:20` train/validation split (`p. 5`). Partition unit (whether strictly grouped by subject ID vs pooled slice/annotation boxes): **not established** in text; no separate held-out test set distinction reported alongside validation.
- **External-Test Status:** **None** (internal ADNI1 only).
- **Model(s):** Improved Faster R-CNN (Soft-NMS) + Improved ResNet-50 + Bi-GRU (`pp. 4–5`, Table 1 `p. 4`).
- **Preprocessing:** Brain tissue segmentation (WM, GM, CSF), contrast enhancement & standardization (`pp. 3, 6`).
- **Augmentation & Balancing:** Online geometric augmentation **not reported**; background-exclusion Dice/region loss used for segmentation imbalance (`p. 6`).
- **Exact Metrics & Context:** Table 3 (`p. 7`, internal ADNI1 `80:20` validation): `AD vs CN` Acc **98.91%** (Prec 98.15%, Sens 98.79%, Spec 97.96%); `AD vs MCI` Acc **94.54%** (Prec 93.89%, Sens 93.53%, Spec 92.81%); `MCI vs CN` Acc **92.80%** (Prec 91.83%, Sens 90.85%, Spec 91.71%); `AD vs CN vs MCI` Acc **84.37%** (Prec 85.07%, Sens 83.50%, Spec 87.98%).
- **Author-Stated Limitations:** Data availability constraints and cost/burden of manual ROI annotation (`pp. 2, 9`).
- **Reviewer-Inferred Limitations:** (1) Split described only as `80:20` train/val without a separate untouched test set; (2) subject-level grouping of the three orientations/slices is not explicitly established; (3) multi-class accuracy drops markedly (`84.37%`) compared to binary `AD vs CN` (`98.91%`).
- **PDF Citations:** Abstract (`p. 1`), Methods/Split (`pp. 4–6`, Fig. 2, Table 1), Dataset (`p. 6`, Table 2), Results (`pp. 7–8`, Tables 3–5), Discussion/Conclusion (`p. 9`).

---

### `[2] P04` — Komal et al. (2025) | Topic 1
- **Citation & DOI:** Komal, R., Dhavakumar, P., Rahul, K., Jaswanth, B. and Preeth, R., "Hybrid deep learning framework for magnetic resonance imaging-based classification of Alzheimer's disease", *Brain Network Disorders*, Vol. 1, pp. 239-249, 2025. DOI: `10.1016/j.bnd.2025.06.002`.
- **Disease / Task & Label Definitions:** Binary classification (`Demented` vs `Non-Demented`, `pp. 4–6`).
- **Dataset & Sample Unit:** Two separate datasets evaluated with separate pipelines (`pp. 4–6`): OASIS-1 (`235 QC sessions`, **2D central axial slices**) and OASIS-2 (`150 subjects, 373 sessions`, **3D MRI volumes**).
- **Partition Unit & Ratio:** `80:10:10` train/val/test on OASIS-1 (`p. 6`); `70:10:20` train/val/test on OASIS-2 (`p. 6`). Subject-level separation across OASIS-2 multi-session longitudinal scans: **not established**.
- **External-Test Status:** **None** (each model tested only on its own internal OASIS split; no cross-dataset evaluation).
- **Model(s):** 2D DenseNet-121 + Transformer (OASIS-1); 3D DenseNet + Self-Attention (`3D-DenseSA`, OASIS-2, `p. 8`).
- **Preprocessing:** N4/bias-field correction, intensity normalization, skull stripping, slice/volume resizing (`pp. 5–6`).
- **Augmentation & Balancing:** CutMix, random affine/intensity transformations (`pp. 6, 9`); explicit class-balancing method **not reported**.
- **Exact Metrics & Context:** Table 1 (`p. 8`, internal test splits): OASIS-1 (2D DenseNet-121 + Transformer): Acc **91.67%**, Prec 100.00%, Sens 85.71%, F1 92.31%. OASIS-2 (`3D-DenseSA`): Acc **97.33%** vs `DenseTrans3D` 94.67%, `DenseNet3D-TELM` 91.33%, `3D-CBAM-ResNet` 88.00%.
- **Author-Stated Limitations:** Authors explicitly state (`pp. 9–10`) that CutMix and intensity histogram correction can constrain generalization across anatomical variations; 3D ViT/Transformer hybrids incur high compute and data requirements; and *"future work will focus on systematically analyzing the individual contributions of model components such as attention mechanisms and augmentation strategies"* (`p. 9`).
- **Reviewer-Inferred Limitations:** Cannot isolate 2D vs 3D or attention effects cleanly because OASIS-1 and OASIS-2 differ in sample size, sample unit (slice vs 3D volume), backbone, and split ratio (`80/10/10` vs `70/10/20`).
- **PDF Citations:** Datasets/Splits (`pp. 4–6`), Hyperparameters (`p. 7`), Results & Table 1 (`p. 8`), Discussion/Limitations (`pp. 9–10`).

---

### `[3] P05` — Mousavi et al. (2025) | Topic 1
- **Citation & DOI:** Mousavi, S. M., Moulaei, K. and Ahmadian, L., "Classifying and diagnosing Alzheimer's disease with deep learning using 6735 brain MRI images", *Scientific Reports*, Vol. 15, Art. no. 22721, 2025. DOI: `10.1038/s41598-025-08092-1`.
- **Disease / Task & Label Definitions:** 4-class classification: `Non-Demented`, `Very Mild Demented`, `Mild Demented`, `Moderate Demented` (`p. 4`).
- **Dataset & Sample Unit:** Kaggle "Alzheimer MRI Preprocessed Dataset" (`6,735` structural 2D MRI images, `pp. 3, 10`). Sample unit: **2D image**.
- **Partition Unit & Ratio:** Random **image-level** split after preprocessing (`p. 3`): `4,712` train (`~70%`), `671` val (`~10%`), `1,352` test (`~20%`). Subject-level separation: **absent** (Kaggle slice dataset lacks patient IDs).
- **External-Test Status:** **None** (single Kaggle internal test set).
- **Model(s):** Pretrained `InceptionResNetV2` (56.96M params), `Xception` (15.40M), `VGG19` (21.60M), `VGG16` (16.29M) (`p. 6`, Table 2).
- **Preprocessing:** Resize, RGB-to-grayscale conversion (`p. 3`).
- **Augmentation & Balancing:** Geometric augmentations (rotations, flips, shifts) applied to **training set only** (test set left unchanged, `p. 3`). Explicit synthetic balancing/class weights: **not reported**.
- **Exact Metrics & Context:** Tables 3–4 (`pp. 7–8`, Kaggle internal test `n=1,352`): `InceptionResNetV2` Acc **98.52%** (Prec 99.0%, Rec 99.0%, F1 99.0%), `Xception` 96.89%, `VGG19` 93.56%, `VGG16` 89.20%. Per-class Table 4 (`p. 8`): `Moderate Demented` scores 100/100/100 across all 4 models, whereas `Very Mild Demented` varies (`VGG16` 76% F1, `VGG19` 86% F1, `Xception` 93% F1, `InceptionResNetV2` 97% F1).
- **Author-Stated Limitations:** Authors explicitly state (`p. 10`) that reliance on the single 6,735-image Kaggle preprocessed dataset limits generalizability to other datasets/populations due to dataset-specific biases.
- **Reviewer-Inferred Limitations:** (1) Random image-level splitting on slice-based Kaggle data cannot prevent same-subject slices across train/test; (2) perfect `100%` metrics on `Moderate Demented` occur on a very small minority class without patient-independent confirmation.
- **PDF Citations:** Split/Prep/Aug (`p. 3`), Models & Table 2 (`pp. 4–6`), Results & Tables 3–4 (`pp. 7–8`), Limitations (`p. 10`).

---

### `[4] R19` — Desai et al. (2026) | Topic 1
- **Citation & DOI:** Desai, V. C., Shetty, S., Sujithra, T. and Manoj, T., "Classification of Alzheimer's disease using advanced deep learning and ensemble techniques", *Soft Computing*, Vol. 30, pp. 691-711, 2026. DOI: `10.1007/s00500-025-10953-w`.
- **Disease / Task & Label Definitions:** 4-class staging (`Non-Demented`, `Very Mild Dementia`, `Mild Dementia`, `Moderate Dementia`).
- **Dataset & Sample Unit:** OASIS-1 convenience mirror (`~86,437` raw 2D slices: 67,200 ND, 13,700 VMD, 5,002 Mild, 488 Mod), curated into a **`3,600`-slice** subset (`900/class`, `p. 4`). Sample unit: **2D axial T1 MRI slice**.
- **Partition Unit & Ratio:** `80:10:10` slice-level split via `split-folders` (`pp. 4–5`), performed **after** downsampling majority classes and upsampling `Moderate Dementia` (`±10°` rotation, horizontal/vertical flips). Subject-level separation: **absent/unclear** (no patient IDs enforced).
- **External-Test Status:** **None**.
- **Model(s):** `MobileViT-Small` vs CNN & Attention-based Ensembles (`Attention-F1 Ensemble`, `Attention-Composite Ensemble`, `pp. 16–18`).
- **Preprocessing:** CLAHE + sharpening (`p. 4–5`, Fig. 1).
- **Augmentation & Balancing:** Upsampling minority (`Moderate`) and downsampling majorities to `900/class` (`3,600` total) **before splitting** (`p. 4`).
- **Exact Metrics & Context:** Tables 5–7 (`pp. 16–18`, curated `3,600`-slice 10% test set): `Attention-F1 Ensemble` Macro-F1 **0.9492** (`Acc=0.9448`); `Attention-Composite` F1 **0.9224**; `MobileViT-Small` Test Acc **92.5%**, Macro-F1 **0.927** (`n=308` test slices: Mild F1 `0.970`, Non F1 `0.980`, Very Mild Recall `0.798` / F1 `0.870`, Moderate Recall `0.922` / F1 `0.887`, Table 5 `p. 16`).
- **Author-Stated Limitations:** Authors note reliance on slice-level convenience mirror and list Grad-CAM/LRP interpretability and broader validation as future work (`pp. 4, 19`).
- **Reviewer-Inferred Limitations:** Upsampling `Moderate Dementia` via augmentation **prior to** `80/10/10` splitting leaks augmented versions of identical Moderate source slices across train/val/test partitions; subsampling `3,600` out of `86,437` slices prevents direct accuracy comparison with full-cohort studies.
- **PDF Citations:** Dataset & Pre-split Balancing (`p. 4`, Fig. 1), Results & Tables 5–8 (`pp. 16–18`), Limitations (`p. 19`).

---

### `[5] P03` — Vinukonda & Jagadesh (2025) | Topic 2
- **Citation & DOI:** Vinukonda, E. R. and Jagadesh, B. N., "An integrated deep learning model for early and multi-class diagnosis of Alzheimer's disease from MRI scans", *Scientific Reports*, Vol. 15, Art. no. 17169, 2025. DOI: `10.1038/s41598-025-01845-y`.
- **Disease / Task & Label Definitions:** 4-class (`ND=3200`, `VMD=2240`, `MD=896`, `MOD=64`; Table 1 `p. 5`). *(Note: Paper refers to this 6,400-image Kaggle 4-folder set as "ADNI dataset" in text/Table 1 caption `pp. 5, 13`, though counts `3200/2240/896/64` match standard Kaggle 6,400 MRI 2D collection.)*
- **Dataset & Sample Unit:** `6,400` 2D MRI images (`Table 1, p. 5`). Sample unit: **2D slice / image**.
- **Partition Unit & Ratio:** Stratified random **image-level** split `80/10/10` (`5,120 / 640 / 640`, `p. 6`, Table 2). Subject-level separation: **not established**.
- **External-Test Status:** **None**.
- **Model(s):** Average filter + CLAHE -> Improved DeepLabV3+ (`IDeepLabV3+`) segmentation -> LeNet-5 feature extraction + feature selection -> `IResNext`/`EResNext` + MultiStepLR + label smoothing (`pp. 5–12`).
- **Preprocessing:** Average filter + CLAHE + `IDeepLabV3+` lesion/brain region segmentation (`p. 6`).
- **Augmentation & Balancing:** Flipping, shifting, multi-angle rotation applied **exclusively to the 80% training set** to equalize classes (`MOD +97x`, `MD +6x`, `ND/VMD +2x`; `pp. 5–6`, val/test unaltered).
- **Exact Metrics & Context:** Inconsistent reporting across pages (`10%` test `n=640`, `p. 13`): Abstract (`p. 1`) & Table 5 (`p. 13`) report **98.12% Acc**, Prec 99.25%, Rec 98.25%, F1 98.75% (`MOD`: P=1.00, R=1.00, F1=1.00, `support=10` in Table 5); however `p. 13` text states *"1,191"* / *"286 out of 301 moderate"* in Fig. 9 prose, another sentence on `p. 13` cites `99.18%`, and Conclusion (`p. 19`) cites `99.12%`.
- **Author-Stated Limitations:** Authors note domain-adaptation challenges for varied lesions/tumors, multi-modal imaging integration (PET/fMRI), and Grad-CAM as future work (`p. 19`).
- **Reviewer-Inferred Limitations:** (1) Severe multi-component pipeline confounding (average filter + CLAHE + DeepLabV3+ + LeNet-5 + feature selection + EResNext + MultiStepLR + label smoothing) with no isolated ablation per component; (2) internal inconsistencies in printed test numbers (`98.12%` vs `99.18%` vs `99.12%`, support 10 vs 301); (3) image-level split without subject grouping; (4) `MOD` test support = `10` images.
- **PDF Citations:** Abstract (`p. 1`), Table 1 & Data Splitting (`pp. 5–6`), Results/Table 5 (`p. 13`), Future Work/Conclusion (`p. 19`).

---

### `[6] P07` — Salsabila et al. (2025) [Base Paper] | Topic 2
- **Citation & DOI:** Salsabila, N. R., Azzahra, A. R., Zakiah, S., Larasati, A. Z., Yudistira, N. and Muflikhah, L., "Alzheimer's diagnosis transformation: Evaluation of the effect of CLAHE on the effectiveness of EfficientNet architecture in MRI image classification", *Journal of Computational Mathematics and Data Science*, Vol. 17, Art. no. 100129, 2025. DOI: `10.1016/j.jcmds.2025.100129`.
- **Disease / Task & Label Definitions:** 4-class classification: `Non Demented (3,200)`, `Very Mild Demented (2,240)`, `Mild Demented (896)`, `Moderate Demented (64)` (`p. 4`, Table 2 `p. 6`).
- **Dataset & Sample Unit:** Kaggle 6,400 2D MRI images (`128×128`, `p. 4`). Sample unit: **2D image**.
- **Partition Unit & Ratio:** `80:10:10` (`5,120 / 640 / 640`, `p. 4`) image-level split; subject-level grouping **not established**.
- **External-Test Status:** **None**.
- **Model(s):** `EfficientNet-B3` and `EfficientNetV2-B3` (`p. 4–7`), compared across `Original`, `HE`, and `CLAHE`.
- **Preprocessing:** Original vs Histogram Equalization (HE) vs CLAHE (`clipLimit` tested, `pp. 4–5`).
- **Augmentation & Balancing:** Standard normalization/resizing (`p. 4–5`); inverse-frequency class weights computed on Table 2 (`p. 6`, e.g., weight `25.00` for Moderate, `0.50` for Non-Demented).
- **Exact Metrics & Context:** **Table 5 (`p. 9`, `n=640` Kaggle test):** `EfficientNetV2-B3`: **`Original` Acc = 0.98** (Prec 0.97, Rec 0.97, F1 0.97; Moderate Recall = 0.90, F1 = 0.95); **`HE` Acc = 0.95** (Moderate Recall = 0.80, F1 = 0.89); **`CLAHE` Acc = 0.98** (Prec 0.99, Rec 0.98, F1 0.99; Moderate Recall = 1.00, F1 = 1.00). `EfficientNet-B3`: `Original` Acc = 0.96 -> `HE` Acc = 0.91 -> `CLAHE` Acc = 0.98.
- **Author-Stated Limitations:** Authors suggest future work on Vision Transformers/attention architectures and scalability evaluation (`p. 11–12`).
- **Reviewer-Inferred Limitations:** (1) Abstract (`p. 1`) foregrounds `CLAHE + EfficientNetV2-B3` as 98% accurate, omitting that **`Original + EfficientNetV2-B3` also achieved 98% accuracy in Table 5 (`p. 9`)**; (2) Moderate test support is only ~6–7 images (out of 64 total), making `0.90 -> 1.00` recall represent ~1 image flip; (3) no subject-level split; (4) Grad-CAM (`Fig. 7, p. 11`) is purely qualitative on selected slices without localization ground-truth metrics.
- **PDF Citations:** Abstract (`p. 1`), Split/Prep (`pp. 4–5`), Table 2 Class Weights (`p. 6`), Table 5–6 & Friedman/Grad-CAM (`pp. 9–11`), Future work (`p. 12`).

---

### `[7] P10` — Chakravarthi & Shivakanth (2025) | Topic 2
- **Citation & DOI:** Chakravarthi, B. A. and Shivakanth, G., "Integrating Multimodal AI Techniques and MRI Preprocessing for Enhanced Diagnosis of Alzheimer's Disease: Clinical Applications and Research Horizons", *IEEE Access*, Vol. 13, pp. 63519-63531, 2025. DOI: `10.1109/ACCESS.2025.3557533`.
- **Disease / Task & Label Definitions:** Multi-stage AD classification (`CN`, `EMCI`, `LMCI`, `AD` in ADNI; speech AD vs HC in DementiaBank Pitt Corpus, `p. 3`).
- **Dataset & Sample Unit:** ADNI (`1,000` selected participants: `200 CN, 200 EMCI, 200 LMCI, 200 AD` [=800] plus `"a further 200 subjects"` independent validation set, `p. 3`) + DementiaBank Pitt (`117 AD, 93 controls`, `p. 3`). Sample unit: **subject / 3D MRI + speech spectrogram/transcript**.
- **Partition Unit & Ratio:** `800` subjects (4×200) + `200`-subject internal ADNI validation holdout + cross-validation (`p. 3–4`); exact cross-modality pairing protocol between ADNI subjects and DementiaBank speakers: **not clearly detailed**.
- **External-Test Status:** Uses `200`-subject held-out subset from the same ADNI cohort (called *"independent validation set"*, `p. 3`); **no external multi-center dataset**.
- **Model(s):** Multimodal AI combining MRI Vision Transformer (ViT) + CNN (`p. 4`) with BERT transcripts + CNN Mel-spectrograms; compared against SVM, RF, XGBoost, CNN (`pp. 7–8`).
- **Preprocessing:** 3D Gaussian filter (`σ=1.5`), FSL BET skull stripping (`0.5`), z-score normalization, N4ITK bias correction, ROI segmentation (hippocampus/entorhinal cortex), STFT Mel-spectrograms (`pp. 3–4`).
- **Augmentation & Balancing:** MRI geometric flips/rotations + noise (`p. 4`); speech time stretching (`±10%`), pitch shifting (`±2`), SNR=20 dB noise, SpecAugment (`p. 4`). Balanced `200/group` ADNI sampling; speech imbalance `117 vs 93` addressed with balanced modal weighting (`pp. 3–4`).
- **Exact Metrics & Context:** Prose Results (`p. 7–8`): Multimodal AUC-ROC **0.96** (`p. 7`); MRI-only **90.4%**, Speech-only **85.2%**, CNN MRI **94.2%**, XGBoost **89.4%**, RF **87.2%**, SVM **85.7%** (`+3.2%` gain multimodal over MRI-only noted on `p. 8`; McNemar `p < 0.001`). *(Tables 1, 3, 4, 5 rendered as embedded figures in PDF.)*
- **Author-Stated Limitations:** Authors explicitly note (`pp. 3, 11`) European-descent bias in ADNI, English-language bias in DementiaBank, small speech corpus, and training-vs-validation overfitting gap requiring stronger regularization.
- **Reviewer-Inferred Limitations:** (1) Unpaired datasets (ADNI MRI subjects ≠ DementiaBank Pitt speakers) combined into a multimodal pipeline without detailing synthetic subject pairing; (2) internal 200-subject ADNI validation subset is not external validation; (3) ViT Grad-CAM (`Fig. 8, p. 9`) lacks quantitative anatomical overlap metrics.
- **PDF Citations:** Dataset & Preprocessing (`pp. 3–4`), Results (`pp. 7–8`), Ablation/Grad-CAM/Limitations (`pp. 9–11`).

---

### `[8] P17` — Ahamed et al. (2025) | Topic 2
- **Citation & DOI:** Ahamed, M. K. U., Hossen, R., Paul, B. K., Hasan, M., Al-Arashi, W. H., Kazi, M. and Talukder, M. A., "A hybrid filtering and deep learning approach for early Alzheimer's disease identification", *Scientific Reports*, Vol. 15, Art. no. 27694, 2025. DOI: `10.1038/s41598-025-03472-z`.
- **Disease / Task & Label Definitions:** 4-class (`Mild_Demented`, `Moderate_Demented`, `Non_Demented`, `Very_Mild_Demented`, `pp. 11–12`).
- **Dataset & Sample Unit:** Kaggle 6,400 2D MRI images (`Yasir Hussein Shakir`, `p. 11`). Sample unit: **2D image**.
- **Partition Unit & Ratio:** `80/20` initial **image-level** split (`5,120 / 1,280`; Moderate `52 train / 12 test`, Table 4 `p. 11`), plus **5-fold cross-validation** reported on `80/20` folds (`p. 13`); subject-level separation **absent** (authors cite subject-level works `[48, 49]` as contrast, `p. 11`, then use seed `45` random split).
- **External-Test Status:** **None** (authors explicitly note lack of ADNI/OASIS testing as limitation, `p. 18`).
- **Model(s):** Modified `EfficientNetV2B3` (GAP + eLU Dense + Dropout + Softmax, Adamax `lr=1e-3`, `pp. 10–12`).
- **Preprocessing:** Resizing (`≤224×224`) + Adaptive Non-Local Means (NLM) denoising + Laplacian sharpening filter (`pp. 5–8`).
- **Augmentation & Balancing:** Rotation, mirroring, scaling, cropping, brightness/contrast via `ImageDataGenerator` applied on training set (`pp. 8, 11`); no SMOTE/oversampling reported.
- **Exact Metrics & Context:** Tables 7 & 9 (`pp. 16, 18`, Kaggle 5-fold CV fold-2 / overall): Overall Acc **99.45%** (`95% CI [99.05%, 99.86%]`, `p. 18`), Macro Prec `0.9975`, Sens `0.995`, F1 `0.995`, Spec `0.9976`, AUC `1.00`. Without preprocessing: `97.67%` (`p. 18`) vs `VGG16` with preprocessing `92.41%`.
- **Author-Stated Limitations:** Authors explicitly acknowledge (`p. 18`) that *"the unique properties of the Kaggle dataset may have impacted these outcomes... subsequent research should entail testing on varied datasets, including ADNI and OASIS"* and call for preprocessing ablations.
- **Reviewer-Inferred Limitations:** (1) Fixed random `seed=45` does not guarantee patient separation; (2) text reports fold-2 detailed confusion/metrics (`pp. 13–16`) while stating `K-fold` hyperparameters were tuned via CV; (3) `Grad-CAM++` (`Fig. 12, p. 17`) claims Non-Demented scans show "no substantial zone localized" qualitatively without blind radiologist scoring.
- **PDF Citations:** Preprocessing & Aug (`pp. 5–8`), Model & Split (`pp. 10–12`), CV Results & Table 7 (`pp. 13–16`), Grad-CAM++ & Limitations (`pp. 17–20`).

---

### `[9] P11` — Shetty et al. (2025) | Topic 2
- **Citation & DOI:** Shetty, J., Shenoy, M. K., Kolekar, S. V., Prabhu, M. M., Kotha, R. R. and Bhardwaj, S., "Early detection of Alzheimer's disease progression: comparative evaluation of deep learning models", *Scientific Reports*, Vol. 15, Art. no. 43242, 2025. DOI: `10.1038/s41598-025-27360-8`.
- **Disease / Task & Label Definitions:** Binary progression prediction: **Progressive (`MCI-AD`) vs Stable (`MCI-NL + MCI-MCI`)**, merging `MCI-NL (15 subjects)` and `MCI-MCI (69 subjects)` into Stable (`p. 18`, Table 1 `p. 6`).
- **Dataset & Sample Unit:** ADNI subset (`280` cohort stats in Table 1 -> downsampled/balanced to **`76` subjects per class** = 152 subjects total, 1–2 scans/patient, `p. 6` & Table 2). Sample unit: **3D MRI volume (NIfTI)**.
- **Partition Unit & Ratio:** **Subject-level** `80:10:10` split (`p. 6`, Table 2: Train `61/62` subjects, Val `8/8` subjects, Test `7/7` subjects -> **only 14 test subjects total!**). Note: Table 2 (`p. 6`) shows *"After augmentation (Images)"* = `520/520` train, **`65/65` validation, and `65/65` test**, meaning geometric augmentations expanded even validation and test evaluations from 8 and 7 subjects to 65 volumes each!
- **External-Test Status:** **None** (authors explicitly note external validation needed, `p. 13`).
- **Model(s):** 3D CNN without MNI voxel coordinates vs 3D CNN with SPM voxel-based MNI coordinates (`pp. 13, 18`).
- **Preprocessing:** DICOM-to-NIfTI, N4 bias field correction, GM/WM tissue segmentation (`mwp1`/`mwp2`), MNI normalization, 8 mm FWHM smoothing, SPM GLM coordinate selection (`FWE p < 0.05`, `pp. 6–7`).
- **Augmentation & Balancing:** Balanced `76` subjects/class selection + random rotations, H/V flips, zoom applied across all subsets in Table 2 (`p. 6`).
- **Exact Metrics & Context:** Text (`p. 13`) & Table 5 (`p. 18`, 14-subject ADNI test augmented to 130 samples): Model without MNI coordinates test Acc **95.38%** (test loss `0.0857`, Table 5 prints 94% Acc / 91% Sens / 95% Spec); Model with MNI coordinates Table 5 Acc **95%**, Sens **94%**, Spec **92%**.
- **Author-Stated Limitations:** Authors note merging `MCI-NL` and `MCI-MCI` due to small `MCI-NL` size limits subgroup granularity, and call for external datasets (`pp. 6, 13, 18`).
- **Reviewer-Inferred Limitations:** (1) Very small test cohort (`7` Progressive + `7` Stable = **14 subjects**); (2) augmenting validation and test subjects into `65/65` images (`Table 2, p. 6`) correlates repeated transformed versions of the same 14 test subjects inside test accuracy; (3) clinician inspection of salient regions (`p. 18`) was post-hoc visual check on selected cases rather than blinded quantitative Dice/IoU study.
- **PDF Citations:** Split & Table 1–2 (`pp. 5–6`), SPM/Preproc (`p. 7`), Results & Table 5 (`pp. 13–14, 18`).

---

### `[10] P06` — Sriram et al. (2025) | Topic 3
- **Citation & DOI:** Sriram, S., Nivethitha, V., Arun Kaarthic, T. P., Archita, S. and Murugan, T., "Advanced MRI based Alzheimer's diagnosis through ensemble learning techniques", *Scientific Reports*, Vol. 15, Art. no. 33840, 2025. DOI: `10.1038/s41598-025-04899-0`.
- **Disease / Task & Label Definitions:** 4-class (`Non-Demented`, `Very Mild Demented`, `Mild Demented`, `Moderate Demented`, `pp. 7–8, 11`).
- **Dataset & Sample Unit:** Internally mixed/ambiguous description: Methodology/Results (`pp. 7–8`) and Data Availability (`p. 13`) reference Kaggle AD 6,400 images (`2240 VMD, 64 Mod, 3200 ND, 896 Mild`), while `p. 11` also describes OASIS (`86,437` images split `69,149 / 17,288` `80:20`). Sample unit: **2D image**.
- **Partition Unit & Ratio:** `80:20` random **image-level** split (`pp. 7, 11`). Subject-level separation: **absent/not established**.
- **External-Test Status:** **None** (authors list cross-dataset testing as future work, `p. 11`).
- **Model(s):** Weighted-average ensemble of `InceptionResNetV2` + `ResNet50` + custom CNN (`pp. 4–8`).
- **Preprocessing:** Resize to `224×224×3` (`p. 7`), intensity normalization (`[0,1]`).
- **Augmentation & Balancing:** SMOTE oversampling (`pp. 7, 10`). Text sequencing (`p. 7`: *"Due to the unbalanced class, the data set will be oversampled by SMOTE. ... 6,400 MRI images will be classified and 80% will be used for training"*) leaves pre-split vs train-only SMOTE **ambiguous/unclear**.
- **Exact Metrics & Context:** Results (`p. 7`) & Table 3 (`p. 8`, Kaggle `80:20`): Weighted Ensemble **94.76%** vs Custom CNN **90.76%**, ResNet50 **90.27%**, InceptionResNetV2 **86.84%**; ablation states removing SMOTE drops weighted precision/recall performance (*e.g., 0.91 -> 0.76* in related discussion). Per-class Table 3 (`p. 8`): Ensemble `ND=0.98 F1`, `VMD=0.99 F1`, `Mild=0.91 F1`, `Moderate=0.91 F1`.
- **Author-Stated Limitations:** Authors note relatively small dataset size, lack of GAN augmentation, lack of cross-dataset testing, and lack of k-fold CV / XAI 3D interpretability (`pp. 11–13`).
- **Reviewer-Inferred Limitations:** (1) Text introduces both Kaggle (6,400) and OASIS (86,437) inconsistently; (2) SMOTE application order relative to the `80:20` split is ambiguous (`p. 7`); (3) EarlyStopping monitors training/val stopping at `0.99` accuracy (`p. 6`); (4) zero subject-level grouping.
- **PDF Citations:** Ensemble/Metrics (`pp. 4–8`, Table 3), Kaggle/OASIS & Limitations (`pp. 11–13`).

---

### `[11] P12` — Wong et al. (2024) | Topic 3
- **Citation & DOI:** Wong, P. C., Abdullah, S. S. and Shapiai, M. I., "Exceptional performance with minimal data using a generative adversarial network for alzheimer's disease classification", *Scientific Reports*, Vol. 14, Art. no. 17037, 2024. DOI: `10.1038/s41598-024-66874-5`.
- **Disease / Task & Label Definitions:** 3-class staging defined by CDR (`p. 3`): `AD` (`CDR > 2`), `MCI` (`CDR 0.5–1`), `NC` (`CDR = 0`).
- **Dataset & Sample Unit:** OASIS-3 subset (`300 subjects`: 100 AD, 100 MCI, 100 NC, age-standardized 65–74 and 44%/56% sex balanced; 10 informative middle axial slices per subject = `3,000` slices of `256×176`, `pp. 2–3`, Table 2 `p. 6`). Sample unit: **2D axial slice**.
- **Partition Unit & Ratio:** Experiment 2 (`pp. 7–9`, Table 3 & Table 6) evaluates 9 balanced training blends of real vs GAN images starting from `800` real images (`1:0` control) across train and validation sets; exact subject-level disjointness between GAN training data (`1,000/class` = all 300 subjects, Table 2 `p. 6`) and Experiment 2 validation slices is **not established** (if GAN saw all 3,000 real slices, validation subjects also informed the synthetic generator!).
- **External-Test Status:** **None**.
- **Model(s):** Vanilla GAN generator (Experiment 1) + Pretrained `EfficientNet` (`224×224`, Experiment 2, `pp. 6–8`).
- **Preprocessing:** Slice filtering to middle 10 brain slices, resize `256×176 -> 64×64` (GAN) or `224×224` (EfficientNet), normalization (`pp. 2–7`).
- **Augmentation & Balancing:** Class-balanced selection (`100` subjects/class) + GAN synthetic replacement at ratios `1:0` down to `2:8` (`pp. 7–9`).
- **Exact Metrics & Context:** Table 6 (`p. 9`, OASIS-3 validation): **`1:0` (100% real, no GAN) = 88.667% val acc** (99.083% train); `9:1` = **87.167%**; `8:2` = **82.500%**; `7:3` = **80.167%**; `6:4` = **75.000%**; `5:5` = **73.167%**; `4:6` = **68.000%**; `3:7` = **61.167%**; `2:8` = **58.500%**. Every single GAN-synthetic blend scored **strictly worse** on validation than 100% real (`88.667%`)!
- **Author-Stated Limitations:** Authors note unstable GAN loss convergence in early epochs and imperfect equilibrium (`pp. 9–10`).
- **Reviewer-Inferred Limitations:** (1) Directly refutes naive "synthetic balancing helps": replacing real scans with GAN images monotonically **degraded validation accuracy** (`88.67% -> 58.50%`) while training accuracy stayed `>99%` (severe overfitting to synthetic artifacts); (2) GAN was trained on 1,000 slices/class (`Table 2, p. 6`) out of 3,000 total slices, creating potential overlap with Experiment 2 validation data; (3) no external test.
- **PDF Citations:** Cohort/CDR (`pp. 2–3`, Table 1), GAN Training/Table 2 (`pp. 4–6`), Experiment 2 & Table 6 (`pp. 7–9`), Discussion (`pp. 9–10`).

---

### `[12] P13` — Zolfaghari et al. (2025) | Topic 3
- **Citation & DOI:** Zolfaghari, S., Joudaki, A. and Sarbaz, Y., "A hybrid learning approach for MRI-based detection of alzheimer's disease stages using dual CNNs and ensemble classifier", *Scientific Reports*, Vol. 15, Art. no. 25342, 2025. DOI: `10.1038/s41598-025-11743-y`.
- **Disease / Task & Label Definitions:** 4-class (`ND=3200`, `VMD=2240`, `MID=896`, `MOD=64`, Table 1 `p. 3`).
- **Dataset & Sample Unit:** Kaggle `6,400` 2D MRI slices (`pp. 3, 9`). Sample unit: **2D slice**.
- **Partition Unit & Ratio:** `80:20` **slice-level** split (`5,119` train / `1,281` test: test counts ND `640`, VMD `448`, MID `180`, MOD `13`, Table 1 `p. 3`). Subject-level separation explicitly **absent** (authors acknowledge Kaggle folders lack subject IDs, `p. 9`).
- **External-Test Status:** **None**.
- **Model(s):** Dual parallel lightweight CNNs (`Network 1` + `Network 2` with attention layer) -> feature fusion -> GridSearchCV-tuned Ensemble classifier (SVM + KNN + RF) (`pp. 3–8`).
- **Preprocessing:** Grayscale resizing to `176×176×1`, normalization (`p. 4`, Table 3).
- **Augmentation & Balancing:** SMOTE applied **strictly to training set** after split (`MOD 51 -> 2,560`; all train classes equalized to `2,560`, Table 1 `p. 3`, `p. 8`).
- **Exact Metrics & Context:** Text (`pp. 5–6, 9`) & Table 5 (`p. 7`, Kaggle test `n=1,281`): Fusion + Ensemble **99.06% Acc**, **99.33% F1** (`VMD F1=98.76%`, `MID F1=99.44%`, `MOD F1=100%`, `n=13 MOD test`); Network 1 only **97.97%**, Network 2 only **95.16%** (`p. 9`); removing attention dropped ensemble to **97.74%** (`p. 5`).
- **Author-Stated Limitations:** Authors explicitly state three major limitations (`p. 9`): (1) small dataset with few `MOD` samples and **"synthetic oversampling may increase the risk of overfitting"**; (2) MRI-only modality; (3) **"evaluation was carried out at the slice level... during train-test splitting, slices from the same subject may appear in both sets, which may cause data leakage."**
- **Reviewer-Inferred Limitations:** (1) `MOD` training samples were synthetically replicated `50×` (`51 -> 2,560`) and evaluated on only `13` test slices; (2) saliency maps (`Fig. 7, p. 8`) are qualitative input-gradient visualizations without quantitative clinical overlap metrics.
- **PDF Citations:** Split & Table 1 (`p. 3`), Attention ablation (`p. 5`), Class results (`p. 6`), Table 5 (`p. 7`), Saliency & Explicit Limitations (`pp. 8–9`).

---

### `[13] P14` — Ganesan et al. (2026) | Topic 3
- **Citation & DOI:** Ganesan, S. K., Velusamy, P., Parthsarathy, P. and Vasudevan, A., "Alzheimer's related dementia severity classification from magnetic resonance imaging using derivative-free optimization of convolutional neural network", *Scientific Reports*, Vol. 16, Art. no. 10077, 2026. DOI: `10.1038/s41598-026-36037-9`.
- **Disease / Task & Label Definitions:** 4-class AD severity (`ND`, `VMD`, `MD`, `MoD`). On ADNI, mapped from `CN`, `EMCI`, `LMCI`, `AD` (`p. 8`).
- **Dataset & Sample Unit:** ADD dataset (`36,880` 2D axial MRI slices, `128×128`, `p. 7`) + pooled ADNI (`1,828` images, `p. 7–8`). Sample unit: **2D axial slice**.
- **Partition Unit & Ratio:** `60:20:20` stratified split; `p. 9` asserts patient-level confinement (*"all images from a given patient were confined to a single subset"*). However, `p. 8` describes **Deep SMOTE + Tomek Links** balancing the dataset prior to describing the split (`"The dataset initially showed a class imbalance... We addressed this imbalance by applying a combination of Deep SMOTE and Tomek Links oversampling... achieving an approximately balanced 1:1:1:1 ratio"`), making pre-split vs post-split oversampling order **ambiguous**!
- **External-Test Status:** Evaluates separately on ADD and multi-center ADNI (`Table 4, p. 7` & `p. 3`: *"external validation was performed using the multi-center ADNI dataset"*), though Table 4 shows `CNN:BL` vs `DAPA-CNN` were both trained/evaluated under the same split protocol on ADD and ADNI (`p. 9`), rather than zero-shot cross-cohort transfer without retraining.
- **Model(s):** `DAPA-CNN` (`301,379` params, 3 Conv2D layers discovered via evolutionary/Bayesian derivative-free optimization) vs baseline CNN (`2,096,963` params, `pp. 2–3, 7`).
- **Preprocessing:** 2D Fourier transform (`p. 6`), `128×128×1` normalization.
- **Augmentation & Balancing:** Deep SMOTE + Tomek Links (`MoD 6,464 -> ~9,200`, 1:1:1:1 ratio, `p. 8`).
- **Exact Metrics & Context:** Text (`p. 2`) & Table 4 (`p. 7`): **ADD** test Acc **99.59%** (`F1=99.63%`) vs CNN:BL `93.90%`; **ADNI** Acc **93.70%** (`Prec=94.24%, Rec=94.05%, F1=94.13%`) vs CNN:BL `87.23%`. Also reports Dice/Jaccard (`DC=0.9989/0.9531`) without clarifying target masks for classification slices (`p. 3`, Table 7 `p. 8`).
- **Author-Stated Limitations:** No dedicated Limitations subsection found in PDF (`pp. 1–10`; claims near-perfect reliability and CAM clinical alignment on `p. 3`).
- **Reviewer-Inferred Limitations:** (1) Text order places Deep SMOTE + Tomek Links (`p. 8`) ahead of partition description (`p. 9`), risking oversampling leakage if applied globally; (2) ADNI `93.70%` is trained/evaluated within ADNI (`p. 9`) rather than zero-shot external inference from ADD weights (`p. 3` wording vs `p. 9`); (3) CAMs (`Fig. 3, p. 4`) evaluated qualitatively only; (4) `p. 7` reports DC/JI segmentation scores for a classification dataset without ground-truth mask definitions.
- **PDF Citations:** Results (`pp. 2–4`, Fig. 3), Fourier/Table 4–7 (`pp. 6–8`), Split & Deep SMOTE (`pp. 8–9`).

---

### `[14] P15` — Podolszanska (2026) | Topic 4
- **Citation & DOI:** Podolszanska, J., "ENGRAP: an explainable ai application for mri-based staging of Alzheimer's disease", *Neural Computing and Applications*, Vol. 38, Art. no. 675, 2026. DOI: `10.1007/s00521-026-12424-1`.
- **Disease / Task & Label Definitions:** 4-class staging (`Non-Demented`, `Very Mild`, `Mild`, `Moderate Demented`).
- **Dataset & Sample Unit:** Kaggle `6,400` 2D slices (`pp. 16–17`). Sample unit: **2D slice / image**.
- **Partition Unit & Ratio:** **Internally conflicting split reporting:** Section 4.1 (`p. 16`) states random `70/15/15` train/val/test without patient IDs (`p. 16–17`), whereas Section 4.1.2 (`p. 17`) uses balanced `80/20` subset (`700/class = 2,800` images: `560` train, `140` val per class, plus SMOTE) and evaluates final models/XAI on the validation set (`p. 24` notes XAI evaluated on `n=80`, `20/class` validation).
- **External-Test Status:** **None**.
- **Model(s):** `ResNet50` vs `ResNet50 + Capsule + Transformer` (ENGRAP) (`pp. 16–24`).
- **Preprocessing:** Standardization (`128/224` resize) + image normalization (`p. 17`).
- **Augmentation & Balancing:** Subsampling (`700/class` in balanced subset `p. 17`) + SMOTE on training (`p. 17`).
- **Exact Metrics & Context:** Validation/test results (`pp. 21–24, 29`): `ENGRAP` **0.988** accuracy vs vanilla `ResNet50` **0.986** (**+0.2 pp difference, explicitly not statistically significant under McNemar's test**, `p. 29`). Evaluates Grad-CAM, Score-CAM, LIME, and SHAP on `n=80` validation slices via Insertion/Deletion AUC and stability metrics (`pp. 24–27`).
- **Author-Stated Limitations:** Authors explicitly state (`pp. 16–17, 29`): (1) **subject identifiers are absent** from the Kaggle dataset; (2) the complex Capsule+Transformer hybrid only gains `+0.2pp` (statistically insignificant) over ResNet50; (3) **no expert radiologist clinical validation** of saliency maps was conducted.
- **Reviewer-Inferred Limitations:** Internal methodological contradiction between `70/15/15` (`p. 16`) and balanced `80/20` (`n=2,800`, `p. 17`) reduces comparability; validates why BrainScope-XAI avoids adding unvalidated heavy hybrid blocks on 6,400 slice data.
- **PDF Citations:** Split ambiguity (`pp. 16–17`), Model & McNemar (`pp. 21–23, 29`), XAI metrics on `n=80` (`pp. 24–27`), Explicit Limitations (`p. 29`).

---

### `[15] R18` — Cao et al. (2025) | Topic 4
- **Citation & DOI:** Cao, K., Lu, Z., Zhang, K., Liu, Y., Ma, Y., Wang, J. and Jung, H., "Local-global feature fusion for enhanced Alzheimer's detection: a multi-scale attention-driven MRI classification model", *Complex & Intelligent Systems*, Vol. 11, Art. no. 395, 2025. DOI: `10.1007/s40747-025-02025-1`.
- **Disease / Task & Label Definitions:** Three binary classifications (`AD vs NC`, `MCI vs NC`, `AD vs MCI`) fused via majority/softmax voting into 3-class (`AD vs MCI vs NC`, `pp. 3, 12`).
- **Dataset & Sample Unit:** ADNI (`1,012` participants [555M/457F], `2,174` T1 MRI images: 443 AD, 365 MCI, 1,366 NC; resized `73×100×76`, `pp. 4, 6`) + **OASIS external set (`818` images: 204 AD, 243 MCI, 371 NC, `p. 8`)**. Sample unit: **3D MRI scan volume**.
- **Partition Unit & Ratio:** 5-fold cross-validation dividing ADNI's `2,174` images into 5 subsets (`p. 6`). Because `2,174 > 1,012`, there are multiple scans per participant, and text **does not state subject-level fold grouping** (`not established`).
- **External-Test Status:** **True external evaluation performed** on `818` OASIS scans (`p. 8`, Table 5).
- **Model(s):** 3D CNN + Multi-Scale Attention Fusion (MAF) + dilated conv + parameter-free SimAM spatial attention, decomposing 3-class into 3 binary classifiers (`pp. 3–5`).
- **Preprocessing:** Co-registration, frame averaging, AC-PC correction, intensity normalization, skull stripping, Gaussian smoothing (`p. 6`).
- **Augmentation & Balancing:** Random Gaussian noise & gamma transform + **training oversampling** (`pp. 7, 14`).
- **Exact Metrics & Context:** ADNI 5-fold CV (Tables 2–4 `p. 8`, Tables 8–11 `pp. 12–13`): `AD vs NC` **90.5%** Acc (`88.7% -> 90.3% +MAF -> 90.5% +MAF+SimAM`); `MCI vs NC` **91.5%** (`87.8% -> 90.1% -> 91.5%`); `AD vs MCI` **92.4%** (`87.3% -> 91.5% -> 92.4%`); 3-class decision fusion (`Table 8, p. 12`): AD `86.7%`, MCI `92.6%`, NC `86.4%` (avg **88.6%**) vs Direct 3-class `86.9 / 83.1 / 86.2`. **External OASIS (`n=818`, Table 5 `p. 8`):** `AD vs NC` **85.2%** (`SEN 82.4%, SPE 86.8%`), `AD vs MCI` **84.1%**, `MCI vs NC` **86.8%** — showing a **~5–8 pp drop** vs ADNI CV. Grad-CAM vs group VBM T-maps (`Table 7, p. 12`): Dice **0.51–0.55**, Pearson R **0.49–0.51**.
- **Author-Stated Limitations:** Authors note AD vs MCI generalization still needs improvement (`p. 13`), reliance on labeled data, and cross-cohort diagnostic criteria differences between ADNI and OASIS (`p. 8`).
- **Reviewer-Inferred Limitations:** (1) Multi-scan ADNI cohort (`2,174` images from `1,012` subjects) splits via 5-fold CV without confirming patient-level fold separation; (2) moderate Grad-CAM Dice overlap (`0.51–0.55`) with VBM T-maps proves saliency alignment is only partial.
- **PDF Citations:** Binary Decomposition (`pp. 3–5`), ADNI Data & 5-Fold (`pp. 6–7`), Ablations & OASIS Table 5 (`p. 8`), Grad-CAM Dice/Fusion (`p. 12`), SOTA Tables & Limitations (`pp. 13–14`).

---

### `[16] P16` — Castellano et al. (2024) | Topic 4
- **Citation & DOI:** Castellano, G., Esposito, A., Lella, E., Montanaro, G. and Vessio, G., "Automated detection of Alzheimer's disease: a multi-modal approach with 3D MRI and amyloid PET", *Scientific Reports*, Vol. 14, Art. no. 5210, 2024. DOI: `10.1038/s41598-024-56001-9`.
- **Disease / Task & Label Definitions:** Binary AD vs CN (`AD / CDR≥0.5` vs `CN`, note all false negatives in fusion came from `CDR=0.5` "gray zone", `p. 7`).
- **Dataset & Sample Unit:** OASIS-3 paired T1-MRI + amyloid PET (`pp. 5–6`). Sample unit: **3D scan / 50-slice axial subvolume** (50 slices from axial plane per scan due to compute limits, `p. 8`).
- **Partition Unit & Ratio:** Explicit **patient-wise** `80:20` train/test split + internal stratified 10-fold CV for hyperparameter tuning (`p. 6`).
- **External-Test Status:** **None** (OASIS-3 internal holdout only).
- **Model(s):** 2D vs 3D CNNs, cross-modal transfer, and 3D MRI + PET input/feature fusion (`p. 6`, Table 1).
- **Preprocessing:** Registration/standardization across 50 axial slices (`pp. 5–6, 8`).
- **Augmentation & Balancing:** Standard class-stratified CV; exact augmentation/synthetic balancing **not emphasized**.
- **Exact Metrics & Context:** Table 1 (`p. 6`, OASIS-3 patient-wise 20% test): `3D MRI -> PET` Acc **70.00%**, `2D PET` **72.00%**, `2D MRI` **80.78%**, `3D PET` **81.67%**, `3D PET -> MRI` **83.33%**, `3D MRI+PET (input)` **85.00%**, **`3D MRI` 91.67%** (`Sens 83.33%, Spec 100.0%, AUC 94.00%`), **`3D MRI+PET (fusion)` 95.00%** (`Sens 93.33%, Spec 96.66%, AUC 93.00%`). All fusion false negatives were `CDR 0.5` (80% accurate on CDR 0.5 subgroup, `p. 7`). Grad-CAM top-90th percentile mapped to 120 AAL2 atlas regions (`Table 2, p. 7`) highlights Temporal Lobe, Precentral/Precuneus, Frontal Gyrus (PET), though `Postcentral_L` and `Precentral_L` also appear in both Positive and Negative groups!
- **Author-Stated Limitations:** Authors explicitly cite (`p. 8`) computational limit forcing selection of only **50 axial slices** (losing coronal/sagittal context), binary `AD vs CN` formulation, amyloid positivity subtyping needed, and single-cohort OASIS-3 data.
- **Reviewer-Inferred Limitations:** Mapping top-90th Grad-CAM onto AAL2 (`Table 2, p. 7`) shows overlapping high-relevance regions (`Postcentral_L`, `Precentral_L`, `Temporal_Mid_L`) in **both** Positive and Negative AD predictions, demonstrating class-attribution overlap rather than lesion segmentation.
- **PDF Citations:** Patient split & AAL2 Grad-CAM (`p. 6`), Table 1 (`p. 6`), Results & Table 2 (`p. 7`), Limitations (`p. 8`).

---

### `[17] P18` — Hussain et al. (2025) | Topic 4
- **Citation & DOI:** Hussain, M. Z., Shahzad, T., Mehmood, S., Akram, K., Khan, M. A., Tariq, M. U. and Ahmed, A., "A fine-tuned convolutional neural network model for accurate Alzheimer's disease classification", *Scientific Reports*, Vol. 15, Art. no. 11616, 2025. DOI: `10.1038/s41598-025-86635-2`.
- **Disease / Task & Label Definitions:** Multi-class Kaggle (`Non, Very Mild, Mild, Moderate`) and OASIS-derived classes (`p. 5`, Tables 2–3).
- **Dataset & Sample Unit:** Kaggle (`5,000` -> augmented to `10,254` in Table 3) + OASIS-derived (`382` -> augmented to `2,744` in Table 3, `pp. 5, 8`). Sample unit: **2D image**.
- **Partition Unit & Ratio:** `80:20` **image-level** split described **after** dataset augmentation (`pp. 5, 8, 17`: augmented 10,254 / 2,744 split 80/20). Subject-level separation: **absent**.
- **External-Test Status:** **Misleading / Confounded.** Labels OASIS evaluation as "external validation" (`p. 5`), yet Methods/Results explicitly state **training and testing AlexNet on the augmented OASIS subset** (`pp. 8, 16–17, 21`). Not an independent unseen external test!
- **Model(s):** Fine-tuned `AlexNet` (`pp. 10–17`).
- **Preprocessing & Augmentation:** Contrast/resizing + flips/rotations/brightness/zoom **applied to total dataset prior to `80/20` splitting** (`pp. 5, 8`, Table 3).
- **Balancing Method:** Minority upsampling via pre-split augmentation (`pp. 5, 8`).
- **Exact Metrics & Context:** Augmented internal `80:20` tests (`pp. 16–21`): reports `~99.7%` training / `>96–99%` internal validation depending on Kaggle vs OASIS sub-run (`pp. 16–20`).
- **Author-Stated Limitations:** Authors note need for larger diverse cohorts and clinical validation (`p. 21`).
- **Reviewer-Inferred Limitations:** (1) Severe **pre-split augmentation leakage** (`5,000 -> 10,254` and `382 -> 2,744` before `80:20` split); (2) conflates OASIS in-distribution testing with "external validation"; (3) qualitatively showcases both correctly and misclassified Grad-CAM examples (`Figs. 2–3, pp. 5–6`), without quantitative localization metrics.
- **PDF Citations:** Figs. 2–3 Grad-CAM & Split order (`pp. 5–8`, Table 3), Training/OASIS testing (`pp. 16–21`).

---

### `[18] R20` — Coluzzi et al. (2025) | Topic 4
- **Citation & DOI:** Coluzzi, D., Bordin, V., Rivolta, M. W., Fortel, I., Zhan, L., Leow, A. and Baselli, G., "Biomarker Investigation Using Multiple Brain Measures from MRI Through Explainable Artificial Intelligence in Alzheimer's Disease Classification", *Bioengineering*, Vol. 12, Art. no. 82, 2025. DOI: `10.3390/bioengineering12010082`.
- **Disease / Task & Label Definitions:** Binary `AD vs HC` (`135 AD sessions`, of which `97/135` are `CDR 0.5` very mild, vs `HC`; `p. 18`).
- **Dataset & Sample Unit:** OASIS-3 (`543` subjects paired with 3D T1w sMRI volumes & dMRI/DTI structural connectivity matrices, `p. 16`). Sample unit: **subject / 3D volume & brain graph**.
- **Partition Unit & Ratio:** **Subject-level** stratified cross-validation; Grad-CAM relative value (RV) averaged per subject across multi-session scans (`pp. 10–12`).
- **External-Test Status:** **None** (authors explicitly cite lack of ADNI external validation as a primary limitation, `p. 23`).
- **Model(s):** 3D `ResNet18` (sMRI volumes) vs `BC-GCN-SE` (DTI structural connectivity graphs, `pp. 11–12`).
- **Preprocessing:** Spatial alignment/registration to HOA+AAL 132-parcel atlas (`p. 18`); DTI tractography graph extraction.
- **Augmentation & Balancing:** Class-balanced / cross-validated subject folds; multi-layer Grad-CAM averaging across conv layers (`p. 22`).
- **Exact Metrics & Context:** Table 2 (`p. 12`, OASIS-3 CV median `[IQR]`): **3D ResNet18** `AD TPR 0.817 [0.773, 0.846]`, `HC TNR 0.816 [0.767, 0.833]` (`median acc ~0.817` on binary task with `97/135 CDR 0.5` mild cases); **BC-GCN-SE** `AD TPR 0.703`, `HC TNR 0.739`, median acc `0.742`. Explainability (`pp. 12–19`, Table 3): 7/8 MTL target parcels significant for ResNet18 (`p < 0.05`, Benjamini-Yekutieli FDR), 12/17 non-lateralized DMN targets significant for BC-GCN-SE, **but** BC-GCN-SE failed to use hippocampus (`Hip_l/Hip_r p=1.0`), posterior cingulate (`PC p=1.0`), or precuneus (`PrCun p=1.0`), and both models ranked several cerebellar/non-target areas highly (`pp. 15, 20–21`).
- **Author-Stated Limitations:** Authors explicitly list (`pp. 22–23`): (1) binary `AD vs HC` oversimplifies staging; (2) Grad-CAM depends on chosen convolutional layer and **needs perturbation/distillation comparison and Dice/spatial overlap validation against anatomical targets** (`pp. 22–23`); (3) DTI noise/cerebellar uncertainty may produce spurious high-RV parcels (`p. 21`); (4) OASIS-3 single-dataset validation requires ADNI external test (`p. 23`).
- **Reviewer-Inferred Limitations:** Directly demonstrates scientifically that even a leak-free 3D subject-grouped `ResNet18` scores `~81.7%` (far below leaked 99% 2D slice papers) when `CDR=0.5` mild cases dominate, and that Grad-CAM relevance can activate spurious cerebellar/non-target structures alongside genuine MTL regions.
- **PDF Citations:** Methodology & Anatomical Targets (`pp. 10–11`), Table 2 & Table 3 (`pp. 12–13`), Discussion & Limitations (`pp. 16–23`).

---

### `[19] P19` — Young et al. (2025) [Scoping Review] | Topic 5
- **Citation & DOI:** Young, V. M., Gates, S., Garcia, L. Y. and Salardini, A., "Data Leakage in Deep Learning for Alzheimer's Disease Diagnosis: A Scoping Review of Methodological Rigor and Performance Inflation", *Diagnostics*, Vol. 15, Art. no. 2348, 2025. DOI: `10.3390/diagnostics15182348`.
- **Disease / Task & Label Definitions:** PRISMA-ScR scoping review of **44 peer-reviewed DL AD classification studies** (ADNI, OASIS, MIRIAD, Kaggle, multi-cohort).
- **Dataset & Sample Unit:** Literature corpus of 44 primary DL neuroimaging studies (`p. 1, 9`).
- **Partition Unit & Ratio:** Audits studies across **Triad of Rigor**: (1) explicit subject-level splitting, (2) independent external validation, (3) clinical/quantitative explainability validation (`pp. 6–13`, Tables 1–3).
- **External-Test Status:** Audits external validation across corpus: only **15.9% (`7/44`)** performed independent external validation (`p. 10, 12`, Table 1).
- **Model(s):** Synthesis across 2D CNN, 3D CNN, ViT, Hybrid architectures.
- **Preprocessing / Augmentation / Balancing:** Catalogs leakage vectors including slice-level splitting, pre-split augmentation/SMOTE, longitudinal visit mixing, and multi-site confounding.
- **Exact Metrics & Context:** **Table 1 (`p. 9`) — Stratified Leakage Risk Tiers:**
  - **Low Risk (`n=27`, 61.4%):** Mean Accuracy **78.5% ± 7.2%**, External Validation **18.5%**.
  - **Moderate Risk (`n=11`, 25.0%):** Mean Accuracy **91.3% ± 4.1%**, External Validation **18.2%**.
  - **High Risk (`n=6`, 13.6%):** Mean Accuracy **97.1% ± 1.8%**, External Validation **0.0%** (**+18.6 pp inflation** over low-risk studies!).
  - **Overall Triad & XAI:** Only **2/44 (4.5%)** met all three methodological pillars (`pp. 12–13`), and only **1/8 (12.5%)** XAI/Grad-CAM studies performed quantitative clinical/anatomical validation (`Table 3, p. 7`). Also cites Yagis et al. (`94%` slice-wise vs `66%` subject-wise = **28 pp drop**, `p. 12`).
- **Author-Stated Limitations:** Authors note English-language/database search scope and exclusion of non-peer-reviewed preprints/incomplete reporting (`pp. 13–14`).
- **Reviewer-Inferred Limitations:** Directly provides the quantitative empirical foundation for Gaps 1, 2, 3, and 6: 97%–99% slice-split headlines reflect High-Risk methodological confounding rather than clinical superiority over ~78.5% leak-free baselines.
- **PDF Citations:** Abstract (`p. 1`), Table 3 XAI (`p. 7`), Table 1 Risk Tiers (`p. 9`), Triad & Yagis Discussion (`pp. 10–13`).

---

### `[20] R17` — Tinauer et al. (2025) | Topic 5
- **Citation & DOI:** Tinauer, C., Sackl, M., Stollberger, R., Schmidt, R., Ropele, S. and Langkammer, C., "Skull-stripping induces shortcut learning in MRI-based Alzheimer's disease classification", *Insights into Imaging*, Vol. 16, Art. no. 283, 2025. DOI: `10.1186/s13244-025-02158-4`.
- **Disease / Task & Label Definitions:** Binary `AD vs NC` classification (`990 AD` from 159 subjects vs `990 NC` from 201 subjects = `1,980` 3T T1w MRI scans; propensity-matched 1:1 on age and sex, `pp. 3–4, 7`, Table 1).
- **Dataset & Sample Unit:** ADNI-2 3T (`1,980` 3D scans across `360` subjects) + local Medical Univ. of Graz non-public external cohort (`pp. 4, 6, 10`). Sample unit: **3D MRI volume** (subject-grouped).
- **Partition Unit & Ratio:** Strict **subject-grouped `70:15:15`** split (`p. 4`, all scans from any subject confined to one set), repeated across random seeds/sessions with exact Bonferroni-Holm McNemar tests (`p. 6`).
- **External-Test Status:** **True external validation performed** on local non-public Graz cohorts (`p. 6`, Supp. Material 4; multi-center confounder discussion `p. 10`).
- **Model(s):** Identical 3D CNN (`Fig. 2, p. 6`) evaluated across **8 controlled preprocessing/binarization setups** (`A1–D1` aligned T1w vs `A2–D2` skull-stripped T1w, including 3 intensity-stripping binary mask thresholds `13.75%, 27.50%, 41.25%` removing all tissue texture!).
- **Preprocessing:** FSL-FNIRT MNI152 non-linear registration (`A1–D1`) vs FSL SIENAX skull-stripping (`A2–D2`), plus white-matter peak binarization (`pp. 4–5`, Fig. 1).
- **Augmentation & Balancing:** Propensity 1:1 age/sex matching (`990 AD / 990 NC`, `pp. 4, 7`).
- **Exact Metrics & Context:** Table 2 (`p. 7`, subject-grouped ADNI-2 `70/15/15` test):
  - `A1` Aligned T1w (no skull-strip, no binarization): **71.12 ± 5.01%** Acc (`AUC 0.71`).
  - `A2` Skull-stripped T1w (no binarization): **81.63 ± 3.77%** Acc (`AUC 0.82`).
  - **`D2` Skull-stripped Binarized Mask (41.25% threshold — ZERO internal MRI texture/contrast!)**: **81.56 ± 4.63%** Acc (`AUC 0.82`) — **statistically indistinguishable** from full-intensity `A2` (`81.63%`, `p > 0.05`) and high heatmap similarity (`RMSE/Pearson/MSSIM/EMD`, `p. 7`)!
- **Author-Stated Limitations:** Authors note registration cannot fully normalize regional atrophy, binarization proves CNNs rely heavily on global brain-mask boundary/volume shortcuts rather than gray-white contrast, and multi-center scanner/preprocessing protocols act like a *"Clever Hans interviewer effect"* (`pp. 7, 10`).
- **Reviewer-Inferred Limitations:** Crucial causal benchmark proving two core principles for BrainScope-XAI: (1) true subject-grouped 3D T1w AD vs NC accuracy is ~71%–82%, **not 99%**; (2) preprocessing steps (`skull-stripping`, `intensity transforms`) can inject strong boundary shortcuts rather than biological disease features, making **attribution maps (LRP/Grad-CAM) an essential bias-audit tool, not automatic clinical proof**.
- **PDF Citations:** Methods & 8 Setups (`pp. 3–5`, Fig. 1), McNemar & Table 2 (`pp. 6–7`), Mean Heatmaps Fig. 3 (`p. 8`), Clever Hans Discussion (`p. 10`).
