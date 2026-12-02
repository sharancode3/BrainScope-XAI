# BrainScope-XAI: Research demonstrator for 2D MRI image classification

**Phase 2.1 correction to the historical Phase 1 PDF and reports:** [Verified current state](results/continuation/phase2_1_study_definition_20261127/current_state.md) · [Claim ledger and errata](results/continuation/phase2_1_study_definition_20261127/claim_ledger.md) · [Proposed Phase 2 study charter](results/continuation/phase2_1_study_definition_20261127/study_charter.md). The charter defines a study; it does not report new experiments.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6.0+cu124-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

BrainScope-XAI is a research prototype that classifies 2D brain MRI JPEG images into four labels supplied by this dataset. Its image-level metrics and Grad-CAM maps have not been validated for patient-level diagnosis or use on new people.

The platform implements a 7-stage image-level optimization protocol evaluating ResNet-18, contrast preprocessing, augmentation, and class weighting. Layer-4 Grad-CAM provides exploratory attribution maps. Subject independence has not been established because subject IDs are unavailable.

---

## Table of Contents

- [Executive Summary & Core Results](#executive-summary--core-results)
- [System Architecture (One-View Pipeline)](#system-architecture-one-view-pipeline)
- [Dataset Composition & Class Imbalance](#dataset-composition--class-imbalance)
- [Mathematical Foundations & Theoretical Formulations](#mathematical-foundations--theoretical-formulations)
- [The 7-Stage Scientific Optimization Arc](#the-7-stage-scientific-optimization-arc)
- [Training Methodology & Optimization Protocol](#training-methodology--optimization-protocol)
- [Preprocessing & Augmentation Engineering](#preprocessing--augmentation-engineering)
- [BrainScope-XAI: Preprocessing, Augmentation & Explainability Views](#brainscope-xai-preprocessing-augmentation--explainability-views)
  - [1. Preprocessing Views: Comparative Filter Analysis](#1-preprocessing-views-comparative-filter-analysis)
  - [2. Augmentation Views: The Over-Augmentation Penalty](#2-augmentation-views-the-over-augmentation-penalty)
  - [3. Grad-CAM Views Across Disease Stages](#3-grad-cam-views-across-disease-stages)
  - [4. Multi-Model Saliency Comparison](#4-multi-model-saliency-comparison)
  - [5. Research Web Application](#5-research-web-application)
- [Stage 6 Validation Optimization & Leaderboard](#stage-6-validation-optimization--leaderboard)
- [Stage 7 Historical Internal Test](#stage-7-historical-internal-test)
  - [Seed-by-Seed Performance Metrics](#seed-by-seed-performance-metrics)
  - [Benchmark Comparison Against Predeclared Baselines](#benchmark-comparison-against-predeclared-baselines)
  - [Disease-Stage Class Breakdown](#disease-stage-class-breakdown)
  - [Confusion Matrix & Error Topology](#confusion-matrix--error-topology)
  - [Stage 7 Final Test Evaluation 4-Panel Visualization](#stage-7-final-test-evaluation-4-panel-visualization)
- [Paired Statistical Significance (McNemar's Test)](#paired-statistical-significance-mcnemars-test)
- [Prediction Confidence & Uncertainty Estimation](#prediction-confidence--uncertainty-estimation)
- [Repository Structure](#repository-structure)
- [Quickstart & Reproduction Guide](#quickstart--reproduction-guide)
- [Evidence and Intended Use](#evidence-and-intended-use)
- [License](#license)

---

## Executive Summary & Core Results

On a **previously consulted internal test set** of 960 axial images (15% stratified split), the validation-selected `raw_rot5` pipeline has these recorded results:

- **Peak Test Accuracy:** **97.50%** (936 out of 960 scans correctly classified; Seed 17).
- **Mean Test Accuracy:** **96.56% ± 1.20%** across three independent random seeds (`17, 42, 2026`).
- **Peak Macro-Averaged F1-Score:** **98.20%** (Mean: **96.58% ± 1.97%**). The Moderate class has few examples, so its class-level estimates are uncertain.
- **Moderate Dementia Sensitivity:** **100.0% recall and precision** in the reported peak run's small internal Moderate class; this is not a guarantee for new images.
- **Paired internal comparison:** Against the raw no-augmentation control, seed 17 had 44 versus 18 discordant images ($\chi^2 = 10.081$, nominal $p = 0.001498$, matched odds ratio $= 2.44$). Subject clustering is unknown.
- **Softmax scores:** Mean top-class softmax score is **97.58%** on correct predictions and **71.51%** on incorrect predictions in the reported test run. Probability calibration has not been established.

---

## System Architecture (One-View Pipeline)

The entire classification and visual explainability pipeline operates as a unified, deterministic framework. The diagram below displays the end-to-end data flow in a single horizontal viewport, spanning raw slice ingestion, online regularized augmentation, deep residual feature extraction, class-weighted loss optimization, and gradient-based localization.

```mermaid
flowchart LR
    subgraph P1 ["1. Input Ingestion"]
        direction TB
        A["2D Axial Brain MRI<br/>128x128 Grayscale"] --> B["Bilinear Rescale<br/>224x224x3 RGB"]
        B --> C["ImageNet Normalization<br/>mu=[0.485, 0.456, 0.406]<br/>sigma=[0.229, 0.224, 0.225]"]
    end

    subgraph P2 ["2. Augmentation Policy"]
        direction TB
        D{"Execution Mode"}
        D -->|"Training"| E["Random Rotation<br/>[-5 deg, +5 deg]"]
        D -->|"Val / Test"| F["Deterministic<br/>No random augmentation"]
    end

    subgraph P3 ["3. ResNet-18 Backbone"]
        direction TB
        G["Conv1 + MaxPool<br/>7x7, 64-ch, stride 2"] --> H["Residual Stages L1-L3<br/>BasicBlock 64 to 256 ch"]
        H --> I["Residual Stage L4<br/>BasicBlock 512 ch Maps"]
    end

    subgraph P4 ["4. Classifier Head & Loss"]
        direction TB
        J["Global Average Pool<br/>512-dim Feature Vector"] --> K["Linear Classifier Head<br/>4 Disease Stage Logits"]
        K --> L["Inverse-Weighted CE Loss<br/>w_c = [1.79, 24.89, 0.50, 0.71]"]
    end

    subgraph P5 ["5. Explainability Branch (XAI)"]
        direction TB
        M["Feature Activations A_k<br/>model.layer4[-1]"]
        N["Target Gradients<br/>dY_c / dA_k"]
        M & N --> O["Layer-4 Grad-CAM Saliency<br/>ReLU(Sum alpha_k * A_k)"]
    end

    C --> D
    E --> G
    F --> G
    I --> J
    I -.-> M
    K -.-> N
```

### Architectural Component Walkthrough:
1. **Input Ingestion:** 8-bit raw grayscale axial slices ($128 \times 128$) are converted to 3-channel tensors, bilinearly rescaled to $224 \times 224$, and normalized using standard ImageNet channel statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
2. **Augmentation policy:** Random rotation within five degrees during training only. Evaluation retains deterministic resizing and normalization.
3. **Deep Feature Extractor:** ResNet-18 initialized with torchvision ImageNet weights. The network consists of an initial $7 \times 7$ convolution, max pooling, and four residual stages with skip connections producing 512-dimensional feature maps at `layer4`.
4. **Classification Head:** Global Average Pooling (GAP) collapses the spatial dimensions of `layer4` into a 512-dimensional vector, followed by a linear classification layer mapping to 4 disease logits.
5. **Loss formulation:** Inverse-frequency cross-entropy weights are computed from training counts only, giving more weight to errors on rare dataset labels.
6. **Interpretability Branch:** Gradient backpropagation from the target class logit to the final residual block (`layer4[-1]`), generating rectified class activation heatmaps overlaying ventricular and temporal regions.

---

## Dataset Composition & Class Imbalance

The benchmark utilizes 6,400 structural 2D axial brain MRI scans categorized across four progressive stages of neurodegeneration. Data splitting follows a strict 70/15/15 stratified division preserved via immutable SHA-256 manifest validation (`Dataset/splits/splits.csv`).

```text
Total Cohort (N = 6,400 Scans)
  |-- Training Split   (70%): 4,480 scans (Model Optimization)
  |-- Validation Split (15%):   960 scans (Hyperparameter & Checkpoint Selection)
  \-- Test Split       (15%):   960 scans (Frozen Holdout Benchmark)
```

### Stratified Split Distribution & Loss Weights

The dataset exhibits a severe 50:1 class imbalance between Non Demented controls (50.0%) and Moderate Demented cases (1.0%). To prevent minority-class suppression, loss weights are calculated exclusively from training counts.

| Class Identifier | Dataset label | Total images | Image share | Train Split (70%) | Validation Split (15%) | Test Split (15%) | Training Weight ($w_c$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Mild Demented** | 896 | 14.00% | 627 | 134 | 135 | **1.7863** |
| **1** | **Moderate Demented** | 64 | 1.00% | 45 | 10 | 9 | **24.8889** |
| **2** | **Non Demented** | 3,200 | 50.00% | 2,240 | 480 | 480 | **0.5000** |
| **3** | **Very Mild Demented** | 2,240 | 35.00% | 1,568 | 336 | 336 | **0.7143** |
| **Total** | **All Categories** | **6,400** | **100.00%** | **4,480** | **960** | **960** | **Balanced Sum** |

---

## Mathematical Foundations & Theoretical Formulations

### 1. Inverse-Frequency Class Weighting
To adjust the gradient penalty proportionally to class scarcity, weights $w_c$ for class $c \in \{0, 1, 2, 3\}$ are formulated as:

$$w_c = \frac{N_{\text{train}}}{K \times N_c}$$

where $N_{\text{train}} = 4,480$ is the total number of training samples, $K = 4$ is the number of classes, and $N_c$ is the frequency of class $c$ in the training split:
- $w_{\text{Mild}} = 4480 / (4 \times 627) = 1.7863$
- $w_{\text{Moderate}} = 4480 / (4 \times 45) = 24.8889$
- $w_{\text{Non}} = 4480 / (4 \times 2240) = 0.5000$
- $w_{\text{VeryMild}} = 4480 / (4 \times 1568) = 0.7143$

### 2. Weighted Cross-Entropy Loss
For ground-truth one-hot target vector $\mathbf{y}$ and predicted probability vector $\hat{\mathbf{y}}$, the weighted objective function minimized during backpropagation is:

$$\mathcal{L}_{\text{WCE}}(\mathbf{y}, \hat{\mathbf{y}}) = - \sum_{c=0}^{K-1} w_c \, y_c \log(\hat{y}_c)$$

### 3. Balanced Accuracy (Macro Recall)
Balanced accuracy represents the unweighted arithmetic mean of recall across all classes, preventing majority-class dominance:

$$\text{Balanced Accuracy} = \frac{1}{K} \sum_{c=0}^{K-1} \text{Recall}_c = \frac{1}{K} \sum_{c=0}^{K-1} \frac{TP_c}{TP_c + FN_c}$$

### 4. Macro-Averaged F1-Score
The primary model selection guardrail, treating each disease stage with equal importance (25%):

$$\text{Macro-F1} = \frac{1}{K} \sum_{c=0}^{K-1} \text{F1}_c, \quad \text{where} \quad \text{F1}_c = 2 \times \frac{\text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

### 5. Wilson Score Confidence Interval for Accuracy
For $k$ correct classifications out of $n$ total test instances ($n = 960$), the two-sided 95% confidence interval ($z = 1.96$) is computed as:

$$\text{CI}_{0.95}(\hat{p}) = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \quad \text{where} \quad \hat{p} = \frac{k}{n}$$

### 6. Paired McNemar Test with Edwards Continuity Correction
To compare whether model $A$ significantly outperforms model $B$ on the identical test images:

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}, \quad \text{with} \quad df = 1$$

where $b$ is the count of scans where Model $A$ is correct and Model $B$ is wrong, and $c$ is the count where Model $B$ is correct and Model $A$ is wrong. The corresponding odds ratio and its two-sided 95% confidence interval are:

$$\text{OR} = \frac{b}{c}, \quad \text{CI}_{0.95}(\text{OR}) = \exp\left(\ln(\text{OR}) \pm 1.96 \sqrt{\frac{1}{b} + \frac{1}{c}}\right)$$

### 7. Layer-4 Grad-CAM Activation Formulation
For class score $Y^c$ prior to softmax, the neuron importance weight $\alpha_k^c$ for feature map $A^k$ of spatial dimensions $U \times V$ in `layer4[-1]` is:

$$\alpha_k^c = \frac{1}{U \times V} \sum_{i=1}^U \sum_{j=1}^V \frac{\partial Y^c}{\partial A_{i,j}^k}$$

The visual localization map $L_{\text{Grad-CAM}}^c$ is synthesized via a rectified linear combination:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$

---

## The 7-Stage Scientific Optimization Arc

The historical work used a seven-stage empirical progression with three fixed seeds (`17, 42, 2026`). Stages 2–6 used validation for selection; Stage 7 consulted the internal test set. Further choices in this continuation used validation only.

| Stage | Milestone Objective | Experimental Arms Tested | Key Findings & Quantitative Decision |
| :---: | :--- | :--- | :--- |
| **1** | **Data Audit & Path Repair** | File integrity check; manifest path validation; coarse hash grouping. | Verified 6,400 images (0 corrupted) and repaired paths. Found **543 cross-split groups with matching coarse dHash values**; duplicates and subject overlap were not verified. |
| **2** | **Baseline Reproducibility** | `raw_no_aug` vs. `raw_rot10_legacy` across seeds 17, 42, 2026. | `raw_no_aug` established **95.49% ± 0.75%** Val Acc. Legacy $\pm 10^\circ$ rotation exhibited $3\times$ higher variance (±2.26%) and missed Moderate scans. |
| **3** | **Preprocessing Ablation** | Raw grayscale, global HE, CLAHE (clip 1.5, 2.0, 2.5; tile $8\times 8$). | Without augmentation, HE averaged 95.21% accuracy, raw 95.49%, CLAHE 1.5 95.66% (96.41% macro-F1). These results describe these JPEGs. |
| **4** | **Augmentation Ablation** | Rotation and affine transforms on raw and CLAHE inputs. | Raw with training rotation within five degrees averaged 96.91% validation accuracy and 97.66% macro-F1. No anatomical endpoint was measured. |
| **5** | **Historical imbalance comparison** | Unweighted Cross-Entropy, Inverse-Frequency Weights, Balanced Sampler on CLAHE + rotation. | The later continuation repeated this comparison on the actual raw + ±5° candidate and kept class weights based on validation consistency. |
| **6** | **Pipeline Optimization** | Leaderboard of top candidate configurations on Validation ($N=960). | **`raw_rot5` ranked first** by mean validation Macro-F1 (97.66%) and Accuracy (96.91%). |
| **7** | **Internal Test Evaluation** | Evaluation of frozen `raw_rot5` vs. baselines on 960 internal test images. | Recorded **97.50% peak accuracy** (936/960) and **96.56% ± 1.20% mean accuracy**. This set has been consulted and is not an untouched final test. |

The CLAHE 2.0 and 2.5 settings produced identical pixel arrays on all 5,440 train and validation images in a continuation recheck. They are two recorded settings but only one distinct input treatment on these images. No test images were used in that check.

---

## Training Methodology & Optimization Protocol

The recorded settings support reruns; bit-identical results across hardware and software versions are not established.

### Hyperparameter Configuration

| Hyperparameter Parameter | Technical Value | Engineering Rationale |
| :--- | :--- | :--- |
| **Base Architecture** | ResNet-18 (Torchvision Weights) | ImageNet initialization and a four-class head. |
| **Optimizer** | Adam ($\beta_1=0.9, \beta_2=0.999$) | Rapid convergence on transfer learning representations. |
| **Initial Learning Rate** | $\eta = 1 \times 10^{-4}$ | Fixed training setting. |
| **Mini-Batch Size** | 16 samples | Training images per batch. |
| **Maximum Epochs** | 8 epochs | Training budget per run. |
| **Early Stopping** | Patience $= 5$ epochs | Monitored on Validation Macro-Averaged F1-Score. |
| **Checkpoint Policy** | Best Validation Macro-F1 | Selects checkpoint optimizing minority-class sensitivity over raw accuracy. |
| **Loss Weighting** | Inverse-frequency $w_c$ | $w = [1.7863, 24.8889, 0.5000, 0.7143]$ derived exclusively from training set. |
| **CuDNN Execution** | `deterministic = True`, `benchmark = False` | Requests deterministic kernels in the recorded environment. |
| **DataLoader Seeds** | `torch.Generator().manual_seed(seed)` | Seed worker function guarantees deterministic batch sample ordering. |

### Training Dynamics & Loss Convergence

The figure below illustrates the training and validation trajectory across the baseline, CLAHE, and Global HE conditions:

![Training Curves Comparison](results/comparison/training_curves_comparison.png)

- **Rapid Initial Convergence:** Weighted cross-entropy drives training loss from $>1.10$ down to $<0.15$ within the first 3 epochs.
- **Interpretation:** Training curves describe the runs shown. They do not measure performance on new patients.

---

## Preprocessing & Augmentation Engineering

These experiments changed the pixel values or orientation of exported JPEGs, not the underlying MRI acquisition.

### 1. Contrast Preprocessing Analysis
- **Raw grayscale:** Uses decoded JPEG intensities without histogram equalization.
- **Global HE:** Remaps grayscale intensities using the whole-image histogram.
- **CLAHE:** Applies contrast-limited local equalization on an eight-by-eight tile grid. No tissue segmentation or scanner-noise measurements were made.

### 2. Augmentation & The Over-Augmentation Penalty
Training-only rotations and affine transforms were compared by validation scores across three seeds. The selected recipe used five-degree rotation. The experiments did not test a biological explanation for differences between recipes.

---

## BrainScope-XAI: Preprocessing, Augmentation & Explainability Views

These panels illustrate contrast filters, training augmentation and exploratory Grad-CAM for the four dataset labels.

### 1. Preprocessing Views: Comparative Filter Analysis

In Stage 3, we evaluated Global Histogram Equalization (HE) and Contrast Limited Adaptive Histogram Equalization (CLAHE) at multiple clip limits against original raw scans.

![Preprocessing Comparison Panel](results/experiments/preprocessing_panels/preprocessing_comparison_panel.png)

#### Filter Characteristics:
- **Left-to-right comparisons:** The panel illustrates how the filters change image contrast; it does not establish improved tissue discrimination or diagnostic quality.

---

### 2. Augmentation Views: The Over-Augmentation Penalty

In Stage 4, training-only transforms were benchmarked to identify the optimal regularization threshold.

![Augmentation Examples Panel](results/experiments/augmentation_panels/augmentation_examples_panel.png)

#### Augmentation Insights:
- The examples illustrate training transforms. The measured outcome was image-label agreement, not anatomical validity or the cause of an individual error.

---

### 3. Grad-CAM Views Across Disease Stages

Layer-4 Grad-CAM uses `model.layer4[-1]` to show exploratory attribution for a model score. These examples have no expert localization reference; neither bright nor dark regions establish an anatomical finding.

| Dataset label | Archived input and overlay |
| :--- | :---: |
| **Moderate Demented** | ![Moderate Grad-CAM](results/gradcam/Moderate/Moderate_1.png) |
| **Mild Demented** | ![Mild Grad-CAM](results/gradcam/Mild/Mild_1.png) |
| **Very Mild Demented** | ![Very Mild Grad-CAM](results/gradcam/Very%20Mild/Very%20Mild_1.png) |
| **Non Demented** | ![Non Demented Grad-CAM](results/gradcam/Non%20Demented/Non%20Demented_1.png) |

---

### 4. Multi-Model Saliency Comparison

The following historical Grad-CAM panel compares older baseline, HE, and CLAHE checkpoints. Its visual patterns are exploratory and do not verify that any model focuses on clinically meaningful anatomy:

![Multi-Model Grad-CAM Comparison](results/gradcam/comparison/Moderate/sample_1_comparison.png)

---

### 5. Research Web Application

BrainScope-XAI provides a research image-classification interface featuring:
- **Run locally:** From this checkout use `python run_app.py`. Set `BRAINX_PORT` to choose another free localhost port. JPEG and PNG uploads are limited to 10 MiB and 16 megapixels. New reports go into per-run folders under `results/app_runs` (override with `BRAINX_RUNS_DIR` for verification).
- **Current app:** The validation-selected, class-weighted raw + ±5° seed 17 checkpoint supplies the primary result and PDF. The archived HE and CLAHE ResNet-18 checkpoints also score the same scan with their own filtered inputs and Grad-CAM overlays. These are live reference results, not an ensemble. The older raw baseline remains archived. See the [validation selection report](results/continuation/raw_rot5_imbalance/validation_selection_report.md).
- **Dynamic Grad-CAM Rendering:** Computes exploratory saliency maps on user-uploaded JPEG or PNG images and provides opacity-controlled overlays.
- **Research PDF report:** Exports the selected model's image-level prediction, uncalibrated softmax scores, and exploratory Grad-CAM map with the limits of the evidence stated.

---

## Stage 6 Validation Optimization & Leaderboard

The official validation leaderboard synthesized from all candidate combinations across seeds `17, 42, 2026`:

| Rank | Model Pipeline | Preprocessing | Augmentation Policy | Val Macro-F1 (Mean ± Std) | Val Accuracy (Mean ± Std) | Status |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| **1** | **`raw_rot5`** | **Raw Grayscale** | **RandomRotation($\pm 5^\circ$)** | **97.66% ± 0.87%** | **96.91% ± 1.11%** | **Validation leader** |
| 2 | `clahe15_rot5` | CLAHE 1.5, $8\times 8$ | RandomRotation($\pm 5^\circ$) | 96.90% ± 0.52% | 95.69% ± 0.73% | Comparator |
| 3 | `raw_rot10` | Raw Grayscale | RandomRotation($\pm 10^\circ$) | 96.28% ± 2.24% | 96.15% ± 2.26% | High variance |
| 4 | `raw_no_aug` | Raw Grayscale | None | 96.21% ± 0.47% | 95.49% ± 0.75% | Control |

![Stage 6 Validation Leaderboard Panel](results/experiments/stage6_validation_leaderboard_panel.png)

---

## Stage 7 Historical Internal Test

The frozen `raw_rot5` and comparison pipelines were evaluated historically on the same 960 previously consulted internal test images, with no random test augmentation.

### Seed-by-Seed Performance Metrics (`raw_rot5`)

| Evaluation Seed | Correct / Total | Test Accuracy | 95% Wilson Confidence Interval | Test Macro-F1 | Test Balanced Accuracy | Moderate Recall ($N=9$) | Moderate Precision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seed 17 (Peak)** | **936 / 960** | **97.50%** | **[96.31%, 98.31%]** | **98.20%** | **98.31%** | **100.0% (9/9)** | **100.0%** |
| **Seed 42** | **931 / 960** | **96.98%** | **[95.70%, 97.89%]** | **97.15%** | **98.02%** | **100.0% (9/9)** | **100.0%** |
| **Seed 2026** | **914 / 960** | **95.21%** | **[93.67%, 96.39%]** | **94.38%** | **93.66%** | **88.9% (8/9)** | **100.0%** |
| **Mean ± Std** | **927.0 ± 11.5** | **96.56% ± 1.20%** | — | **96.58% ± 1.97%** | **96.66% ± 2.61%** | **96.30% ± 6.42%** | **100.0% ± 0.0%** |

### Benchmark Comparison Against Predeclared Baselines

| Model Pipeline Code | Input Preprocessing | Online Augmentation Policy | Test Accuracy (Mean ± Std) | Test Macro-F1 (Mean ± Std) | Test Balanced Accuracy | Moderate Recall |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`raw_rot5`** *(Winner)* | **Original Grayscale** | **RandomRotation($\pm 5^\circ$)** | **96.56% ± 1.20%** | **96.58% ± 1.97%** | **96.66% ± 2.61%** | **96.30% ± 6.42%** |
| `clahe15_rot5` | CLAHE 1.5, $8\times 8$ | RandomRotation($\pm 5^\circ$) | 95.80% ± 0.90% | 96.34% ± 0.42% | 95.92% ± 0.63% | 96.30% ± 6.42% |
| `raw_rot10` | Original Grayscale | RandomRotation($\pm 10^\circ$) [Legacy] | 96.11% ± 1.67% | 95.38% ± 2.49% | 95.04% ± 2.56% | 92.59% ± 6.42% |
| `raw_no_aug` | Original Grayscale | None [Baseline Control] | 94.72% ± 0.42% | 93.97% ± 1.69% | 93.05% ± 3.55% | 88.89% ± 11.11% |

![Comparative Model Metrics Bar](results/comparison/model_metrics_comparison_bar.png)

### Disease-Stage Class Breakdown (`raw_rot5` Across 3 Seeds)

| Disease Category | Total Test Scans | Average Recall | Average Precision | Average F1-Score | Peak Run Recall (Seed 17) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Moderate Demented** | 9 | **96.30%** | **100.00%** | **98.04%** | **100.00% (9 / 9)** |
| **Mild Demented** | 135 | **97.53%** | **92.02%** | **94.65%** | **98.52% (133 / 135)** |
| **Very Mild Demented** | 336 | **96.43%** | **96.37%** | **96.39%** | **97.62% (328 / 336)** |
| **Non Demented** | 480 | **96.39%** | **98.09%** | **97.23%** | **97.08% (466 / 480)** |

### Confusion Matrix & Error Topology

```text
                        Predicted Class
Actual Class        Mild    Mod    Non    VeryMild    Total    Class Recall
Actual Mild          133      0      1        1        135        98.5%
Actual Moderate        0      9      0        0          9       100.0%
Actual Non Dem         3      0    466       11        480        97.1%
Actual Very Mild       0      0      8      328        336        97.6%
```

- **Diagonal accuracy:** 936 image labels matched; 24 did not.
- **Error distribution:** 19 of the 24 errors (79.2%) were between Non Demented and Very Mild Demented. Their clinical cause is unknown.
- **Moderate recall:** 9/9 in this run; seed 2026 recorded 8/9 on the same nine images. These are not estimates from independent patients.

![Comparative Confusion Matrices](results/comparison/all_confusion_matrices.png)

### Stage 7 Final Test Evaluation 4-Panel Visualization

![Stage 7 Final Test Evaluation Panel](results/evaluation/final_test_evaluation_panel.png)

---

## Paired Statistical Significance (McNemar's Test)

The table reproduces nominal paired image-level tests on the same 960 internal images. Verdicts use unadjusted thresholds; unknown patient clustering and multiple comparisons limit interpretation. Wilson and bootstrap intervals likewise do not establish precision on new patients or sites.

| Paired Model Comparison | Evaluation Seed | Contingency Matrix ($n_{00}, b, c, n_{11}$) | McNemar $\chi^2$ | $p$-value | Odds Ratio (95% CI) | Net Accuracy Gain (95% CI) | Statistical Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`raw_rot5` vs. `raw_no_aug`** | **Seed 17** | **892, 44, 18, 6** | **10.081** | **0.001498** | **2.44 [1.41, 4.23]** | **+2.71% [+1.11%, +4.31%]** | **Significant ($p < 0.01$)** |
| `raw_rot5` vs. `raw_no_aug` | Seed 42 | 893, 38, 20, 9 | 4.983 | 0.025601 | 1.90 [1.11, 3.27] | +1.88% [+0.32%, +3.43%] | Significant ($p < 0.05$) |
| **`raw_rot5` vs. `raw_rot10`** | **Seed 42** | **888, 43, 19, 10** | **8.532** | **0.003489** | **2.26 [1.32, 3.88]** | **+2.50% [+0.90%, +4.10%]** | **Significant ($p < 0.01$)** |
| `raw_rot5` vs. `clahe15_rot5`| Seed 17 | 898, 38, 20, 4 | 4.983 | 0.025601 | 1.90 [1.11, 3.27] | +1.88% [+0.32%, +3.43%] | Significant ($p < 0.05$) |
| `raw_rot5` vs. `clahe15_rot5`| Seed 42 | 895, 36, 17, 12 | 6.113 | 0.013418 | 2.12 [1.19, 3.77] | +1.98% [+0.50%, +3.46%] | Significant ($p < 0.05$) |

---

## Prediction Confidence & Uncertainty Estimation

The following descriptive softmax scores come from the previously consulted internal test set. They do not establish calibration or a reliable probability of correctness.

| Prediction Outcome | Sample Count | Mean Top-Class Softmax | Median Top-Class Softmax | Standard Deviation | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Correct classification** | 936 images | **97.58%** | **99.81%** | ±7.42% | Descriptive score for this internal sample. |
| **Incorrect classification** | 24 images | **71.51%** | **73.66%** | ±14.83% | Errors can still receive high softmax scores. |

No clinical triage threshold has been validated. Calibration and threshold assessment must use validation data and should be reported separately from accuracy.

---

## Repository Structure

```text
BRAINSCOPE-XAI/
├── checkpoints/
│   ├── resnet18_frozen_winner.pth      # Top frozen model weights (Seed 17, 97.50% Acc)
│   ├── resnet18_baseline.pth           # Archived older raw baseline, not the selected checkpoint
│   ├── resnet18_clahe.pth              # CLAHE benchmark weights
│   └── resnet18_he.pth                 # Histogram Equalization benchmark weights
├── Dataset/
│   ├── Mild_Demented/                  # 896 axial images
│   ├── Moderate_Demented/              # 64 axial images
│   ├── Non_Demented/                   # 3,200 axial images
│   ├── Very_Mild_Demented/             # 2,240 axial images
│   └── splits/
│       └── splits.csv                  # Audited 70/15/15 stratified manifest (SHA-256 verified)
├── implementation_prompts/             # Historical stage specifications
│   ├── 00_START_HERE.md
│   ├── 01_data_and_split_audit.md
│   ├── 02_reproducible_training_baseline.md
│   ├── 03_preprocessing_ablation.md
│   ├── 04_augmentation_ablation.md
│   ├── 05_imbalance_and_training_stability.md
│   ├── 06_validation_led_pipeline_optimization.md
│   └── 07_final_accuracy_evaluation.md
├── results/
│   ├── audit/                          # Stage 1 audit and coarse hash groups
│   ├── experiments/                    # Stages 2-6 manifests, training histories & summaries
│   │   ├── experiment_ledger.csv       # Master 48-run immutable experiment ledger
│   │   ├── validation_leaderboard.csv  # Stage 6 official validation leaderboard
│   │   ├── frozen_pipeline_config.json # Stage 6 locked winning parameters
│   │   ├── preprocessing_panels/       # Stage 3 visual comparison panels
│   │   └── augmentation_panels/        # Stage 4 visual before/after panels
│   ├── evaluation/                     # Stage 7 final test evaluation deliverables
│   │   ├── confidence_intervals.json   # Wilson score & bootstrap 95% CIs
│   │   ├── mcnemar_paired_comparisons.json # McNemar chi-square & odds ratios
│   │   ├── final_test_aggregates.csv   # Aggregated metrics (Mean +/- Std)
│   │   ├── test_predictions_frozen_winner.csv # Per-image predictions (2,880 rows)
│   │   └── final_test_evaluation_panel.png    # 4-panel high-resolution metric figure
│   ├── comparison/                     # Comparative training curves and confusion matrices
│   └── gradcam/                        # Layer-4 Grad-CAM saliency heatmaps & multi-model comparisons
├── src/
│   ├── api/                            # FastAPI backend service
│   ├── data/                           # Dataset loaders and integrity validators
│   ├── evaluation/
│   │   └── stage7_final_test_evaluation.py # Stage 7 test evaluation pipeline
│   ├── explainability/                 # Layer-4 Grad-CAM implementation
│   ├── models/                         # ResNet-18 model definition
│   └── training/
│       ├── stage2_baseline.py          # Stage 2 training script
│       ├── stage3_preprocessing.py     # Stage 3 preprocessing ablation
│       ├── stage4_augmentation.py      # Stage 4 augmentation ablation
│       ├── stage5_imbalance.py         # Stage 5 class weighting & sampler loop
│       └── stage6_optimization.py      # Stage 6 leaderboard compilation
├── show_results.py                     # Interactive CLI terminal dashboard
├── run_app.py                          # Web application launcher
├── START_BRAINX.bat                    # 1-Click Windows execution script
└── STOP_BRAINX.bat                     # 1-Click clean shutdown utility
```

---

## Quickstart & Reproduction Guide

### Environment Installation

```powershell
# Clone the repository
git clone https://github.com/Photonic-Mouse/BrainX.git
cd BrainX

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install PyTorch with CUDA acceleration
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install supporting dependencies
pip install opencv-python pandas scikit-learn scipy matplotlib seaborn fastapi uvicorn
```

### Reproducing the Experiments

```powershell
# 1. Run Data Audit & Path Verification (Stage 1)
python results/audit/run_stage1_audit.py

# 2. Run Preprocessing Ablation (Stage 3)
python -m src.training.stage3_preprocessing

# 3. Run Augmentation Ablation (Stage 4)
python -m src.training.stage4_augmentation

# 4. Run Imbalance Mitigation Loop (Stage 5)
python -m src.training.stage5_imbalance

# 5. Compile Validation Leaderboard (Stage 6)
python -m src.training.stage6_optimization

# Historical Stage 7 command; use archived results, not a rerun, for Phase 2.1
python -m src.evaluation.stage7_final_test_evaluation
```

### Viewing the Terminal Dashboard

To inspect the formatted terminal dashboard summarizing all datasets, splits, confidence intervals, confusion matrices, and McNemar tests:

```powershell
python show_results.py
```

### Launching the Interactive Web UI

```powershell
# 1-Click Windows Launcher:
.\START_BRAINX.bat

# Or manual launch via Python:
python run_app.py
```
Open your browser to `http://127.0.0.1:8000` to run the validation-selected model, view its exploratory Grad-CAM overlay, and export a research PDF report.

---

## Evidence and Intended Use

These disclosures describe evidence limits, not checklist certification or regulatory clearance.

1. **Previously consulted internal test set:** Earlier project experiments already evaluated these 960 images. They cannot become an untouched external evaluation cohort.
2. **Unknown Subject Overlap:** The audit found 543 cross-split groups sharing a coarse dHash value. These are unverified image-match candidates, not proven duplicates. Without subject IDs, subject overlap is unknown. Image-level accuracy does not establish performance on new people.
3. **Resolution:** One image changes accuracy by about 0.104 percentage points. This granularity is not evidence for or against leakage.
4. **Intended use:** Image classification and exploratory attribution research only. Not for clinical diagnosis, triage or sign-off.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
