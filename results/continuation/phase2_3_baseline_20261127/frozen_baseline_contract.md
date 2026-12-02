# Frozen ResNet-18 comparator contract

This contract defines **the existing Phase 1 frozen-weight comparator**, not a trained Phase 2 model. Machine-readable form: [frozen_baseline_contract.json](frozen_baseline_contract.json). Its `source_sha256` values pin the relevant bytes in the pre-existing working checkout at contract creation, not a clean release. Phase 2.3 execution is not authorized.

## Model and labels

- Checkpoint: `checkpoints/resnet18_frozen_winner.pth`; SHA-256 `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f`.
- Torchvision ResNet-18, four logits, head loaded from this state dict. Phase 1 training began from `ResNet18_Weights.DEFAULT` (ImageNet); inference constructs with `pretrained=False` then loads the checkpoint.
- Output index order, verified against [input pipeline](../../../src/inference/input_pipeline.py): `0 Mild Demented`, `1 Moderate Demented`, `2 Non Demented`, `3 Very Mild Demented`. These are names, not an independently validated diagnostic crosswalk.
- Phase 1 selected seed 17 (`raw_rot5_seed17`), epoch 7 of at most 8, Adam at `1e-4`, batch 16 and inverse-train-frequency cross-entropy weights `[1.7862838915470494, 24.88888888888889, 0.5, 0.7142857142857143]`. Recipe comparison used seeds 17/42/2026 and Phase 1 validation only. The recorded alternative rule is in [selection.json](../raw_rot5_imbalance/selection.json); the [training manifest](../../experiments/raw_rot5_seed17/run_manifest.json) records the selected run.
- Training-only `RandomRotation(5)` is excluded from evaluation/inference. The training scripts request deterministic cuDNN settings when seeding training; this does not establish cross-device bitwise reproducibility.

## Input and output

The [API](../../../src/api/app.py) permits `.jpg`, `.jpeg`, `.png`, verifies JPEG/PNG content, limits uploads to 10 MiB and 16 megapixels, and fully decodes. The [inference pipeline](../../../src/inference/input_pipeline.py) decodes with OpenCV `IMREAD_GRAYSCALE`, replicates the gray channel to RGB, converts to PIL, applies torchvision `Resize((224,224))` (bilinear; antialias enabled by observed torchvision 0.21), `ToTensor` float32 `[0,1]`, then ImageNet mean `[.485,.456,.406]` and standard deviation `[.229,.224,.225]` normalization. No random inference transform.

The engine sets `.eval()`, loads checkpoint tensors on CPU and chooses CUDA when `torch.cuda.is_available()`, else CPU. At verification the environment was Python 3.11.9, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, OpenCV 4.8.0, NumPy 1.26.4 and Pillow 11.3.0; CUDA was available on Quadro T2000. These are observed versions, not a lockfile.

Current runtime reported `cudnn.benchmark=False` and `cudnn.deterministic=False`; it does not enable `torch.use_deterministic_algorithms`. The model is in evaluation mode and no random augmentation is used, but deterministic kernels and identical outputs across hardware are **not guaranteed**. The API obtains scores through Grad-CAM's gradient-enabled forward path; Grad-CAM at `layer4[-1]` is optional exploratory attribution, not an anatomical claim. Prediction scores are four-way softmax and remain **uncalibrated**.

**Comparator distinction:** if later applied without updates to a permitted Phase 2 development cohort, report “unchanged Phase 1 frozen weights, applied to Phase 2 development data.” A ResNet-18 optimized using Phase 2 patient training groups is a separate **Phase 2-refitted ResNet-18**. It needs a new checkpoint, manifest, seeds and contract, and cannot be described as this frozen comparator. Phase 2.3 trained neither.
