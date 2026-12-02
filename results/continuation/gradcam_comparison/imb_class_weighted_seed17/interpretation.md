# Paired validation Grad-CAM review

Selected checkpoint: `checkpoints/resnet18_frozen_winner.pth`. Reference: `results\continuation\gradcam_reference\gradcam_raw_no_aug_seed17`. Both models received the same unaugmented validation images and deterministic input transform.

The panel includes available correct and incorrect prediction categories. Grad-CAM appearance is exploratory and does not establish anatomical or clinical validity. No test images were used.

Visual review of the eight-row panel found broad central activations in many cases, with changes in position and extent between the no-augmentation and ±5° models. The overlays remain coarse at this layer resolution. This observation is not evidence that either model uses clinically meaningful anatomy.
