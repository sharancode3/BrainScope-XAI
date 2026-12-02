# Architecture and compute feasibility

**Proposed primary attention module:** one CBAM block after the final ResNet-18 residual stage (`layer4`) and before global average pooling. CBAM applies channel attention followed by spatial attention to the same 512-channel, nominally 7×7 feature tensor, then multiplies the attention maps into it. This tests one lightweight 2D feature-refinement module while preserving the ResNet-18 input, stem, stages, classifier and patient data. It does not test 3D attention or establish anatomical localization. Method rationale: the original [ECCV 2018 CBAM paper](https://openaccess.thecvf.com/content_ECCV_2018/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.html) proposes sequential channel and spatial attention integrated with a convolutional network.

## Prespecified block dimensions

- Channel attention: shared two-layer MLP, 512 → 32 → 512 (reduction ratio 16), applied to global-average and global-max channel descriptors, summed and sigmoid-gated.
- Spatial attention: channel-wise average/max of the channel-refined tensor, concatenated to two maps, then one 7×7 convolution (2 → 1) and sigmoid gate.
- B is the same four-class ResNet-18 without this module. Both B and C use the same ImageNet ResNet-18 backbone weights, replace the final classifier with four outputs and apply the same seed-specific initialization rule. C’s attention weights use the framework’s recorded default initialization, controlled by the run seed. No attention pretrained weights are assumed.

## Size and hardware

The existing torchvision four-output ResNet-18 has **11,178,564 parameters** (verified by instantiating the model with `pretrained=False`; no forward pass/data). Float32 parameter storage is approximately 42.64 MiB. The proposed CBAM adds:

- Shared channel MLP: `(512×32 + 32) + (32×512 + 512) = 33,312` parameters.
- Spatial 7×7 convolution: `2×1×7×7 + 1 = 99` parameters.
- Total increment: **33,411 parameters**, about 0.30% over the 4-output ResNet-18; C is approximately 11,211,975 parameters or 42.77 MiB of float32 weights.

Observed host: NVIDIA Quadro T2000, 4,294,639,616 reported CUDA bytes (4 GiB), PyTorch 2.6.0+cu124 and torchvision 0.21.0+cu124. Phase 2.4 observed about 61.8 MB allocated after one inference warm-up, which is not a training-memory estimate. ResNet-18 and this small module are plausible for 224×224 batch-16 training on this GPU, but activation/optimizer memory and time on a real cohort remain **unmeasured**. Do not claim training feasibility until an approved development cohort exists and both arms pass the same batch/compute preflight.

Proposed ceiling: B and C each receive two learning-rate candidates × three seeds × up to 20 epochs × batch 16: at most 240 arm-epochs total. A provisional limit of two GPU-hours per run (24 GPU-hours overall) should be reviewed against authorized cohort size before freezing the protocol. Record wall time, peak allocated/reserved memory, examples/second and saved checkpoint size for each run. If that envelope is infeasible, stop and amend it equally for B/C before training. No forward-performance or training timing experiment was performed for this phase.

No optional ViT/Swin is proposed. Cohort size/support, input conversion, pretraining provenance acceptance and available development time are unknown; a whole-backbone comparison would confound attention with architecture/pretraining/capacity. No website integration is proposed.
