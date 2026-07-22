# SiamBAN-MBV2 Agent Guide

## Project Overview

This is a modified version of SiamBAN (CVPR 2020), a Siamese visual tracker.
The original ResNet-50 backbone + AdjustAllLayer + MultiBAN head architecture has
been extended to support MobileNetV2 + AttentionFPN + SimpleConvHead for lightweight
real-time tracking.

### Architecture Variants

| Variant | Backbone | Neck | Head |
|---------|----------|------|------|
| Original Baseline | ResNet-50 | AdjustAllLayer | MultiBAN |
| Original OTB | ResNet-50 | AdjustAllLayer | MultiBAN |
Virtual Env: G:/siamban/venv/Scripts/python.exe
| MBV2+FPN (new) | MobileNetV2 | AttentionFPN | SimpleConvHead |

Configs: experiments/siamban_r50_l234/ (VOT), siamban_r50_l234_otb/ (OTB), siamban_mobilenetv2/ (MBV2+FPN)

---

## Directory Structure

Core source (siamban/):
- core/config.py        YACS config definition
- core/xcorr.py         Cross-correlation ops
- datasets/             Dataset loading, augmentation, point targets
- models/model_builder.py   Assembles backbone+neck+head
- models/backbone/      mobile_v2.py, resnet_atrous.py, alexnet.py
- models/neck/neck.py   AdjustLayer, AdjustAllLayer, AttentionFPN
- models/head/ban.py    MultiBAN, SimpleConvHead, DepthwiseBAN
- models/loss.py        Cross-entropy + IoU loss
- tracker/              SiamBANTracker, base_tracker, tracker_builder
- utils/                LR scheduler, logging, distributed, model_load

Tools (tools/):
- train.py      Distributed training
- test.py       Dataset evaluation
- eval.py       Evaluation metrics
- demo.py       Webcam/video demo
- test_epochs.py Batch testing over epochs

Other:
- toolkit/              Dataset wrappers (VOT, OTB, GOT-10k, LaSOT, etc.)
- experiments/          Configs + model checkpoints
- pretrained_models/    ImageNet-pretrained backbone weights
- demo/bag.avi          Test video

---

## Architecture Detail

### MobileNetV2 Backbone (siamban/models/backbone/mobile_v2.py)

Standard MBV2 with inverted residuals (no dilation in used layers).
- used_layers=[3,5,7]: outputs from layer3, layer5, layer7
- All three outputs at stride 8 (same spatial size)
  - Template (127px): 15x15 for all three
  - Search (255px): 31x31 for all three
- Channel dims: layer3=32, layer5=96, layer7=320

### AttentionFPN Neck (siamban/models/neck/neck.py class AttentionFPN)

All features have same spatial size (no interpolation between levels).
1. 1x1 conv + BN per level to unify channels (to out_channels=128)
2. forward_template(): crop center region from each level, store as kernels
3. forward_search(): depthwise xcorr -> attention heatmap -> FPN fusion -> weighted fusion
4. Outputs: (C3_f, fusion) both 128-channel

### SimpleConvHead (siamban/models/head/ban.py class SimpleConvHead)

Takes fused feature directly (no template-kernel separation).
- 7x7 conv: 31x31 -> 25x25
- cls branch: 3x3 conv + 1x1 conv -> 2 channels
- loc branch: 3x3 conv + 1x1 conv -> 4 channels

### ModelBuilder Compatibility

model_builder.py supports both architectures via hasattr detection:
- AttentionFPN path: neck.forward_template() + neck.forward_search()
- AdjustAllLayer path: neck(zf) / neck(xf) + head(self.zf, xf)

Note: forward() (training) only supports AttentionFPN path.

---

## Configurations

Key YACS fields (siamban/core/config.py):

BACKBONE.TYPE          mobilenetv2 / resnet50 / resnet18 / alexnet
BACKBONE.KWARGS        used_layers=[3,5,7] or [2,3,4]
ADJUST.TYPE            AttentionFPN / AdjustAllLayer
ADJUST.KWARGS          in_channels, out_channels, crop_sizes
BAN.TYPE               SimpleConvHead / MultiBAN
BAN.KWARGS             in_channels, cls_out_channels
MODEL.USE_PATH_B       true=Path B (fusion) / false=Path A (C3_f only)
POINT.STRIDE           8 (always)

---

## Training

Setup:
    export PYTHONPATH=/path/to/siamban:

Prerequisites:
1. Download training datasets (VID, YOUTUBEBB, COCO, DET, GOT10K, LASOT)
2. Crop to 511x511 following PySOT conventions
3. Update paths in siamban/core/config.py under __C.DATASET.*
4. Download pretrained backbones if needed

Run (multi-GPU):
    cd experiments/siamban_mobilenetv2
    CUDA_VISIBLE_DEVICES=0,1,2
    python -m torch.distributed.launch --nproc_per_node=3 --master_port=2333 ../../tools/train.py --cfg config.yaml

---

## Testing & Evaluation

Single Video Demo:
    python tools/demo.py --config experiments/siamban_r50_l234_otb/config.yaml --snapshot experiments/siamban_r50_l234_otb/model.pth --video demo/bag.avi

Dataset Evaluation:
    cd experiments/siamban_r50_l234
    python -u ../../tools/test.py --snapshot model.pth --dataset VOT2018 --config config.yaml

Batch Test:
    seq 10 20 | xargs -I {} echo snapshot/checkpoint_e{}.pth | xargs -I {} python -u ../../tools/test.py --snapshot {} --config config.yaml --dataset VOT2018

Evaluate:
    python ../../tools/eval.py --tracker_path ./results --dataset VOT2018 --num 4 --tracker_prefix ch*

---

## Important Notes

1. Feature size: All three backbone outputs (layer3/5/7) are at stride 8 and have the SAME spatial size. The FPN path does NOT interpolate between levels.

2. Weight loading: ImageNet MBV2 pretrained keys come from torchvision and lack the backbone. prefix. When loading into ModelBuilder, strip the prefix.

3. Head differences: SimpleConvHead takes a single fused feature map; MultiBAN takes separate template+search features and depthwise correlates them.

4. Output dims: cls=[1,2,25,25], loc=[1,4,25,25] (625 anchor-free points at stride 8).

5. Code modifications: model_builder.py handles both neck APIs via hasattr checks. neck.py has had unused F.interpolate calls and dead fuse_c5_to_c4/fuse_c4_to_c3 modules removed.
