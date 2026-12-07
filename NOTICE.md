# Third-party code, models and data

Our own code is MIT (see LICENSE).

## Data (none is redistributed here)
- **DADA-2000** (road-accident dashcam videos with driver-attention data; Fang et al.), obtained through the Hugging Face dataset `JeffreyChou/MM-AU` (Fang et al., multimodal accident-understanding dataset). Research use; exact terms not re-read here (unverified). The ViT-S model in this repo was trained on it, so the ViT-S weights are research-only. No DADA-2000 frames are included.
- **TUM DAD** (Driver Anomaly Detection, front infrared cabin camera, Kopuklu et al., WACV 2021). Research licence; redistribution of frames is not assumed, so **no DAD frames or videos are included**. `results/demo_keypoints_tester1.npz` holds pose keypoints and object boxes derived from Tester1 frames (no pixels); treat it as research-only like the data it comes from. The figures in `media/` are schematic drawings. The pose-head weights were trained on DAD features and are research-only.

## Models and code
- **ViT-S/16** `vit_small_patch16_224.augreg_in21k_ft_in1k` via `timm` (timm: Apache-2.0; weights from the AugReg ViT release, Apache-2.0 as published, not re-checked).
- **YOLO11 / YOLO11-pose** (Ultralytics, AGPL-3.0): used only to compute features; not copied here. If you run `pose_dad/feats_raw.py` you install `ultralytics` and accept its licence.
- coremltools (BSD-3-Clause), PyTorch, scikit-learn, pandas, NumPy: their own licences.
