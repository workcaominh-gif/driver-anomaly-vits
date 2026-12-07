# driver-anomaly-vits

A negative-result and lesson repo. The goal was a small on-device model that flags driver anomalies from an in-cabin camera. A ViT-S
(ViT-Small, ~22 M parameters, with a fixed Sobel edge channel meant to help in low light) was trained in 12 minutes, but on the wrong
data: DADA-2000 road-accident dashcam video, which shows the road ahead, not the driver. It reached AUROC 0.750 and AP 0.606 on held-out
road-crash sequences and AUROC 0.551 on darkened frames (close to chance), and the phone demo looked too dark to judge. The intended data was TUM DAD
(infrared cabin camera, research licence). The ViT-S was never trained on it; a closed-set pose-feature GRU head was trained on DAD instead
(AUROC 0.894 on one held-out tester), and the open-set plan for DAD is written down below but not done.

## Demo

<!-- inline-videos -->
**Demo** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/5db94c45-07e8-404e-ac59-d1306f3f007d


**Video:** [media/demo.mp4](media/demo.mp4) (55 s, 960x540). Three sequences, each stitched from three clips of one DAD tester (normal driving, then drinking / talking on the phone (right) / reaching behind, then normal again). Left: the person's pose keypoints (and phone, cup or bottle boxes if detected) drawn on a blank canvas; no camera frame is shown. Right: the real pose head (`release/pt/driver_pose_gru_head_best.pt`) run on every 16-sample window, its predicted class, the score 1 - P(normal) and the alarm threshold (0.9996, set on the validation tester's normal windows). The score is plotted as -log10(1 - score) so the region near 1 is readable.

Read it with care. These sequences come from Tester1, which is a **training** tester of this head, because Tester1 is the only tester whose frames are still on the author's disk. So the curve shows what the head does, not how well it generalises; the held-out numbers are in Results (Tester14: AUROC 0.894, recall 0.483 at the threshold). On the video's 210 samples per sequence the score is above the threshold on 122 (drinking), 140 (phone) and 117 (reaching behind) samples, and the mean score is 0.0007 to 0.0013 on the normal part against 0.90 to 0.99 on the anomaly part (printed by `scripts/make_demo.py`). Closed-set task: the 8 distraction types were in training. The keypoints were extracted by `scripts/extract_demo_keypoints.py` (YOLO11s-pose, the recipe of `src/pose_dad/feats_raw.py`) and are stored in `results/demo_keypoints_tester1.npz` (keypoints and object boxes only, 228 KB).

![ViT-S result against chance](media/vit_s_vs_chance.png)

![ViT-S architecture, training and result](media/architecture.png)

![pose-feature pipeline for TUM DAD](media/architecture_pose.png)

![pose head, held-out results](media/results_pose.png)

Files: [media/vit_s_vs_chance.png](media/vit_s_vs_chance.png), [media/architecture.png](media/architecture.png), [media/architecture_pose.png](media/architecture_pose.png), [media/results_pose.png](media/results_pose.png), [media/pose_confusion.png](media/pose_confusion.png).

## What the numbers in `result.json` mean

`results/vit_s_dada_result.json` is written by `src/vit_s_dada/train.py` (last lines). Read from that code, not guessed:

| field | meaning |
|---|---|
| `res.normal` = [0.750, 0.606] | `[AUROC, average precision]` of the best checkpoint on the held-out test frames. `evaluate()` returns `(roc_auc_score, average_precision_score)` in that order |
| `res.dark` = [0.551, 0.389] | the same two metrics on the same test frames after synthetic darkening: x0.15, gamma 2.2, Gaussian noise sigma 0.02 |
| `n` | per split `[frames, anomalous frames]`: train [2957, 979], val [313, 92], test [1890, 650] |
| `seqs` | sequences per split: train 95, val 9, test 32 (split by a hash of category and sequence id, so frames of one sequence never straddle splits) |
| `steps`, `train_seconds` | 2,659 optimiser steps, 726 s (12 min, Colab T4, fp16, batch 64) |
| `test_keys` | the 32 held-out sequences, as `category_sequence` (categories 49, 5 and 8 only) |

(An earlier planning note read these pairs as `[AP, AUC]`; the code shows the order is AUROC first.)
`results/vit_s_dada_coreml_ref.json` is something else: the model outputs for 4 random test images, saved to check the Core ML export.

Chance levels matter here. Test prevalence is 650 / 1890 = 0.344, so AP chance is 0.344 (not 0.5) and AUROC chance is 0.5.
So the normal-light result is moderately above chance, and the dark result is at chance (AUROC 0.551, AP 0.389).
The checkpoint was chosen on 9 validation sequences by AUROC(normal) + AUROC(dark), so the choice is noisy, and there is one run, one split.

## Results

| model | data | test | AUROC | AP | AP chance | source |
|---|---|---|---|---|---|---|
| ViT-S + edge channel, normal frames | DADA-2000 (road crashes), 32 held-out sequences | single-frame crash vs not | 0.750 | 0.606 | 0.344 | [1] |
| same, darkened frames | same | same | 0.551 | 0.389 | 0.344 | [1] |
| GRU head on pose features, 400 epochs (chosen by val macro-F1) | TUM DAD front IR, held-out tester 14, closed-set | normal vs any of 8 distractions | 0.894 | 0.856 | 0.265 | [2] |
| same, 150 epochs | same | same | 0.899 | 0.843 | 0.265 | [3] |

Pose head details [2]: 9-class accuracy 0.765, macro-F1 0.512 (validation macro-F1 0.721); at the threshold set on validation normals (tau 0.9996) precision 0.979, recall 0.483, 1 false alarm in 9.87 minutes of normal test video (0.10 per minute).
messaging_left and messaging_right are almost never recognised (recall 0/60 and 1/60); 162 normal windows were read as adjusting_radio.
The two pose-head rows should not be ranked: one test tester, one false alarm. The pose task is closed-set (the 8 distraction types are in training) and is **not** the official DAD open-set protocol.
The ViT-S row and the pose rows are different tasks and are not comparable.

Footnotes (original paths in the private research folder; copies in `results/`):
1. `anomaly-vits/result.json` -> `results/vit_s_dada_result.json`
2. `anomaly-vits/pose/logs/result.json` -> `results/pose_result.json`
3. `anomaly-vits/pose/logs/result_v1_150ep.json` -> `results/pose_result_v1_150ep.json`

## What worked / what failed

Worked:
- Training and export plumbing: class-balanced sampling, GPU augmentation with strong low-light and noise aug, a fixed edge branch with no parameters, Core ML export with parity within about 1e-3 (a note made at export time).
- On normal-light frames the model found some signal on road crashes (AUROC 0.750, above chance).
- The pose pipeline (frozen YOLO11-pose and object detection, 92 floats per frame, 24 k-parameter GRU) trains in 82 s, and the exported head reproduces its reference outputs (re-checked here to 1.8e-7).

Failed:
- **Wrong data.** DADA-2000 is road-accident video from a dashcam. A driver-anomaly detector needs the cabin view. The first plan dropped the cabin dataset ("DADA-2000 only, DAD dropped, no search done" in the work log) before any search for how to get it. The result says nothing about driver state.
- **Tiny training set.** The extraction was capped at 240 s over 12 archive parts: 136 sequences / 9,465 subsampled frames, 5,160 labelled. Only 95 sequences trained the model.
- **Dark frames at chance.** Even with strong darkening augmentation (60 % of training samples), AUROC on dark test frames is 0.551. The demo on a phone with the low-light toggle was too dark to judge.
- **Weak labels.** A frame is anomalous from 15 frames before the annotated accident frame to the annotated end of the abnormal window, normal before the abnormal start minus 15; frames between are dropped. The meaning of the three annotation columns is inferred from the variable names in `train.py` (unverified).
- No in-cabin ViT-S was ever trained. The edge-channel ViT-S on DAD was planned and cancelled because the official open-set test data was not available at the time.

## How it works

```mermaid
flowchart LR
  A[DADA-2000 frames 224x224] --> B[Frame labels + sequence-level split]
  B --> C[ViT-S/16, 4-channel input: RGB + Sobel edge]
  C --> D[p anomaly, BCE, AdamW, 12 min]
  D --> E[Core ML fp16, iPhone demo]
  F[TUM DAD front IR] --> G[YOLO11-pose + YOLO11n objects, 92 floats per frame]
  G --> H[GRU 92-48 + MLP, 9 classes]
  H --> I[score = 1 - P normal, 3-window mean, threshold from validation normals]
```

- `src/vit_s_dada/model.py`: `AnomalyViT`: timm ViT-S, patch embedding widened to 4 channels (RGB filters from the pretrained weights, 4th channel = 0.5 x their mean), fixed edge channel = luminance, 3x3 binomial blur, Sobel magnitude, per-image standardisation, then a 1-logit head.
- `train.py`: sampler 50/50 positives, flip, crop, low-light gain/gamma, motion blur, shot and Gaussian noise; cosine schedule on wall time; model selection on val AUROC normal + dark; test once. `extract.py` streams the archive parts and subsamples frames. `export.py` makes the Core ML package.
- `src/pose_dad/`: `feats_raw.py` (pose and object features per every 5th IR frame), `posefeat.py` (the 92-float assembly, spec in `docs/POSE_FEATURES.md`), `train_pose.py` (GRU head, split by tester), `export_pose.py`, `errors_pose.py`.

## How to run

Tested on macOS (Apple silicon), Python 3.11, with `ffmpeg` on the PATH. The demo needs only torch, numpy and Pillow (tested with torch 2.15.0, numpy 2.4.6, Pillow 13.0.0); `requirements.txt` lists the larger set used to re-check the Core ML exports.

```bash
git clone https://github.com/workcaominh-gif/driver-anomaly-vits.git
cd driver-anomaly-vits
python3 -m venv .venv && . .venv/bin/activate
pip install torch numpy pillow
mkdir -p release/pt                      # put driver_pose_gru_head_best.pt here (99,759 bytes, sha256 d5cae30e...da7e): download it from this repo's Releases page
python3 scripts/make_demo.py             # about 40 s; rewrites media/demo.mp4 (0.7 MB) and media/demo.gif (1.8 MB)
```

Expected printed lines (one per sequence), e.g. `drinking: samples 30-240: mean score normal part 0.0007, anomaly part 0.9035; alarms on 122/210 samples; predicted class of last sample drinking`.

Other entry points:

```bash
pip install -r requirements.txt
python scripts/make_chart.py          # redraws media/vit_s_vs_chance.png from results/
python scripts/extract_demo_keypoints.py --dad /path/to/DAD/Tester1 --pose-weights yolo11s-pose.pt --det-weights yolo11n.pt   # needs DAD frames (research licence) and Ultralytics weights; only needed to rebuild the .npz
```

Training needs the datasets, which are not here (see Data and licences). Paths in the training scripts are relative (`data/`, `work/`); the Colab layout they were written for is
not reproduced. Training scripts were copied unchanged apart from paths and were not re-run, except that the exported pose head and its Core ML package were re-checked against their stored reference outputs.

## Plan for TUM DAD (not done)

1. Get the full DAD set under its research licence (only part of it was recovered: 7 testers, front IR, every 5th frame).
2. Use the official open-set protocol: train on normal driving only, test on normal plus unseen anomalies; report AUROC and false alarms per minute per tester, over testers, not one tester.
3. Train the ViT-S edge-channel model (or a distilled small one) on IR frames with normal-only objectives, and compare with the pose head on the same protocol.
4. Realistic darkening for the IR cabin camera (the DAD stream is already infrared), not the road-night gamma used here.
5. Measure latency on a phone for the pose pipeline (the YOLO Core ML exports exist but were never run on a device).

## Checkpoints

See `release/CHECKPOINTS.md`. Local and small: the ViT-S Core ML export (43.5 MB) and the 24 k-parameter pose head. All research-only. No PyTorch ViT-S weights were found.

## Data and licences

DADA-2000 (via the MM-AU Hugging Face dataset) and TUM DAD (research licence): credited in `NOTICE.md`; no frames from either are included.

## Limitations

- One run per model; tiny validation sets (9 sequences for the ViT-S; one tester each for the pose head).
- The ViT-S measured the wrong task; its numbers are only useful as a lesson.
- Darkening is synthetic.
- No on-device accuracy or latency numbers.

## Citation

- Kopuklu, Rong, Rigoll, "Driver Anomaly Detection: A Dataset and Contrastive Learning Approach", WACV 2021 (TUM DAD).
- Fang et al., DADA-2000 and the MM-AU accident-understanding dataset (full titles not re-checked here; see the dataset pages).
- Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021; Steiner et al., "How to train your ViT", 2021 (AugReg weights).
- Ultralytics YOLO11 (used for features only).
