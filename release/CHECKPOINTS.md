# Checkpoints (not in git)

Local source: the research machine's `anomaly-vits/` folder. A PyTorch `best.pt` of the ViT-S was not found locally (it stayed on the training VM); only the Core ML export exists.

| file | what | size (bytes) | sha256 | publishable |
|---|---|---|---|---|
| `release/coreml/AnomalyViTS.mlpackage` | ViT-S/16 with a fixed Sobel edge channel, single frame, fp16 ML Program, input `image` 224x224 RGB, output `anomaly` [1,1]. Trained on DADA-2000 road crashes (the wrong data for a driver-monitoring goal). AUROC 0.750 / AP 0.606 on held-out DADA sequences; Mac vs PyTorch max difference about 1e-3 (note written when it was exported, not re-measured here) | weight.bin 43,538,432 | weight.bin `d4d6681e091dbea69c0b9a4d1d1cd36b5353de903a461f3129dcd4068e94d7b0`; model.mlmodel `11df94e2a1088bfcddecb405d10a3fb21c866421d7e478c5f7b45a43979f3086` | **research-only** (DADA-2000 terms) |
| `release/coreml/DriverPoseHead.mlpackage` | GRU(92->48)+MLP head, 24,169 parameters, input `pose_seq` [1,16,92], output `probs` [9]. Re-checked here: matches its stored reference outputs to 1.8e-7 (Core ML) and 7.7e-7 (PyTorch) | weight.bin 100,992 | weight.bin `165cd23d1484bb7fa50f50613c984214260f409949e1ffb85679f77fe901fe98`; model.mlmodel `826216781dcfb3bf516067281c9cf7ca38174d21e58ac3aa24dcbb9bdbbc30f7` | **research-only** (trained on TUM DAD features) |
| `release/pt/driver_pose_gru_head_best.pt` | the same head as a PyTorch state_dict (class `Head` in `src/pose_dad/train_pose.py`) | 99,759 | `d5cae30e0105f6940714cf0ed3ae1a2ea8bc36e95f2c9850d68cc6a61993da7e` | **research-only** |

The YOLO11 weights used for features are Ultralytics downloads and are not part of this repo.
