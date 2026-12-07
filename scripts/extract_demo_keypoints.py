"""Extract pose keypoints (and phone/cup/bottle boxes) for the demo sequences from TUM DAD front-IR frames.
Only keypoints and boxes are kept: no image is written. Needs the DAD frames under the research licence (not in this repo),
and the Ultralytics weights yolo11s-pose.pt and yolo11n.pt. Same recipe as src/pose_dad/feats_raw.py (every 5th frame, 1-99.5 percentile
contrast stretch, highest-confidence person; objects: phone 67, cup 41, bottle 39 at conf 0.25).

usage: python3 scripts/extract_demo_keypoints.py --dad /path/to/DAD/Tester1 --out results/demo_keypoints_tester1.npz
Each sequence is stitched from three clips of one tester: normal driving, an anomaly clip, normal driving (9 samples per second).
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--dad", required=True, help="folder of one tester with <clip>/front_IR/img_<k>.png")
ap.add_argument("--out", default="results/demo_keypoints_tester1.npz")
ap.add_argument("--pose-weights", default="yolo11s-pose.pt"); ap.add_argument("--det-weights", default="yolo11n.pt")
ap.add_argument("--actions", nargs="+", default=["drinking", "talking_with_phone_right", "reaching_behind"])
a = ap.parse_args()
pose, det, WANT = YOLO(a.pose_weights), YOLO(a.det_weights), [67, 41, 39]


def stretch(g):
    lo, hi = np.percentile(g, 1), np.percentile(g, 99.5)
    return np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


def load(clip, ks):
    return [cv2.cvtColor(stretch(cv2.imread(f"{a.dad}/{clip}/front_IR/img_{k}.png", 0)), cv2.COLOR_GRAY2BGR) for k in ks]


def raw(imgs):
    n = len(imgs); KP = np.zeros((n, 17, 3), np.float32); OB = np.zeros((n, 3, 6), np.float32)
    for i in range(0, n, 32):
        b = imgs[i:i + 32]
        for j, (rp, rd) in enumerate(zip(pose(b, verbose=False, conf=0.25), det(b, verbose=False, conf=0.25, classes=WANT))):
            if rp.keypoints is not None and len(rp.boxes):
                q = int(rp.boxes.conf.argmax())
                KP[i + j, :, :2] = rp.keypoints.xy[q].cpu().numpy(); KP[i + j, :, 2] = rp.keypoints.conf[q].cpu().numpy()
            for bx, c, cf in zip(rd.boxes.xyxy.cpu().numpy(), rd.boxes.cls.cpu().numpy(), rd.boxes.conf.cpu().numpy()):
                ci = WANT.index(int(c))
                if cf > OB[i + j, ci, 1]: OB[i + j, ci] = [1, cf, *bx]
    return KP, OB


out, meta = {}, []
normals = ["normal_driving_3", "normal_driving_4", "normal_driving_5", "normal_driving_6"]
for si, act in enumerate(a.actions):
    n1, n2 = normals[(2 * si) % 4], normals[(2 * si + 1) % 4]
    segs = [(n1, [6000 + 5 * i for i in range(90)], 0), (act, [45 + 5 * i for i in range(252)], 1), (n2, [6000 + 5 * i for i in range(54)], 0)]
    imgs, gt = [], []
    for clip, ks, c in segs: imgs += load(clip, ks); gt += [c] * len(ks)
    KP, OB = raw(imgs)
    out[f"{act}__kp"], out[f"{act}__ob"], out[f"{act}__gt"] = KP, OB, np.array(gt)
    meta.append(dict(action=act, segments=[dict(clip=c, first_k=ks[0], last_k=ks[-1]) for c, ks, _ in segs]))
    print(act, len(gt), flush=True)
out["meta"] = np.array(json.dumps(meta))
np.savez_compressed(a.out, **out)
