"""Render media/demo.mp4 + media/demo.gif: pose keypoints (drawn on a blank canvas, no camera frames) of stitched sequences
normal -> anomaly -> normal, with the GRU head's anomaly score over time and the alarm threshold.

Input: results/demo_keypoints_tester1.npz (keypoints and object boxes only, from scripts/extract_demo_keypoints.py) and the head
release/pt/driver_pose_gru_head_best.pt. The head is run for real on every 16-sample window (sliding by one sample, 9 samples/s).
Score = 1 - P(normal). Alarm threshold = thr_val_normal_q97 from results/pose_result.json (97th percentile of the validation tester's
normal windows). These sequences are from Tester1, a TRAINING tester of the head: the curve shows what the head does, not held-out accuracy.
Needs torch, numpy, Pillow, ffmpeg.   usage: python3 scripts/make_demo.py
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src/pose_dad"))
from posefeat import frame_features, CLASSES

W, H, FPS = 960, 540, 12
A, AB = "/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
fT, fB, fS, fBig = ImageFont.truetype(AB, 24), ImageFont.truetype(A, 17), ImageFont.truetype(A, 12), ImageFont.truetype(AB, 30)
BG, GREEN, RED, FG, DIM, AMB = (14, 17, 22), (110, 231, 200), (255, 107, 107), (225, 230, 235), (130, 140, 150), (255, 190, 80)
SK = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (0, 5), (0, 6), (0, 1), (0, 2), (1, 3), (2, 4)]
OBJ = ["phone", "cup", "bottle"]
START, STOP_AFTER = 30, 150  # show samples START .. 90 + STOP_AFTER of each sequence (action starts at sample 90)


class Head(nn.Module):  # same as src/pose_dad/train_pose.py
    def __init__(s, fd=92, h=48):
        super().__init__(); s.gru = nn.GRU(fd, h, batch_first=True)
        s.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(h, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 9))

    def forward(s, x): o, _ = s.gru(x); return s.fc(o[:, -1])


def ypos(score, top=6.0):
    return min(top, -np.log10(max(1 - score, 1e-6)))


def draw(seq, t, n0, n1, thr, title, nseq):
    kp, ob, gt, P = seq["kp"], seq["ob"], seq["gt"], seq["P"]
    f = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(f)
    d.text((20, 12), "Driver anomaly: pose keypoints and GRU-head score", font=fT, fill=GREEN)
    d.text((20, 44), f"{title}   (sample {t - n0 + 1}/{n1 - n0}, 9 samples per second of video time)", font=fS, fill=DIM)
    # skeleton canvas (blank): 224x171 keypoint space -> 2x
    ox, oy, s = 20, 66, 2.0
    d.rectangle((ox, oy, ox + 448, oy + 342), outline=(60, 66, 74))
    k = kp[t]; ok = k[:, 2] > 0.3
    for i, j in SK:
        if ok[i] and ok[j]: d.line((ox + k[i, 0] * s, oy + k[i, 1] * s, ox + k[j, 0] * s, oy + k[j, 1] * s), fill=(110, 231, 200), width=3)
    for i in range(11):
        if ok[i]: d.ellipse((ox + k[i, 0] * s - 4, oy + k[i, 1] * s - 4, ox + k[i, 0] * s + 4, oy + k[i, 1] * s + 4), fill=AMB)
    for ci, nm in enumerate(OBJ):
        if ob[t, ci, 0] > 0:
            x1, y1, x2, y2 = ob[t, ci, 2:] * s
            d.rectangle((ox + x1, oy + y1, ox + x2, oy + y2), outline=RED, width=2); d.text((ox + x1, oy + y1 - 16), f"{nm} {ob[t, ci, 1]:.2f}", font=fS, fill=RED)
    d.text((ox, oy + 348), "keypoints only (YOLO11s-pose) on a blank canvas; no camera frame is shown", font=fS, fill=DIM)
    # right panel: current prediction
    px = 500
    if not np.isnan(P[t, 0]):
        sc = 1 - P[t, 0]; cls = CLASSES[int(P[t].argmax())]
        alarm = sc > thr
        d.text((px, 70), "head output", font=fS, fill=DIM)
        d.text((px, 90), cls.replace("_", " "), font=fBig, fill=RED if cls != "normal" else GREEN)
        d.text((px, 130), f"score 1-P(normal) = {sc:.4f}", font=fB, fill=FG)
        d.text((px, 156), "ALARM" if alarm else "no alarm", font=fT, fill=RED if alarm else DIM)
    d.text((px, 200), "truth (clip name): " + ("anomaly clip" if gt[t] else "normal driving"), font=fB, fill=FG)
    # score plot
    gx0, gy0, gx1, gy1 = 500, 260, 940, 470
    d.rectangle((gx0, gy0, gx1, gy1), outline=(60, 66, 74))
    for v, lab in ((0.9, "0.9"), (0.99, "0.99"), (0.999, "0.999"), (0.9999, "0.9999")):
        y = gy1 - (gy1 - gy0) * ypos(v) / 6.0; d.line((gx0, y, gx1, y), fill=(36, 40, 50)); d.text((gx0 - 38, y - 7), lab, font=fS, fill=DIM)
    yt = gy1 - (gy1 - gy0) * ypos(thr) / 6.0; d.line((gx0, yt, gx1, yt), fill=RED, width=1); d.text((gx0 + 4, yt - 15), f"threshold {thr:.4f}", font=fS, fill=RED)
    nx = lambda i: gx0 + (gx1 - gx0) * (i - n0) / (n1 - n0 - 1)
    pts = [(nx(i), gy1 - (gy1 - gy0) * ypos(1 - P[i, 0]) / 6.0) for i in range(max(n0, 15), t + 1) if not np.isnan(P[i, 0])]
    if len(pts) > 1: d.line(pts, fill=GREEN, width=2)
    for i in range(n0, t + 1):  # truth strip
        d.rectangle((nx(i), gy1 + 6, nx(i) + 3, gy1 + 14), fill=RED if gt[i] else (60, 66, 74))
    d.text((gx0, gy1 + 18), "bar: red = anomaly clip, grey = normal driving", font=fS, fill=DIM)
    d.text((gx0, gy0 - 20), "score, plotted as -log10(1 - score)", font=fS, fill=DIM)
    d.text((20, 500), "Sequences: TUM DAD front IR, Tester1 = a TRAINING tester of this head (not held-out). Held-out Tester14: AUROC 0.894, see README.", font=fS, fill=AMB)
    d.text((20, 516), "Dataset frames are not shown or published (research licence); only keypoints.", font=fS, fill=DIM)
    return f


def main():
    z = np.load(ROOT / "results/demo_keypoints_tester1.npz", allow_pickle=False)
    thr = json.load(open(ROOT / "results/pose_result.json"))["thr_val_normal_q97"]
    head = Head(); head.load_state_dict(torch.load(ROOT / "release/pt/driver_pose_gru_head_best.pt", map_location="cpu")); head.eval()
    acts = sorted({k.split("__")[0] for k in z.files if k.endswith("__kp")}, key=lambda a: ["drinking", "talking_with_phone_right", "reaching_behind"].index(a) if a in ("drinking", "talking_with_phone_right", "reaching_behind") else 9)
    out = ROOT / "media/demo.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-vcodec", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    stats = []
    for si, a in enumerate(acts):
        kp, ob, gt = z[f"{a}__kp"], z[f"{a}__ob"], z[f"{a}__gt"]
        Fe = frame_features(kp, ob); n = len(Fe); P = np.full((n, 9), np.nan, np.float32)
        with torch.no_grad():
            for t in range(15, n): P[t] = torch.softmax(head(torch.tensor(Fe[t - 15:t + 1][None])), 1).numpy()[0]
        seq = dict(kp=kp, ob=ob, gt=gt, P=P)
        n0, n1 = START, 90 + STOP_AFTER
        sc = 1 - P[n0:n1, 0]
        stats.append(f"{a}: samples {n0}-{n1}: mean score normal part {sc[(gt[n0:n1] == 0)].mean():.4f}, anomaly part {sc[(gt[n0:n1] == 1)].mean():.4f}; alarms on {int((sc > thr).sum())}/{len(sc)} samples; predicted class of last sample {CLASSES[int(P[n1 - 1].argmax())]}")
        for t in range(n0, n1):
            fr = draw(seq, t, n0, n1, thr, f"sequence {si + 1}/{len(acts)}: normal driving, then '{a.replace('_', ' ')}'", len(acts))
            p.stdin.write(fr.tobytes())
        for _ in range(FPS): p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf", "fps=8,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(ROOT / "media/demo.gif")], check=True)
    print("\n".join(stats))


if __name__ == "__main__":
    main()
