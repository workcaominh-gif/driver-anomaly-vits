# Driver-distraction pipeline: exact per-frame feature computation (matches scripts/posefeat.py)

Closed-set, 9 classes: normal, adjusting_radio, drinking, messaging_left, messaging_right, reaching_behind,
talking_with_passenger, talking_with_phone_left, talking_with_phone_right (label order = `labels` metadata of DriverPoseHead).

## Pipeline per sample (9 fps = every 5th frame of the 45 fps DAD front IR stream)
1. Frame: 224x171 grayscale IR. Contrast stretch: lo = 1st percentile, hi = 99.5th percentile of the frame,
   x = clip((g-lo)/max(hi-lo,1)*255, 0, 255) -> uint8, replicated to 3 channels. (Training/test features were computed on stretched frames.)
2. yolo11s-pose.mlpackage (conf 0.25, imgsz 640 letterbox): take the person with the highest box confidence.
   17 COCO keypoints (x, y in ORIGINAL 224x171 pixel coordinates, conf).
   Order: 0 nose,1 l-eye,2 r-eye,3 l-ear,4 r-ear,5 l-shoulder,6 r-shoulder,7 l-elbow,8 r-elbow,9 l-wrist,10 r-wrist,11 l-hip,12 r-hip,13 l-knee,14 r-knee,15 l-ankle,16 r-ankle.
   No person -> all zeros (conf 0).
3. yolo11n.mlpackage (COCO detect, nms=True, conf 0.25): keep classes 67 cell phone, 41 cup, 39 bottle (in that order = slots 0,1,2).
   Per slot keep the highest-confidence box [x1,y1,x2,y2] in original pixels. NOTE: the detector often reads a bottle/cup as "cell phone" -> object features are weak extras.

## Feature vector F = 92 floats per sample
valid[j] = conf_j > 0.3. State carried between frames: `cen` (init (112, 85)) and `sc` (init 80).
- If valid[5] and valid[6]: cen = (kp5+kp6)/2, sc = clip(||kp5-kp6||, 20, 200). Else if only valid[5]: cen = kp5. Else if only valid[6]: cen = kp6. Otherwise keep previous cen, sc.
- F[0:34]  = for j in 0..16: ((x_j,y_j) - cen)/sc, clipped to [-6, 6], set to 0 when not valid[j]  (order x0,y0,x1,y1,...)
- F[34:51] = keypoint confidences (raw, 17 values)
- F[51:68] = missing mask: 1.0 if conf <= 0.3 else 0.0 (17 values)
- F[68:92] = 3 object slots x 8 values (phone, cup, bottle), all zero if the object is absent. nose_ref = kp0 if valid[0] else cen. wrists = valid among kp9, kp10.
  If present: [1, conf, (cx-nose_x)/sc, (cy-nose_y)/sc (clip +-6), w/sc, h/sc (clip 0..6), (cx-wx)/sc, (cy-wy)/sc to the NEAREST valid wrist (clip +-6; 0,0 if no valid wrist)], where (cx,cy) is the box centre.

## Head
DriverPoseHead.mlpackage: input `pose_seq` shape [1,16,92] (16 consecutive samples = 1.8 s, newest last), output `probs` [9] (softmax), FLOAT32 ML Program, iOS16+.
GRU(92->48) + MLP(48->64->9), 24,169 parameters. Run every 4 new samples (stride 4 = 0.44 s) or every sample. Alert score = 1 - probs[0].
Threshold from validation tester normal windows (97th percentile of 1-probs[0]): see logs/result.json (`thr_val_normal_q97`, 0.9996: very strict, recall at it is 0.48). Smooth the score over 3 windows before thresholding.

## Caveats
Closed-set (same 8 actions seen in training), tester-held-out, trained on 5 testers only; NOT the official DAD open-set test.
