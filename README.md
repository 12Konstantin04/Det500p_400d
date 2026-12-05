# Vehicle detection under 500k parameters

Single-class (`vehicle`) detector for 4K / Full HD video, evaluated separately at
0-200 m and 200-400 m. Two custom YOLO-style models (428k and 345k parameters),
trained from scratch with no pretrained weights, input fixed at 640x640.

**Short version:** the pipeline works end to end, but the detectors are weak.
Near range detection rate is 0.08-0.11 with many false alarms, and the 200-400 m
band is almost entirely missed. The main limits are the small amount of labelled
data (66 training frames) and the 640 px input.

Code: `src/`. Configs: `models/`. Weights: `runs/`. Sample frames with
predictions and ground truth: `results/eval_frames/`. Demo video: `results/demo.mp4`.

## 1. Data

- Training clips were provided with the task: a mix of 4K (3840x2160) and Full HD
  (1920x1080). Labels are normalised using each frame's own size.
- Split: 66 train frames (1217 boxes), 16 val frames (308 boxes), 42 eval frames
  (415 boxes: 79 from the 0-200 m clip, 336 from the 200-400 m clip). Frames come
  in two resolutions: 1920x1080 and 3840x2160.
- Train/val: in each clip the first 80% of frames go to train, the last 20% to val.
  Neighbouring frames are similar, so val scores are optimistic and are used only
  to monitor training.
- Eval is made of separate clips. For 200-400 m I used a stock clip from Pexels
  (pexels.com/video/8129241). I also wanted to add the "urban intersection" clip
  from the train set, but ran out of time to label it.

## 2. Labels

- Pre-labelling in AnyLabeling with YOLO26s + SAHI (tiled inference) and YOLO12-L.
  These models were used only to create labels, never as the detector.
- For the 0-200 m clips I set the confidence threshold to 0.10. At higher
  thresholds the models found only about 40% of the objects at best; 0.10 gave
  better coverage at the cost of some extra wrong boxes.
- I checked every frame by hand. The most common error was the class, not the
  box: for example on the eval clip the model drew a precise box on a car but
  called it a phone. Since all classes are merged into `vehicle`, these boxes
  were kept and only the class was changed. Extra and wrong boxes were removed and
  missed vehicles were drawn by hand.
- Boxes with a `score` are auto-labels; boxes without a score were drawn manually.
- Final train+val labels: 1525 boxes, of which 996 are auto boxes kept (with
  score) and 529 were drawn by hand (35%). The auto-labelling alone produced
  1092 boxes on the same frames, so roughly 100 auto boxes were removed and 529
  added. No frame has an empty label file.
- Eval labels: 79 boxes in the 0-200 m clip (26 by hand), 336 in the 200-400 m
  clip (94 by hand).

## 3. Training

- Two architectures (configs in `configs/`), both without the P5 stage and with an
  anchor-free head. I wanted to balance the two ranges:
  - P2+P3, 428k parameters: outputs at stride 4 and 8, aimed at small far vehicles.
  - P3+P4, 345k parameters: outputs at stride 8 and 16, lighter.
- Input stays at 640 px, because the target device camera and input size may not
  be changeable. 4K frames are therefore shrunk about 6x.
- Trained from scratch (no pretrained weights) with Ultralytics on one RTX 5060 Ti:

      yolo detect train model=models/yolo_p2p3_428k.yaml data=dataset/data.yaml imgsz=640 epochs=400 patience=100 batch=8 mosaic=1.0 close_mosaic=40 scale=0.5 cos_lr=True workers=4 name=exp_p2p3_428k_v2

  The P3+P4 model used the same settings.

## 4. Eval setup

**Distance.** No ground-truth distance and no camera calibration were available.
I first tried depth networks: YOLO26l depth gave clearly wrong values, and
AnyDepth V2 gave plausible values but only up to about 84 m, so it was not
usable for 200-400 m. I then used a simple geometric estimate from box width:

    fx = W_img / (2 * tan(HFOV / 2)),    distance = fx * W_ref / w_px

with HFOV = 75 degrees (no visible fisheye distortion in the clips) and
W_ref = 1.8 m as a reference car width. Boxes beyond 400 m are ignored.

**Limits of this estimate.** HFOV is an assumption, not a calibrated value; if it
is wrong all distances scale with it. 1.8 m underestimates distance for trucks
and overestimates it for cars seen from the side. Band edges are approximate,
but both models are scored on identical boxes, so their comparison is fair.

**Metrics.** Greedy matching by confidence, IoU >= 0.5, operating point
conf >= 0.25. True positives count in the band of the ground-truth box, false
positives in the band of the predicted box. False alarms / min = FP * 60 /
(N_frames * dt), with dt = [seconds between eval frames, see note below].
AP@0.5 is computed from the full confidence range.

**Distance check on eval.** By the distance estimate, 79 of 79 boxes in the
0-200 m clip are under 200 m, but 223 of 336 boxes in the 200-400 m clip are also
estimated under 200 m, and 31 are beyond 400 m (ignored). Either that clip contains
many closer vehicles, or it was shot with a longer lens than the assumed 75 degree
HFOV, which makes the estimate too small. So the bands in the results follow the
estimated distance, not the clip name, and the 200-400 m band (82 boxes) should be
read as "small vehicles", not as a verified range.

## 5. Architecture

**Building blocks.**
- C2f blocks (1-2 bottlenecks): cheap and train well from scratch.
- Stride-2 downsampling with depthwise convolutions (DWConv) in place of full
  convolutions, to save parameters.
- Width/depth multipliers (0.33/0.45 and 0.25/0.35) were tuned until the
  parameter count fell under 500k. Real channel counts are therefore smaller than
  the numbers in the YAML.
- Standard anchor-free Ultralytics `Detect` head, so the usual training loss and
  label assignment can be reused.

**Limits.** The choices are design hypotheses, not the result of an ablation: the
eval data is too small to show that P2 helps (see Results). Both models have a
small receptive field (no SPPF/global context), the detect head takes a large part
of the parameter budget, and the P2 head is expensive in compute (FLOPs) even
though it is cheap in parameters.

## 6. Results


**P2+P3 (428k)**

| Metric | 0-200 m | 200-400 m |
|---|---|---|
| Detection rate | 0.08 (24 of 302) | 0.02 (2 of 82) |
| Precision | 0.07 | 0.40 |
| False alarms / min | 452.9 | 4.3 |
| Time to first detection, s | n/a | n/a |
| AP@0.5 | 0.034 | 0.049 |

mAP@0.5 over both bands: 0.029

**P3+P4 (345k)**

| Metric | 0-200 m | 200-400 m |
|---|---|---|
| Detection rate | 0.11 | 0.00 |
| Precision | 0.23 | n/a (no detections) |
| False alarms / min | 167.1 | 0.0 |
| Time to first detection, s | n/a | n/a |
| AP@0.5 | 0.091 | n/a |

mAP@0.5 over both bands: 0.072

**Reading the numbers.**
- Both detectors are weak. Near range they find about one vehicle in ten and give
  many false alarms; far range they find almost nothing.
- At 640 px a vehicle at 200-400 m is only a few pixels wide, and there are just
  82 such boxes, so one or two hits change the numbers noticeably.
- P3+P4 is better on eval, P2+P3 is better on val (table below). With this little
  data the difference is within noise, so I do not claim either is better.
- Time to first detection is not reported: the few detected objects were found in
  their first frame, so the metric carries no information here.

Ultralytics validation (16 val frames, optimistic, see Data):

| Model | Params | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| P2+P3 | ~428k | 0.386 | 0.212 | 0.189 | 0.082 |
| P3+P4 | ~345k | 0.261 | 0.114 | 0.072 | 0.025 |

## 6. What next

1. More labelled data: pre-label several hundred frames at native resolution with
   tiling, and review far boxes first. 66 frames is too few for training from scratch.
2. Longer training and, if the device allows, a crop of the far band (the strip
   near the horizon) at full resolution.
3. A real distance reference: calibrated FOV or known distances.
4. Choose the confidence threshold from a precision/recall curve and use a larger
   eval set, especially for 200-400 m.
