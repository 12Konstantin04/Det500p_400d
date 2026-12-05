import re
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

# ============================ CONFIG ============================
MODELS = {
    "P2+P3": Path(r"runs\detect\exp_p2p3_428k_v2\weights\best.pt"),
    "P3+P4": Path(r"runs\detect\exp_p3p4_345k_v2\weights\best.pt"),
}
EVAL_DIR = Path(r"dataset_eval")      # images/eval + labels/eval
OUT_DIR = Path(r"eval_report")

IMGSZ = 640
CONF = 0.25            # робоча точка для Detection rate / Precision / FA/min / TTFD
IOU_MATCH = 0.5        # IoU для TP
TRACK_IOU = 0.3        # лінкування GT-боксів між сусідніми кадрами в треки

# Припущення для дистанції
HFOV_DEG = 75.0        # горизонтальний FOV камери
REF_WIDTH_M = 1.8      # ефективна ширина авто (м), d = fx * W_ref / w_px
BAND_SPLIT_M = 200.0
BAND_MAX_M = 400.0     # далі 400 м не оцінюємо (ignore)

# Час між сусідніми кадрами в послідовності (с). Якщо кадри йдуть 1 fps -> 1.0.
# FA/min = FP * 60 / (N_frames * FRAME_DT_S); при 1.0 це рівно FP*60/N_frames з ТЗ.
FRAME_DT_S = 1.0
# ================================================================

BANDS = ["0-200", "200-400"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dist_m(w_px, img_w):
  fx = img_w / (2 * math.tan(math.radians(HFOV_DEG) / 2))
  return fx * REF_WIDTH_M / max(w_px, 1e-6)


def band_of(d):
  if d <= BAND_SPLIT_M:
    return "0-200"
  if d <= BAND_MAX_M:
    return "200-400"
  return None  # далі 400 м: ignore


def iou_mat(a, b):
  if len(a) == 0 or len(b) == 0:
    return np.zeros((len(a), len(b)))
  ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
  iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
  inter = ix * iy
  aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
  ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
  return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def load_gt(lbl_path, W, H):
  if not lbl_path.exists():
    return np.zeros((0, 4))
  rows = [l.split() for l in lbl_path.read_text().splitlines() if l.strip()]
  out = []
  for r in rows:
    _, xc, yc, w, h = map(float, r[:5])
    out.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
  return np.array(out).reshape(-1, 4)


def seq_key(stem):
  """eval_<src>_frame_00012 -> (група 'eval_<src>_frame_', номер 12)."""
  m = re.match(r"^(.*?)(\d+)$", stem)
  return (m.group(1), int(m.group(2))) if m else (stem, 0)


def ap_from(tp_flags, confs, n_gt):
  if n_gt == 0 or len(confs) == 0:
    return float("nan")
  o = np.argsort(-np.asarray(confs))
  tp = np.asarray(tp_flags, float)[o]
  ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
  rec = ctp / n_gt
  prec = ctp / (ctp + cfp)
  mrec = np.concatenate([[0], rec, [1]])
  mpre = np.concatenate([[1], prec, [0]])
  mpre = np.maximum.accumulate(mpre[::-1])[::-1]
  idx = np.where(mrec[1:] != mrec[:-1])[0]
  return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_model(name, weights, images):
  model = YOLO(str(weights))
  preds_iter = model.predict(source=[str(p) for p in images], imgsz=IMGSZ, conf=0.001,
                             iou=0.6, max_det=300, stream=True, verbose=False)

  gt_rows, pred_rows = [], []   # по одному запису на GT / передбачення
  frames = []                   # (group, frame_no, image_idx)

  for i, (img_path, r) in enumerate(zip(images, preds_iter)):
    W, H = r.orig_shape[1], r.orig_shape[0]
    gt = load_gt(EVAL_DIR / "labels" / "eval" / (img_path.stem + ".txt"), W, H)
    if len(r.boxes):
      pb = r.boxes.xyxy.cpu().numpy()
      pc = r.boxes.conf.cpu().numpy()
    else:
      pb, pc = np.zeros((0, 4)), np.zeros(0)
    o = np.argsort(-pc)
    pb, pc = pb[o], pc[o]

    g_band = [band_of(dist_m(b[2] - b[0], W)) for b in gt]
    g_matched_conf = np.full(len(gt), -1.0)
    ious = iou_mat(pb, gt)
    used = np.zeros(len(gt), bool)
    grp, fno = seq_key(img_path.stem)
    frames.append((grp, fno, i))

    for k in range(len(pb)):
      pband = band_of(dist_m(pb[k, 2] - pb[k, 0], W))
      j = -1
      if len(gt):
        cand = np.where(~used, ious[k], -1)
        jj = int(np.argmax(cand))
        if cand[jj] >= IOU_MATCH:
          j = jj
      if j >= 0:
        used[j] = True
        g_matched_conf[j] = pc[k]
        # TP: діапазон за GT; GT поза 400 м -> ignore
        pred_rows.append(dict(img=i, conf=pc[k], tp=1, band=g_band[j]))
      else:
        pred_rows.append(dict(img=i, conf=pc[k], tp=0, band=pband))  # FP: діапазон за передбаченням

    for j, b in enumerate(gt):
      gt_rows.append(dict(img=i, gid=j, band=g_band[j], mconf=g_matched_conf[j],
                          box=b, W=W, name=img_path.name))

  gdf, pdf = pd.DataFrame(gt_rows), pd.DataFrame(pred_rows)
  pdf = pdf[pdf.band.notna()]
  gdf_b = gdf[gdf.band.notna()]
  n_frames = len(images)

  # ---------- треки GT для time-to-first-detection ----------
  frames.sort()
  tracks = []   # dict(band, t0, first_det_t)
  active = []   # (box, track_idx) з попереднього кадру
  prev_grp = None
  for order, (grp, fno, i) in enumerate(frames):
    if grp != prev_grp:
      active, prev_grp, t_base = [], grp, order
    cur = gdf[gdf.img == i]
    boxes = np.array([b for b in cur.box]).reshape(-1, 4)
    new_active, used_prev = [], set()
    ab = np.array([a[0] for a in active]).reshape(-1, 4)
    im = iou_mat(boxes, ab)
    for n, (_, g) in enumerate(cur.iterrows()):
      t = (order - t_base) * FRAME_DT_S
      ti = -1
      if len(active):
        row = np.where([k not in used_prev for k in range(len(active))], im[n], -1)
        k = int(np.argmax(row))
        if row[k] >= TRACK_IOU:
          ti = active[k][1]
          used_prev.add(k)
      if ti < 0:
        tracks.append(dict(band=g.band, t0=t, tdet=None))
        ti = len(tracks) - 1
      if tracks[ti]["tdet"] is None and g.mconf >= CONF:
        tracks[ti]["tdet"] = t
      new_active.append((g.box, ti))
    active = new_active

  rows = []
  minutes = n_frames * FRAME_DT_S / 60.0
  for b in BANDS:
    g = gdf_b[gdf_b.band == b]
    p = pdf[(pdf.band == b)]
    pop = p[p.conf >= CONF]
    tp = int(((g.mconf >= CONF)).sum())
    fn = len(g) - tp
    fp = int((pop.tp == 0).sum())
    tr = [t for t in tracks if t["band"] == b]
    ttfd = [t["tdet"] - t["t0"] for t in tr if t["tdet"] is not None]
    rows.append(dict(
        model=name, band=b, GT=len(g), TP=tp, FN=fn, FP=fp,
        detection_rate=tp / (tp + fn) if tp + fn else np.nan,
        precision=tp / (tp + fp) if tp + fp else np.nan,
        false_alarms_per_min=fp / minutes if minutes else np.nan,
        ttfd_mean_s=float(np.mean(ttfd)) if ttfd else np.nan,
        ttfd_median_s=float(np.median(ttfd)) if ttfd else np.nan,
        tracks=len(tr), tracks_never_detected=len(tr) - len(ttfd),
        AP50=ap_from(p.tp.values, p.conf.values, len(g)),
    ))
  rows.append(dict(
      model=name, band="both", GT=len(gdf_b),
      AP50=ap_from(pdf.tp.values, pdf.conf.values, len(gdf_b)),
  ))

  # пропущені GT (для ручного аналізу помилок)
  missed = gdf_b[gdf_b.mconf < CONF].copy()
  missed["w_px"] = missed.box.apply(lambda b: b[2] - b[0])
  missed["est_dist_m"] = [dist_m(w, W) for w, W in zip(missed.w_px, missed.W)]
  missed = missed[["name", "band", "w_px", "est_dist_m"]].round(1)
  return rows, missed, (gdf_b.shape[0], int(gdf.band.isna().sum()))


def main():
  OUT_DIR.mkdir(exist_ok=True)
  images = sorted(p for p in (EVAL_DIR / "images" / "eval").iterdir() if p.suffix.lower() in IMG_EXT)
  if not images:
    raise SystemExit(f"Немає кадрів у {EVAL_DIR / 'images' / 'eval'}")

  all_rows = []
  for name, w in MODELS.items():
    if not w.exists():
      print(f"[SKIP] {name}: немає ваг {w}")
      continue
    rows, missed, (n_in, n_out) = evaluate_model(name, w, images)
    all_rows += rows
    missed.to_csv(OUT_DIR / f"missed_{name.replace('+', '_')}.csv", index=False)
    print(f"[{name}] GT у діапазоні 0-400 м: {n_in} | поза діапазоном (ignore): {n_out}")

  df = pd.DataFrame(all_rows)
  df.to_csv(OUT_DIR / "metrics_by_range.csv", index=False)

  show = df[df.band.isin(BANDS)]
  print("\n" + "=" * 20 + " МЕТРИКИ ПО ДІАПАЗОНАХ " + "=" * 20)
  print(f"Припущення: HFOV={HFOV_DEG}°, ширина авто={REF_WIDTH_M} м, d = fx*W_ref/w_px, "
        f"conf>={CONF}, IoU>={IOU_MATCH}, dt між кадрами={FRAME_DT_S} с, кадрів={len(images)}")
  for m, g in show.groupby("model", sort=False):
    t = g.set_index("band")[["detection_rate", "precision", "false_alarms_per_min",
                              "ttfd_median_s", "AP50", "TP", "FN", "FP"]].T
    print(f"\n--- {m} ---")
    print(t.round(3).to_string())
    both = df[(df.model == m) & (df.band == "both")]
    print(f"mAP@0.5 (обидва діапазони): {both.AP50.iloc[0]:.4f}")

  # markdown-таблиця для звіту
  with open(OUT_DIR / "report_table.md", "w", encoding="utf-8") as f:
    for m, g in show.groupby("model", sort=False):
      g = g.set_index("band")
      f.write(f"### {m}\n\n| Metric | 0-200 m | 200-400 m |\n|---|---|---|\n")
      for lbl, col, fmt in [("Detection rate", "detection_rate", "{:.2f}"),
                            ("Precision", "precision", "{:.2f}"),
                            ("False alarms / min", "false_alarms_per_min", "{:.1f}"),
                            ("Time to first detection, s (median)", "ttfd_median_s", "{:.1f}"),
                            ("AP@0.5", "AP50", "{:.3f}")]:
        f.write(f"| {lbl} | " + " | ".join(
            fmt.format(g.loc[b, col]) if pd.notna(g.loc[b, col]) else "n/a" for b in BANDS) + " |\n")
      both = df[(df.model == m) & (df.band == "both")].AP50.iloc[0]
      f.write(f"\nmAP@0.5 (0-400 m): {both:.3f}\n\n")

  # графік
  try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, col, ttl in zip(ax, ["detection_rate", "precision", "false_alarms_per_min"],
                           ["Detection rate", "Precision", "False alarms / min"]):
      piv = show.pivot(index="band", columns="model", values=col).reindex(BANDS)
      piv.plot.bar(ax=a, rot=0)
      a.set_title(ttl); a.set_xlabel("")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "metrics_by_range.png", dpi=150)
  except Exception as e:
    print(f"[WARN] графік не побудовано: {e}")

  print(f"\nГотово. Файли в: {OUT_DIR.resolve()}")


if __name__ == "__main__":
  main()