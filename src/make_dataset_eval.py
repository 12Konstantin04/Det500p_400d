import csv
import glob
import json
import math
import os
import shutil

EVAL_ROOT = "eval"
OUT_EVAL_DIR = "dataset_eval"

HFOV_DEG = 75.0
REF_CAR_WIDTH_M = 1.8  # орієнтовна ширина авто (м)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
BUCKETS = ["0-200", "200-400"]


def find_image(frames_dir, stem):
  for ext in IMG_EXTS:
    p = os.path.join(frames_dir, stem + ext)
    if os.path.exists(p):
      return p
  # на випадок якщо кадри лежать глибше
  for ext in IMG_EXTS:
    matches = glob.glob(os.path.join(frames_dir, "**", stem + ext), recursive=True)
    if matches:
      return matches[0]
  return None


def find_manual_json_dir(bucket_dir):
  frames_dir = os.path.join(bucket_dir, "frames")
  candidates = [
      os.path.join(frames_dir, "manual_label"),
      os.path.join(frames_dir, "manual_lable"),
      os.path.join(bucket_dir, "manual_label"),
      os.path.join(bucket_dir, "manual_lable"),
  ]
  for c in candidates:
    if os.path.isdir(c):
      return c
  return None


def estimate_distance_m(box_w_px, img_w_px, hfov_deg=HFOV_DEG, car_w_m=REF_CAR_WIDTH_M):
  if box_w_px <= 0 or img_w_px <= 0:
    return None
  hfov_rad = math.radians(hfov_deg)
  fx = img_w_px / (2.0 * math.tan(hfov_rad / 2.0))
  return (fx * car_w_m) / box_w_px


def classify_bucket(dist_m):
  if dist_m is None:
    return "unknown"
  return "0-200" if dist_m <= 200.0 else "200-400"


def build_eval_dataset():
  img_out = os.path.join(OUT_EVAL_DIR, "images", "eval")
  lbl_out = os.path.join(OUT_EVAL_DIR, "labels", "eval")
  os.makedirs(img_out, exist_ok=True)
  os.makedirs(lbl_out, exist_ok=True)

  box_records = []
  summary = {
      b: {
          "frames": 0,
          "boxes": 0,
          "manual_null": 0,
          "auto_scored": 0,
          "est_0_200": 0,
          "est_200_400": 0,
          "mismatch_folder": 0,
      }
      for b in BUCKETS
  }
  missing_imgs = 0

  for bucket in BUCKETS:
    bucket_dir = os.path.join(EVAL_ROOT, bucket)
    frames_dir = os.path.join(bucket_dir, "frames")
    man_dir = find_manual_json_dir(bucket_dir)

    if not man_dir:
      print(f"[WARN] Не знайдено папку manual_label для {bucket_dir}")
      continue

    json_files = sorted(glob.glob(os.path.join(man_dir, "*.json")))

    for jp in json_files:
      stem = os.path.splitext(os.path.basename(jp))[0]
      img_path = find_image(frames_dir, stem)
      if not img_path:
        missing_imgs += 1
        print(f"[WARN] Не знайдено кадр для {jp}")
        continue

      with open(jp, "r", encoding="utf-8") as f:
        data = json.load(f)

      w_img = data.get("imageWidth")
      h_img = data.get("imageHeight")
      if not w_img or not h_img:
        import cv2
        img = cv2.imread(img_path)
        if img is not None:
          h_img, w_img = img.shape[:2]

      if not w_img or not h_img:
        print(f"[ERR] Немає розмірів кадру для {jp}")
        continue

      out_stem = f"eval_{bucket}_{stem}"
      img_ext = os.path.splitext(img_path)[1].lower()
      shutil.copy2(img_path, os.path.join(img_out, out_stem + img_ext))

      yolo_lines = []
      box_idx = 0

      for sh in data.get("shapes", []):
        if sh.get("shape_type") != "rectangle":
          continue
        pts = sh.get("points", [])
        if len(pts) < 2:
          continue

        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]

        x1 = max(0.0, min(xs))
        x2 = min(float(w_img), max(xs))
        y1 = max(0.0, min(ys))
        y2 = min(float(h_img), max(ys))

        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0.0 or bh <= 0.0:
          continue

        xc = ((x1 + x2) / 2.0) / float(w_img)
        yc = ((y1 + y2) / 2.0) / float(h_img)
        nw = bw / float(w_img)
        nh = bh / float(h_img)

        # клас 0 = vehicle
        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        dist_m = estimate_distance_m(bw, float(w_img))
        est_bucket = classify_bucket(dist_m)
        is_manual = sh.get("score") is None

        summary[bucket]["boxes"] += 1
        if is_manual:
          summary[bucket]["manual_null"] += 1
        else:
          summary[bucket]["auto_scored"] += 1

        if est_bucket == "0-200":
          summary[bucket]["est_0_200"] += 1
        elif est_bucket == "200-400":
          summary[bucket]["est_200_400"] += 1

        if est_bucket != bucket:
          summary[bucket]["mismatch_folder"] += 1

        box_records.append({
            "image": out_stem + img_ext,
            "source_bucket": bucket,
            "box_id": box_idx,
            "label": "vehicle",
            "class_id": 0,
            "source_type": "manual" if is_manual else "auto_or_edited",
            "score": sh.get("score"),
            "x1_px": round(x1, 2),
            "y1_px": round(y1, 2),
            "x2_px": round(x2, 2),
            "y2_px": round(y2, 2),
            "w_px": round(bw, 2),
            "h_px": round(bh, 2),
            "img_w_px": int(w_img),
            "img_h_px": int(h_img),
            "est_distance_m": round(dist_m, 2) if dist_m is not None else None,
            "est_bucket": est_bucket,
            "yolo_xc": round(xc, 6),
            "yolo_yc": round(yc, 6),
            "yolo_w": round(nw, 6),
            "yolo_h": round(nh, 6),
        })
        box_idx += 1

      with open(os.path.join(lbl_out, out_stem + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))

      summary[bucket]["frames"] += 1

  # Зберігаємо метадані по кожному боксу (JSON + CSV)
  meta_json_path = os.path.join(OUT_EVAL_DIR, "eval_boxes_distance.json")
  meta_csv_path = os.path.join(OUT_EVAL_DIR, "eval_boxes_distance.csv")

  with open(meta_json_path, "w", encoding="utf-8") as f:
    json.dump(box_records, f, ensure_ascii=False, indent=2)

  if box_records:
    with open(meta_csv_path, "w", newline="", encoding="utf-8") as f:
      writer = csv.DictWriter(f, fieldnames=list(box_records[0].keys()))
      writer.writeheader()
      writer.writerows(box_records)

  # Окремий data_eval.yaml для валідації через Ultralytics
  yaml_path = os.path.join(OUT_EVAL_DIR, "data_eval.yaml")
  with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(
        "path: dataset_eval\n"
        "train: images/eval\n"
        "val: images/eval\n\n"
        "nc: 1\n"
        "names:\n"
        "  0: vehicle\n"
    )

  print("=== EVAL DATASET ГОТОВИЙ ===")
  print(f"HFOV={HFOV_DEG} deg | Ref car width={REF_CAR_WIDTH_M} m")
  print(f"Пропущено кадрів без JSON/картинки: {missing_imgs}")
  for b in BUCKETS:
    s = summary[b]
    print(
        f"[{b}] кадрів={s['frames']}, боксів={s['boxes']} "
        f"(manual_null={s['manual_null']}, scored={s['auto_scored']}) | "
        f"за оцінкою: <=200m={s['est_0_200']}, >200m={s['est_200_400']}, "
        f"розбіжність із папкою={s['mismatch_folder']}"
    )
  print(f"Таблиця боксів: {meta_csv_path} та {meta_json_path}")
  print(f"YAML: {yaml_path}")


if __name__ == "__main__":
  build_eval_dataset()