from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil

EVAL_ROOT = Path("eval")
OUT_DIR = Path("eval_dataset")
BUCKETS = ("0-200", "200-400")
BUCKET_BOUNDARY_M = 200.0

# Параметри геометричної оцінки дистанції (горизонтальний FOV = 75°)
FOV_DEG = 75.0
REFERENCE_VEHICLE_WIDTH_M = 1.8

# Пріоритет джерел розмітки всередині .../frames/
LABEL_SUBDIRS = ("manual", "label", "auto_label")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class ObjectDistanceRecord:
  bucket_folder: str
  pred_bucket: str
  bucket_match: bool
  image_name: str
  json_source: str
  object_index: int
  label: str
  is_manual_score_null: bool
  score: float | None
  x1_px: float
  y1_px: float
  x2_px: float
  y2_px: float
  box_w_px: float
  box_h_px: float
  img_w_px: int
  img_h_px: int
  focal_px: float
  fov_deg: float
  ref_width_m: float
  estimated_distance_m: float


def compute_focal_length_px(img_width_px: int, fov_deg: float) -> float:
  """Обчислює фокусну відстань у пікселях за горизонтальним FOV."""
  if img_width_px <= 0 or not (0.0 < fov_deg < 180.0):
    raise ValueError(f"Некоректні параметри камери: width={img_width_px}, fov={fov_deg}")
  half_fov_rad = math.radians(fov_deg / 2.0)
  return img_width_px / (2.0 * math.tan(half_fov_rad))


def estimate_distance_m(
    box_width_px: float,
    img_width_px: int,
    fov_deg: float = FOV_DEG,
    ref_width_m: float = REFERENCE_VEHICLE_WIDTH_M,
) -> tuple[float, float]:
  """
    Повертає (estimated_distance_m, focal_px) для боксу шириною box_width_px.
    Використовує горизонтальну проєкцію: distance = (ref_width_m * focal_px) / box_width_px.
    """
  focal_px = compute_focal_length_px(img_width_px, fov_deg)
  if box_width_px <= 1e-6:
    return -1.0, focal_px
  distance_m = (ref_width_m * focal_px) / box_width_px
  return distance_m, focal_px


def classify_distance_bucket(distance_m: float, boundary_m: float = BUCKET_BOUNDARY_M) -> str:
  if distance_m < 0:
    return "invalid"
  return "0-200" if distance_m <= boundary_m else "200-400"


def find_image_for_stem(frames_dir: Path, stem: str) -> Path | None:
  for ext in IMG_EXTS:
    candidate = frames_dir / f"{stem}{ext}"
    if candidate.is_file():
      return candidate
  return None


def find_annotation_json(frames_dir: Path, stem: str) -> tuple[Path | None, str]:
  """Шукає JSON у підпапках manual -> label -> auto_label, а за потреби в корені frames_dir."""
  for subdir in LABEL_SUBDIRS:
    candidate = frames_dir / subdir / f"{stem}.json"
    if candidate.is_file():
      return candidate, subdir

  root_candidate = frames_dir / f"{stem}.json"
  if root_candidate.is_file():
    return root_candidate, "frames_root"

  return None, "missing"


def resolve_image_size(data: dict, img_path: Path) -> tuple[int, int]:
  w_img = data.get("imageWidth")
  h_img = data.get("imageHeight")
  if w_img and h_img:
    return int(w_img), int(h_img)

  try:
    import cv2

    img = cv2.imread(str(img_path))
    if img is not None:
      h, w = img.shape[:2]
      return int(w), int(h)
  except Exception:
    pass

  raise ValueError(f"Не вдалося визначити розмір зображення для {img_path}")


def collect_json_files(frames_dir: Path) -> list[tuple[Path, str]]:
  """Збирає унікальні JSON за стемом із урахуванням пріоритету папок."""
  stems_order: list[str] = []
  seen_stems: set[str] = set()

  for subdir in LABEL_SUBDIRS:
    sub_path = frames_dir / subdir
    if not sub_path.is_dir():
      continue
    for jp in sorted(sub_path.glob("*.json")):
      if jp.stem not in seen_stems:
        seen_stems.add(jp.stem)
        stems_order.append(jp.stem)

  for jp in sorted(frames_dir.glob("*.json")):
    if jp.stem not in seen_stems:
      seen_stems.add(jp.stem)
      stems_order.append(jp.stem)

  result: list[tuple[Path, str]] = []
  for stem in stems_order:
    jp, src = find_annotation_json(frames_dir, stem)
    if jp is not None:
      result.append((jp, src))
  return result


def build_eval_dataset() -> None:
  for bucket in BUCKETS:
    (OUT_DIR / "images" / bucket).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "labels" / bucket).mkdir(parents=True, exist_ok=True)

  records: list[ObjectDistanceRecord] = []
  stats = {
      "frames_total": 0,
      "boxes_total": 0,
      "manual_null_boxes": 0,
      "scored_auto_boxes": 0,
      "bucket_mismatches": 0,
      "missing_images": 0,
      "empty_label_frames": 0,
      "resolutions": set(),
      "by_bucket": {
          b: {"frames": 0, "boxes": 0, "est_0_200": 0, "est_200_400": 0}
          for b in BUCKETS
      },
  }

  for bucket in BUCKETS:
    frames_dir = EVAL_ROOT / bucket / "frames"
    if not frames_dir.is_dir():
      print(f"[WARN] Папку не знайдено: {frames_dir}")
      continue

    json_entries = collect_json_files(frames_dir)
    for jp, json_src in json_entries:
      stem = jp.stem
      img_path = find_image_for_stem(frames_dir, stem)
      if img_path is None:
        stats["missing_images"] += 1
        print(f"[WARN] Пропущено {jp}: не знайдено кадр у {frames_dir}")
        continue

      with jp.open("r", encoding="utf-8") as f:
        data = json.load(f)

      try:
        w_img, h_img = resolve_image_size(data, img_path)
      except ValueError as exc:
        print(f"[ERR] {exc}")
        continue

      stats["resolutions"].add(f"{w_img}x{h_img}")
      stats["frames_total"] += 1
      stats["by_bucket"][bucket]["frames"] += 1

      yolo_lines: list[str] = []
      obj_idx = 0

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

        box_w = x2 - x1
        box_h = y2 - y1
        if box_w <= 0.0 or box_h <= 0.0:
          continue

        xc = ((x1 + x2) / 2.0) / float(w_img)
        yc = ((y1 + y2) / 2.0) / float(h_img)
        nw = box_w / float(w_img)
        nh = box_h / float(h_img)

        # Клас 0 = vehicle
        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        dist_m, focal_px = estimate_distance_m(
            box_width_px=box_w,
            img_width_px=w_img,
            fov_deg=FOV_DEG,
            ref_width_m=REFERENCE_VEHICLE_WIDTH_M,
        )
        pred_bucket = classify_distance_bucket(dist_m)
        bucket_match = pred_bucket == bucket
        if not bucket_match:
          stats["bucket_mismatches"] += 1

        if pred_bucket == "0-200":
          stats["by_bucket"][bucket]["est_0_200"] += 1
        elif pred_bucket == "200-400":
          stats["by_bucket"][bucket]["est_200_400"] += 1

        score_val = sh.get("score")
        is_manual = score_val is None
        if is_manual:
          stats["manual_null_boxes"] += 1
        else:
          stats["scored_auto_boxes"] += 1

        stats["boxes_total"] += 1
        stats["by_bucket"][bucket]["boxes"] += 1

        records.append(
            ObjectDistanceRecord(
                bucket_folder=bucket,
                pred_bucket=pred_bucket,
                bucket_match=bucket_match,
                image_name=f"{bucket}_{img_path.name}",
                json_source=json_src,
                object_index=obj_idx,
                label=str(sh.get("label", "vehicle")),
                is_manual_score_null=is_manual,
                score=float(score_val) if score_val is not None else None,
                x1_px=round(x1, 2),
                y1_px=round(y1, 2),
                x2_px=round(x2, 2),
                y2_px=round(y2, 2),
                box_w_px=round(box_w, 2),
                box_h_px=round(box_h, 2),
                img_w_px=w_img,
                img_h_px=h_img,
                focal_px=round(focal_px, 2),
                fov_deg=FOV_DEG,
                ref_width_m=REFERENCE_VEHICLE_WIDTH_M,
                estimated_distance_m=round(dist_m, 2),
            )
        )
        obj_idx += 1

      if not yolo_lines:
        stats["empty_label_frames"] += 1

      out_stem = f"{bucket}_{stem}"
      dst_img = OUT_DIR / "images" / bucket / f"{out_stem}{img_path.suffix.lower()}"
      dst_lbl = OUT_DIR / "labels" / bucket / f"{out_stem}.txt"

      shutil.copy2(img_path, dst_img)
      with dst_lbl.open("w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))

  meta_json_path = OUT_DIR / "eval_distance_meta.json"
  meta_csv_path = OUT_DIR / "eval_distance_meta.csv"

  with meta_json_path.open("w", encoding="utf-8") as f:
    json.dump([asdict(r) for r in records], f, ensure_ascii=False, indent=2)

  if records:
    with meta_csv_path.open("w", newline="", encoding="utf-8") as f:
      writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
      writer.writeheader()
      for r in records:
        writer.writerow(asdict(r))

  print("=== EVAL ДАТАСЕТ ТА МЕТАДАНІ ДИСТАНЦІЇ ГОТОВІ ===")
  print(f"FOV: {FOV_DEG}° | Еталонна ширина авто: {REFERENCE_VEHICLE_WIDTH_M} м")
  print(f"Усього кадрів: {stats['frames_total']} | Усього боксів: {stats['boxes_total']}")
  print(
      f"Боксів: ручних (score=null): {stats['manual_null_boxes']} | "
      f"з score (авто): {stats['scored_auto_boxes']}"
  )
  for b in BUCKETS:
    bs = stats["by_bucket"][b]
    print(
        f"  Папка [{b} м]: кадрів={bs['frames']}, боксів={bs['boxes']} "
        f"(за геометрією: <=200m={bs['est_0_200']}, >200m={bs['est_200_400']})"
    )
  print(f"Розбіжностей між папкою та розрахунковим бакетом: {stats['bucket_mismatches']}")
  print(f"Порожніх .txt кадрів: {stats['empty_label_frames']} | Без картинки: {stats['missing_images']}")
  print(f"Роздільності: {sorted(stats['resolutions'])}")
  print(f"Файли метаданих: {meta_json_path}, {meta_csv_path}")


if __name__ == "__main__":
  build_eval_dataset()