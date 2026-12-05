from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# ============================ CONFIG ============================
WEIGHTS = r"runs/detect/exp_p2p3_428k_v2/weights/best.pt"
IMG_DIR = Path(r"dataset_eval/images/eval")
LBL_DIR = Path(r"dataset_eval/labels/eval")
OUT = Path("results")
CONF, IMGSZ = 0.25, 640
FPS = 5               # швидкість відео
N_STILLS = 6          # скільки кадрів зберегти окремо для README
VID_W, VID_H = 1280, 720   # парні розміри, однакові для всіх кадрів
# ================================================================

(OUT / "eval_frames").mkdir(parents=True, exist_ok=True)
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def fit(im, W=VID_W, H=VID_H):
    """Letterbox: зберігає пропорції, додає чорні поля."""
    h, w = im.shape[:2]
    s = min(W / w, H / h)
    r = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W, 3), np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    return canvas


def make_writer(path):
    """Пробує кілька кодеків, повертає перший робочий."""
    for ext, codec in ((".mp4", "mp4v"), (".mp4", "avc1"), (".avi", "XVID"), (".avi", "MJPG")):
        p = path.with_suffix(ext)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*codec), FPS, (VID_W, VID_H))
        if w.isOpened():
            print(f"Кодек: {codec} -> {p.name}")
            return w, p
    raise SystemExit("Жоден відеокодек не спрацював")


def draw(im, model):
    H, W = im.shape[:2]
    return H, W


def main():
    model = YOLO(WEIGHTS)
    imgs = sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in EXT)
    if not imgs:
        raise SystemExit(f"Немає кадрів у {IMG_DIR}")
    step = max(1, len(imgs) // N_STILLS)
    writer, vpath = make_writer(OUT / "demo.mp4")
    n_gt = n_pred = 0

    for i, p in enumerate(imgs):
        im = cv2.imread(str(p))
        if im is None:
            print(f"[WARN] не прочитано {p.name}")
            continue
        H, W = im.shape[:2]
        raw = im.copy()   # для інференсу без намальованих GT

        # GT (зелений)
        lbl = LBL_DIR / (p.stem + ".txt")
        if lbl.exists():
            for l in lbl.read_text().splitlines():
                if not l.strip():
                    continue
                _, xc, yc, w, h = map(float, l.split()[:5])
                cv2.rectangle(im, (int((xc - w / 2) * W), int((yc - h / 2) * H)),
                              (int((xc + w / 2) * W), int((yc + h / 2) * H)), (0, 200, 0), 2)
                n_gt += 1

        # Передбачення (червоний)
        r = model.predict(raw, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 0), 2)
            cv2.putText(im, f"{c:.2f}", (int(b[0]), max(12, int(b[1]) - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            n_pred += 1

        # Підпис
        cv2.putText(im, f"green=GT  red=pred (conf>={CONF})", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        if i % step == 0 and len(list((OUT / "eval_frames").glob("*.jpg"))) < N_STILLS:
            cv2.imwrite(str(OUT / "eval_frames" / f"{p.stem}.jpg"), im)

        writer.write(fit(im))

    writer.release()
    print(f"Кадрів: {len(imgs)} | GT боксів: {n_gt} | передбачень: {n_pred}")
    print(f"Відео: {vpath.resolve()}")
    print(f"Кадри: {(OUT / 'eval_frames').resolve()}")


if __name__ == "__main__":
    main()