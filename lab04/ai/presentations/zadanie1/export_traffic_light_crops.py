#!/usr/bin/env python3
"""Wycinki detekcji COCO (traffic light / stop sign) + kolaż z outputs/oryginaly/."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = Path(__file__).resolve().parent / "outputs"
ORYG = OUT_BASE / "oryginaly"
COCO_TL, COCO_STOP = 9, 11

PRESETS = {
    "traffic_light": dict(
        class_id=COCO_TL,
        tag="tl",
        crops_dir="wycinki_traffic_light",
        collage="kolaż_traffic_lights_podglad.jpg",
        collage_native="kolaż_traffic_lights_1do1.jpg",
        manifest_conf_key="conf_tl",
        default_conf=0.10,
    ),
    "stop_sign": dict(
        class_id=COCO_STOP,
        tag="stop",
        crops_dir="wycinki_stop_sign",
        collage="kolaż_stop_signs_podglad.jpg",
        collage_native="kolaż_stop_signs_1do1.jpg",
        manifest_conf_key="conf",
        default_conf=0.25,
    ),
}


def clip_xyxy(box, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = map(int, map(round, box))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0, 0, 0, 0
    return x1, y1, x2, y2


def make_collage(crops: list[tuple[np.ndarray, str]], out_path: Path, cell_max: int, pad: int = 4) -> None:
    """Kolaż podglądowy: każdy wycinek przeskalowany do cell_max (długi bok), nie dotyka plików w wycinki/."""
    if not crops:
        return
    thumbs: list[np.ndarray] = []
    for im, _ in crops:
        ih, iw = im.shape[:2]
        scale = cell_max / max(ih, iw, 1)
        nh, nw = max(1, int(round(ih * scale))), max(1, int(round(iw * scale)))
        thumbs.append(cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA))

    n = len(thumbs)
    cols = max(1, int(math.ceil(math.sqrt(n * 1.8))))
    rows = int(math.ceil(n / cols))
    row_heights = [0] * rows
    row_widths = [0] * rows
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        row_heights[r] = max(row_heights[r], t.shape[0])
        row_widths[r] = row_widths[r] + t.shape[1] + pad
    canvas_h = sum(row_heights) + pad * (rows + 1)
    canvas_w = max(row_widths) + pad * 2
    canvas = np.full((canvas_h, canvas_w, 3), 240, dtype=np.uint8)

    y = pad
    for r in range(rows):
        x = pad
        for c in range(cols):
            i = r * cols + c
            if i >= n:
                break
            t = thumbs[i]
            canvas[y : y + t.shape[0], x : x + t.shape[1]] = t
            x += t.shape[1] + pad
        y += row_heights[r] + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def make_collage_native(crops: list[tuple[np.ndarray, str]], out_path: Path, pad: int = 2) -> None:
    """Kolaż 1:1 — każdy piksel wycinka w oryginalnym rozmiarze (może być bardzo szeroki)."""
    if not crops:
        return
    heights = [im.shape[0] for im, _ in crops]
    widths = [im.shape[1] for im, _ in crops]
    cols = max(1, int(math.ceil(math.sqrt(len(crops) * 2))))
    rows = int(math.ceil(len(crops) / cols))
    row_h = [0] * rows
    for i, h in enumerate(heights):
        row_h[i // cols] = max(row_h[i // cols], h)
    total_w = 0
    for r in range(rows):
        wsum = sum(widths[r * cols + c] + pad for c in range(cols) if r * cols + c < len(crops))
        total_w = max(total_w, wsum + pad)
    canvas_h = sum(row_h) + pad * (rows + 1)
    canvas = np.full((canvas_h, total_w, 3), 240, dtype=np.uint8)
    y = pad
    for r in range(rows):
        x = pad
        for c in range(cols):
            i = r * cols + c
            if i >= len(crops):
                break
            im = crops[i][0]
            canvas[y : y + im.shape[0], x : x + im.shape[1]] = im
            x += im.shape[1] + pad
        y += row_h[r] + pad
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def export_kind(model, images, preset: dict, conf: float, imgsz: int, cell: int) -> None:
    crops_dir = OUT_BASE / preset["crops_dir"]
    if crops_dir.exists():
        for p in crops_dir.glob("*.jpg"):
            p.unlink()
    crops_dir.mkdir(parents=True, exist_ok=True)

    cls_id = preset["class_id"]
    tag = preset["tag"]
    meta = []
    collage_items: list[tuple[np.ndarray, str]] = []

    for img_path in images:
        bgr = cv2.imdecode(np.frombuffer(img_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        r = model.predict(bgr, imgsz=imgsz, conf=conf, classes=[cls_id], verbose=False, device=0)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        for i, (box, cf) in enumerate(zip(boxes, confs)):
            x1, y1, x2, y2 = clip_xyxy(box, w, h)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = bgr[y1:y2, x1:x2].copy()
            ch, cw = crop.shape[:2]
            name = f"{img_path.stem}_{tag}{i:02d}_c{cf:.2f}_{cw}x{ch}.jpg"
            cv2.imwrite(str(crops_dir / name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            collage_items.append((crop, name))
            meta.append(
                dict(stem=img_path.stem, idx=i, conf=float(cf), w=cw, h=ch, file=name, box=[x1, y1, x2, y2])
            )

    (crops_dir / "index.json").write_text(json.dumps(meta, indent=2) + "\n")
    make_collage(collage_items, OUT_BASE / preset["collage"], cell)
    if len(collage_items) <= 120:
        make_collage_native(collage_items, OUT_BASE / preset["collage_native"])

    print(f"{preset['crops_dir']}: {len(meta)} wycinków, kolaż → {OUT_BASE / preset['collage']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--kind",
        choices=list(PRESETS),
        nargs="+",
        default=["traffic_light", "stop_sign"],
        help="Które klasy eksportować",
    )
    ap.add_argument("--conf", type=float, default=None, help="Nadpisanie conf (domyślnie z manifestu lub preset)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--cell", type=int, default=180, help="Długi bok miniatury w kolażu podglądowym")
    args = ap.parse_args()

    manifest_data = {}
    if (OUT_BASE / "manifest.json").is_file():
        manifest_data = json.loads((OUT_BASE / "manifest.json").read_text())

    images = sorted(ORYG.glob("*.jpg"))
    if not images:
        raise SystemExit(f"Brak obrazów w {ORYG}")

    weights = ROOT / "saved_models/pretrained/downloaded/ultralytics/yolo11m-seg.pt"
    model = YOLO(str(weights))

    for kind in args.kind:
        preset = PRESETS[kind]
        conf = args.conf
        if conf is None:
            conf = float(manifest_data.get(preset["manifest_conf_key"], preset["default_conf"]))
        export_kind(model, images, preset, conf, args.imgsz, args.cell)


if __name__ == "__main__":
    main()