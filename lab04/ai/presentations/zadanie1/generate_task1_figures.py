#!/usr/bin/env python3
"""Pełnowymiarowe wizualizacje YOLO11 COCO (zadanie 1, prezentacja)."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
RAW = Path("/workspace/data/raw") if Path("/workspace/data/raw").is_dir() else (ROOT.parent / "data").resolve()
IMG_ROOT = RAW / "images" / "10k"
WEIGHTS = ROOT / "saved_models/pretrained/downloaded/ultralytics/yolo11m-seg.pt"
OUT = Path(__file__).resolve().parent / "outputs"
COCO_TL, COCO_STOP = 9, 11


def collect_test_stems(limit: int | None = None) -> list[Path]:
    paths = sorted(IMG_ROOT.glob("test/*.jpg"))
    if limit:
        paths = paths[:limit]
    return paths


def score_stems(model: YOLO, paths: list[Path], imgsz: int, conf: float) -> list[tuple[int, int, Path]]:
    """(n_tl, n_stop, path) do doboru ciekawych kadrów."""
    scored: list[tuple[int, int, Path]] = []
    for p in paths:
        r = model.predict(str(p), imgsz=imgsz, conf=conf, verbose=False, device=0)[0]
        if r.boxes is None:
            scored.append((0, 0, p))
            continue
        cl = r.boxes.cls.cpu().numpy().astype(int)
        scored.append((int((cl == COCO_TL).sum()), int((cl == COCO_STOP).sum()), p))
    return scored


def pick_examples(model: YOLO, paths: list[Path], imgsz: int, conf: float, n_each: int) -> dict[str, list[Path]]:
    scored = score_stems(model, paths, imgsz, conf)
    by_tl = sorted(scored, key=lambda x: (-x[0], -x[1]))[:n_each]
    by_stop = sorted(scored, key=lambda x: (-x[1], -x[0]))[:n_each]
    mixed = sorted(scored, key=lambda x: (-(x[0] + x[1]), -x[0]))[:n_each]
    day_night: list[Path] = []
    lbl = RAW / "labels" / "100k"
    for _, _, p in mixed:
        if len(day_night) >= n_each:
            break
        j = lbl / "test" / f"{p.stem}.json"
        if not j.is_file():
            continue
        tod = json.loads(j.read_text()).get("attributes", {}).get("timeofday", "")
        if tod in ("daytime", "night") and p not in day_night:
            day_night.append(p)
    while len(day_night) < min(3, n_each) and mixed:
        day_night.append(mixed[len(day_night) % len(mixed)][2])
    return {
        "traffic_light": [x[2] for x in by_tl if x[0] > 0],
        "stop_sign": [x[2] for x in by_stop if x[1] > 0],
        "mixed": [x[2] for x in mixed if x[0] + x[1] > 0],
        "sceny": [x[2] for x in scored[: max(n_each, 6)]],
        "day_night": day_night[:n_each],
    }


def save_plot(result, out_path: Path) -> None:
    """Cienkie ramki, bez masek seg — etykiety nie zasłaniają obiektu."""
    im = result.plot(
        conf=True,
        line_width=1,
        font_size=0.45,
        masks=False,
        pil=False,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), im, [int(cv2.IMWRITE_JPEG_QUALITY), 96])


def run_one(model: YOLO, img: Path, out_dir: Path, stem: str, imgsz: int, conf: float, classes: list[int] | None, sub: str):
    kw = dict(imgsz=imgsz, conf=conf, verbose=False, device=0)
    if classes is not None:
        kw["classes"] = classes
    r = model.predict(str(img), **kw)[0]
    save_plot(r, out_dir / sub / f"{stem}_{sub}.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--conf-tl", type=float, default=0.10, help="Niższy próg tylko dla podfolderu traffic_light")
    ap.add_argument("--n", type=int, default=8, help="Ile unikalnych kadrów per kategoria")
    ap.add_argument("--scan-all-test", action="store_true", help="Przeskanuj cały test (wolne)")
    ap.add_argument("--stems", nargs="*", help="Tylko te klatki (bez czyszczenia całego outputs przy --update)")
    ap.add_argument("--update", action="store_true", help="Nadpisz pliki, nie usuwaj całego outputs/")
    args = ap.parse_args()

    weights = WEIGHTS if WEIGHTS.is_file() else ROOT / "saved_models/pretrained/downloaded/ultralytics/yolo11m.pt"
    model = YOLO(str(weights))

    names_path = Path(__file__).resolve().parent / "coco80_names.txt"
    names_path.write_text("\n".join(f"{i}\t{model.names[i]}" for i in range(len(model.names))) + "\n")

    conf_all = min(args.conf, args.conf_tl)

    paths = collect_test_stems(None if args.scan_all_test else 200)
    picks = pick_examples(model, paths, args.imgsz, conf_all, args.n)

    if args.stems:
        extra = [IMG_ROOT / "test" / f"{s}.jpg" for s in args.stems]
        extra = [p for p in extra if p.is_file()]
        picks = {"manual": extra}

    if not args.update:
        if OUT.exists():
            shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oryginaly").mkdir(exist_ok=True)

    seen: set[str] = set()

    def process(img: Path):
        if img.stem in seen:
            return
        seen.add(img.stem)
        shutil.copy2(img, OUT / "oryginaly" / img.name)
        run_one(model, img, OUT, img.stem, args.imgsz, conf_all, None, "pelny_obraz_wszystkie_klasy")
        run_one(model, img, OUT, img.stem, args.imgsz, args.conf_tl, [COCO_TL], "tylko_traffic_light")
        run_one(model, img, OUT, img.stem, args.imgsz, args.conf, [COCO_STOP], "tylko_stop_sign")
        run_one(model, img, OUT, img.stem, args.imgsz, args.conf_tl, [COCO_TL, COCO_STOP], "traffic_light_i_stop")

    for group in picks.values():
        for p in group:
            process(p)

    manifest = {
        "weights": str(weights),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "conf_all": conf_all,
        "conf_tl": args.conf_tl,
        "stems": sorted(seen),
        "picks": {k: [p.stem for p in v] for k, v in picks.items()},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Zapisano {len(seen)} obrazów → {OUT}")


if __name__ == "__main__":
    main()