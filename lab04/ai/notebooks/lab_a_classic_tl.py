"""Lab A — detekcja świateł (traffic_lights.ipynb) jako moduł do ewaluacji i FPS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tqdm.auto import tqdm

LAMP_COLORS = ["red", "yellow", "green"]
CROP_SIZE = (20, 40)
NEGATIVES_PER_IMAGE = 40
IOU_THRESHOLD = 0.5
NMS_IOU = 0.3
COLOR_MIN_FRAC = 0.02
SEED = 42

LAMP_RANGES = {
    "red": [((0, 80, 150), (10, 255, 255)), ((160, 80, 150), (179, 255, 255))],
    "yellow": [((11, 80, 150), (34, 255, 255))],
    "green": [((45, 60, 150), (100, 255, 255))],
}
LAMP_SCALES = (1.4, 2.0, 2.8)
HOUSING_RATIOS = (1.6, 2.2, 3.0)

_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = _ROOT / "model_evaluations" / "lab_b" / "classic_lab_a"
MODEL_PATH = CACHE_DIR / "svm_pipeline.joblib"
META_PATH = CACHE_DIR / "meta.json"


def clip_box(box, width, height):
    x1 = int(np.clip(np.floor(box[0]), 0, width - 1))
    y1 = int(np.clip(np.floor(box[1]), 0, height - 1))
    x2 = int(np.clip(np.ceil(box[2]), x1 + 1, width))
    y2 = int(np.clip(np.ceil(box[3]), y1 + 1, height))
    return x1, y1, x2, y2


def iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def best_iou(boxes, reference):
    if len(reference) == 0:
        return np.zeros(len(boxes))
    return np.asarray([iou(box, reference).max() for box in boxes])


def color_masks(image: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    masks = {}
    for color, ranges in LAMP_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv, low, high)
        masks[color] = mask
    return masks


def lamp_blobs(masks: dict[str, np.ndarray], image_height: int) -> list[tuple[float, float, float]]:
    blobs = []
    for mask in masks.values():
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, w, h, area in stats[1:]:
            if 2 <= w <= 40 and 2 <= h <= 40 and 0.5 <= w / h <= 2 and area >= 0.4 * w * h and y < 0.7 * image_height:
                blobs.append((x + w / 2, y + h / 2, max(w, h)))
    return blobs


def dark_housing_boxes(image: np.ndarray) -> list[list[float]]:
    height = image.shape[0]
    value = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 2]
    boxes: list[list[float]] = []
    for max_value in (50, 80):
        mask = (value < max_value).astype(np.uint8)
        mask[int(0.65 * height) :] = 0
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, w, h, area in stats[1:]:
            if 4 <= w <= 60 and 8 <= h <= 120 and 1.2 <= h / w <= 4 and area >= 0.5 * w * h:
                for pad in (0, 0.15):
                    boxes.append([x - pad * w, y - pad * h, x + w + pad * w, y + h + pad * h])
    return boxes


def candidate_boxes(image: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    height, width = image.shape[:2]
    masks = color_masks(image)
    boxes = dark_housing_boxes(image)
    for cx, cy, size in lamp_blobs(masks, height):
        for scale in LAMP_SCALES:
            box_width = scale * size
            boxes.append([cx - box_width / 2, cy - box_width / 2, cx + box_width / 2, cy + box_width / 2])
            for ratio in HOUSING_RATIOS:
                box_height = ratio * box_width
                for slot in range(3):
                    top = cy - box_height * (slot + 0.5) / 3
                    boxes.append([cx - box_width / 2, top, cx + box_width / 2, top + box_height])
    if not boxes:
        return np.zeros((0, 4)), masks
    boxes_arr = np.asarray(boxes, dtype=float).reshape(-1, 4)
    boxes_arr = np.clip(boxes_arr, 0, [width, height, width, height])
    keep = (boxes_arr[:, 2] - boxes_arr[:, 0] >= 2) & (boxes_arr[:, 3] - boxes_arr[:, 1] >= 2)
    return boxes_arr[keep], masks


def lamp_fractions(masks: dict[str, np.ndarray], box) -> list[float]:
    x1, y1, x2, y2 = box
    return [masks[color][y1:y2, x1:x2].mean() / 255 for color in LAMP_COLORS]


def crop_features(image: np.ndarray, masks: dict[str, np.ndarray], box) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = clip_box(box, width, height)
    crop = cv2.resize(image[y1:y2, x1:x2], CROP_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    shape = hog(gray, orientations=9, pixels_per_cell=(5, 5), cells_per_block=(2, 2), block_norm="L2-Hys")
    histograms = [
        np.histogram(hsv[:, :, channel], bins=8, range=(0, upper))[0] / gray.size
        for channel, upper in enumerate((180, 256, 256))
    ]
    darkness = [(hsv[:, :, 2] < 60).mean(), hsv[:, :, 2].mean() / 255]
    geometry = [np.log((x2 - x1) / (y2 - y1) + 1e-6), np.log(x2 - x1 + 1), y1 / height]
    return np.concatenate([shape, *histograms, lamp_fractions(masks, (x1, y1, x2, y2)), darkness, geometry]).astype(
        np.float32
    )


def image_features(image: np.ndarray, masks: dict[str, np.ndarray], boxes: np.ndarray) -> np.ndarray:
    return np.asarray([crop_features(image, masks, box) for box in boxes], dtype=np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = NMS_IOU) -> np.ndarray:
    order = np.argsort(-scores)
    keep = []
    while len(order):
        current = order[0]
        keep.append(current)
        rest = order[1:]
        if len(rest) == 0:
            break
        order = rest[iou(boxes[current], boxes[rest]) < threshold]
    return np.asarray(keep, dtype=int)


def light_color(masks: dict[str, np.ndarray], box, image_shape, min_fraction: float = COLOR_MIN_FRAC) -> str:
    fractions = lamp_fractions(masks, clip_box(box, image_shape[1], image_shape[0]))
    best = int(np.argmax(fractions))
    return LAMP_COLORS[best] if fractions[best] >= min_fraction else "unknown"


def score_image(image: np.ndarray, model: Pipeline) -> tuple[np.ndarray, np.ndarray, list[str]]:
    boxes, masks = candidate_boxes(image)
    if len(boxes) == 0:
        return boxes, np.zeros(0), []
    scores = model.decision_function(image_features(image, masks, boxes))
    colors = [light_color(masks, box, image.shape) for box in boxes]
    return boxes, scores, colors


def detect_scored(
    boxes: np.ndarray, scores: np.ndarray, colors: list[str], threshold: float
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    selected = np.flatnonzero(scores >= threshold)
    if len(selected) == 0:
        return np.zeros((0, 4)), np.zeros(0), []
    keep = selected[nms(boxes[selected], scores[selected])]
    return boxes[keep], scores[keep], [colors[k] for k in keep]


def _eval_scored(
    scored_by_stem: dict,
    truth_lights: dict,
    threshold: float,
) -> dict[str, float]:
    tp = fp = fn = 0
    for stem, (boxes, scores, colors) in scored_by_stem.items():
        pred_boxes, _, _ = detect_scored(boxes, scores, colors, threshold)
        gt_boxes, _ = truth_lights[stem]
        pairs = []
        matched_gt = set()
        for index, box in enumerate(pred_boxes):
            overlaps = iou(box, gt_boxes)
            for gi in np.argsort(-overlaps):
                if overlaps[gi] < IOU_THRESHOLD:
                    break
                if gi not in matched_gt:
                    matched_gt.add(gi)
                    pairs.append((index, gi))
                    break
        tp += len(pairs)
        fp += len(pred_boxes) - len(pairs)
        fn += len(gt_boxes) - len(pairs)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


class ClassicLabAPipeline:
    """Pełny pipeline Lab A: generatory + LinearSVC + HSV kolor."""

    def __init__(self, model: Pipeline, threshold: float):
        self.model = model
        self.threshold = float(threshold)

    def infer_rgb(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        boxes, scores, colors = score_image(image, self.model)
        return detect_scored(boxes, scores, colors, self.threshold)

    def run_stem(self, stem: str, read_rgb: Callable[[str], np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        return self.infer_rgb(read_rgb(stem))

    @classmethod
    def load(cls) -> ClassicLabAPipeline | None:
        if not MODEL_PATH.is_file() or not META_PATH.is_file():
            return None
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        model = joblib.load(MODEL_PATH)
        return cls(model, meta["threshold"])

    @classmethod
    def train_and_save(
        cls,
        train_stems: list[str],
        val_stems: list[str],
        read_rgb: Callable[[str], np.ndarray],
        truth_lights: dict,
    ) -> ClassicLabAPipeline:
        rng = np.random.default_rng(SEED)
        features, targets = [], []
        for stem in tqdm(train_stems, desc="Classic Lab A: train features"):
            image = read_rgb(stem)
            boxes, masks = candidate_boxes(image)
            gt_boxes, _ = truth_lights[stem]
            overlap = best_iou(boxes, gt_boxes)
            pos_cand = boxes[overlap >= IOU_THRESHOLD]
            if len(gt_boxes) and len(pos_cand):
                positives = np.vstack([pos_cand, gt_boxes])
            elif len(gt_boxes):
                positives = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
            else:
                positives = pos_cand
            negatives = boxes[overlap < 0.2]
            if len(negatives):
                negatives = negatives[rng.permutation(len(negatives))[:NEGATIVES_PER_IMAGE]]
            for group, target in ((positives, 1), (negatives, 0)):
                if len(group):
                    features.append(image_features(image, masks, group))
                    targets.append(np.full(len(group), target))
        X_train = np.vstack(features)
        y_train = np.concatenate(targets)
        model = make_pipeline(StandardScaler(), LinearSVC(C=0.01, class_weight="balanced", max_iter=5000))
        model.fit(X_train, y_train)

        val_scored = {}
        for stem in tqdm(val_stems, desc="Classic Lab A: val score"):
            image = read_rgb(stem)
            val_scored[stem] = score_image(image, model)
        thresholds = np.round(np.arange(-0.5, 2.51, 0.1), 2)
        val_rows = [_eval_scored(val_scored, truth_lights, float(t)) for t in thresholds]
        best_i = int(np.argmax([r["f1"] for r in val_rows]))
        threshold = float(thresholds[best_i])

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        META_PATH.write_text(
            json.dumps(
                {
                    "threshold": threshold,
                    "val_f1_at_threshold": val_rows[best_i]["f1"],
                    "train_pos": int(y_train.sum()),
                    "train_neg": int((y_train == 0).sum()),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return cls(model, threshold)

    @classmethod
    def load_or_train(
        cls,
        train_stems: list[str],
        val_stems: list[str],
        read_rgb: Callable[[str], np.ndarray],
        truth_lights: dict,
        *,
        force_retrain: bool = False,
    ) -> ClassicLabAPipeline:
        if not force_retrain:
            loaded = cls.load()
            if loaded is not None:
                return loaded
        return cls.train_and_save(train_stems, val_stems, read_rgb, truth_lights)


def load_or_train_default(
    train_stems: list[str],
    val_stems: list[str],
    read_rgb: Callable[[str], np.ndarray],
    truth_lights: dict,
) -> ClassicLabAPipeline:
    return ClassicLabAPipeline.load_or_train(train_stems, val_stems, read_rgb, truth_lights)


if __name__ == "__main__":
    import argparse
    import json
    from lab_b_helpers import measure_fps
    from lab_b_pipeline import build_ctx

    ap = argparse.ArgumentParser(description="Lab A classic TL: trenuj SVM (cache) i/lub zmierz FPS")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--fps-only", action="store_true")
    args = ap.parse_args()
    ctx = build_ctx()
    read_rgb = ctx.state["read_rgb"]
    pipe = ClassicLabAPipeline.load_or_train(
        ctx.train_stems,
        ctx.val_stems,
        read_rgb,
        ctx.truth_lights,
        force_retrain=args.retrain,
    )
    fps = measure_fps(lambda s: pipe.run_stem(s, read_rgb), ctx.test_stems)
    payload = {
        "full": fps,
        "threshold": pipe.threshold,
        "protocol": "warmup 5 + 200 klatek test, wall time CPU",
    }
    print(json.dumps(payload, indent=2))
    if args.fps_only:
        out = _ROOT / "model_evaluations" / "lab_b" / "task1_2_summary.json"
        if out.is_file():
            summary = json.loads(out.read_text())
            summary["fps_classic_pipeline"] = payload
            out.write_text(json.dumps(summary, indent=2) + "\n")