"""Wspólna logika ewaluacji Lab B (cache predykcji, YOLO, kolor A/B/C, segmentacja)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix as sk_confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
from ultralytics import YOLO

LAMP_COLORS = ["red", "yellow", "green"]
COLORS = LAMP_COLORS + ["unknown"]
COCO_TL, COCO_STOP = 9, 11
CLS_SIGN = 0
CLS_HOUSING = 1
CLS_LAMP = {3: "red", 4: "yellow", 5: "green"}

LAMP_RANGES = {
    "red": [((0, 80, 150), (10, 255, 255)), ((160, 80, 150), (179, 255, 255))],
    "yellow": [((11, 80, 150), (34, 255, 255))],
    "green": [((45, 60, 150), (100, 255, 255))],
}


def clip_box(box, width, height):
    box = np.asarray(box, dtype=float).reshape(-1)[:4]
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


def match(pred_boxes, gt_boxes, thr: float = 0.5):
    matched_gt = set()
    pairs = []
    for idx, box in enumerate(pred_boxes):
        ov = iou(box, gt_boxes)
        for gi in np.argsort(-ov):
            if ov[gi] < thr:
                break
            if gi not in matched_gt:
                matched_gt.add(gi)
                pairs.append((idx, gi))
                break
    return pairs


def detection_metrics(pred_by_stem: dict, gt_boxes_by_stem: dict, stems: list[str]) -> dict:
    tp = fp = fn = 0
    for stem in stems:
        pred = pred_by_stem.get(stem, np.zeros((0, 4)))
        gt = gt_boxes_by_stem[stem]
        pairs = match(pred, gt)
        tp += len(pairs)
        fp += len(pred) - len(pairs)
        fn += len(gt) - len(pairs)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


Scored = dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


def save_scored_cache(path: Path, scored: Scored) -> None:
    stems = sorted(scored)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        stems=np.array(stems),
        boxes=np.array([scored[s][0] for s in stems], dtype=object),
        scores=np.array([scored[s][1] for s in stems], dtype=object),
        classes=np.array([scored[s][2] for s in stems], dtype=object),
    )


def load_scored_cache(path: Path) -> Scored | None:
    if not path.is_file():
        return None
    z = np.load(path, allow_pickle=True)
    stems = [str(s) for s in z["stems"]]
    return {s: (z["boxes"][i], z["scores"][i], z["classes"][i]) for i, s in enumerate(stems)}


def preds_from_scored(scored: Scored, min_conf: float, cls_id: int | None = None) -> dict[str, np.ndarray]:
    out = {}
    for stem, (xyxy, sc, cl) in scored.items():
        m = sc >= min_conf
        if cls_id is not None:
            m &= cl == cls_id
        out[stem] = xyxy[m]
    return out


def best_conf_from_scored(scored: Scored, gt_boxes_by_stem: dict, stems: list[str], cls_id: int | None = None) -> float:
    conf_grid = np.round(np.arange(0.05, 0.81, 0.05), 2)
    best_c, best_f1 = 0.1, -1.0
    for c in conf_grid:
        preds = preds_from_scored(scored, float(c), cls_id=cls_id)
        f1 = detection_metrics(preds, gt_boxes_by_stem, stems)["f1"]
        if f1 > best_f1:
            best_f1, best_c = f1, float(c)
    return best_c


@torch.no_grad()
def yolo_infer_scored(
    stems: list[str],
    weights: Path,
    read_bgr: Callable[[str], np.ndarray],
    *,
    imgsz: int,
    conf: float = 0.01,
    classes: list[int] | None = None,
    device: int | str = 0,
) -> Scored:
    model = YOLO(str(weights))
    out: Scored = {}
    for stem in tqdm(stems, desc=f"YOLO {weights.name}"):
        res = model.predict(read_bgr(stem), conf=conf, imgsz=imgsz, verbose=False, device=device, classes=classes)[0]
        if res.boxes is None or len(res.boxes) == 0:
            out[stem] = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))
            continue
        out[stem] = (
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
        )
    del model
    torch.cuda.empty_cache()
    return out


def filter_coco_tl(scored: Scored) -> Scored:
    return {
        s: (b[cl == COCO_TL], sc[cl == COCO_TL], np.full((cl == COCO_TL).sum(), COCO_TL, dtype=int))
        for s, (b, sc, cl) in scored.items()
    }


def find_yolo_ft_run(finetuned_root: Path, *, prefer_lab_a_10k: bool = True) -> Path | None:
    search_roots: list[Path] = []
    for rel in (
        ("yolo11m_seg",),
        ("groups", "full_run", "yolo11m_seg"),
    ):
        p = finetuned_root.joinpath(*rel)
        if p.is_dir():
            search_roots.append(p)
    if not search_roots:
        return None

    def _weight_path(run_dir: Path) -> Path | None:
        for w in (
            run_dir / "ultralytics" / "weights" / "best.pt",
            run_dir / "weights" / "best.pt",
            run_dir / "best.pt",
        ):
            if w.is_file():
                return w
        return None

    picked: list[tuple[int, float, Path]] = []
    for root in search_roots:
        for run_dir in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            meta = run_dir / "run_meta.json"
            if not meta.is_file():
                continue
            m = json.loads(meta.read_text())
            if m.get("epochs") == 1 and m.get("max_train_images", 0) not in (0, 64):
                continue
            if m.get("epochs") == 1 and int(m.get("eval_test_images", 0) or 0) <= 8:
                continue
            if m.get("run_group") in ("smoke_test", "smoke"):
                continue
            if m.get("run_tag") != "ft-yolo11m-10k":
                continue
            w = _weight_path(run_dir)
            if w is None:
                continue
            score = 0
            if m.get("data_subset") == "lab_a_10k":
                score += 4 if prefer_lab_a_10k else 1
            if m.get("run_group") == "full_run":
                score += 2
            if (run_dir / "_FINISHED_").is_file():
                score += 1
            picked.append((score, run_dir.stat().st_mtime, w))
    if not picked:
        return None
    picked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return picked[0][2]


def color_masks_rgb(image_rgb: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    return {
        c: sum((cv2.inRange(hsv, low, high) for low, high in LAMP_RANGES[c]), np.zeros(hsv.shape[:2], np.uint8))
        for c in LAMP_COLORS
    }


def lamp_fractions(masks: dict[str, np.ndarray], box, shape, min_v: int = 0) -> list[float]:
    x1, y1, x2, y2 = clip_box(box, shape[1], shape[0])
    roi = (x2 - x1) * (y2 - y1)
    if roi <= 0:
        return [0.0, 0.0, 0.0]
    if min_v > 0:
        # approximate bright filter via V channel in ROI applied per mask
        pass
    return [masks[c][y1:y2, x1:x2].mean() / 255 for c in LAMP_COLORS]


def light_color_a(masks, box, shape, min_fraction=0.02) -> str:
    fr = lamp_fractions(masks, box, shape)
    i = int(np.argmax(fr))
    return LAMP_COLORS[i] if fr[i] >= min_fraction else "unknown"


def light_color_b(
    masks,
    image_rgb,
    box,
    *,
    min_fraction=0.02,
    v_min=150,
    pos_w=0.35,
) -> str:
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = clip_box(box, w, h)
    roi_area = max((x2 - x1) * (y2 - y1), 1)
    hsv_roi = cv2.cvtColor(image_rgb[y1:y2, x1:x2], cv2.COLOR_RGB2HSV)
    v = hsv_roi[:, :, 2]
    scores: dict[str, float] = {}
    fr: dict[str, float] = {}
    for ci, c in enumerate(LAMP_COLORS):
        m = (masks[c][y1:y2, x1:x2] > 0) & (v >= v_min)
        n_bright = int(m.sum())
        fr[c] = n_bright / roi_area
        if n_bright == 0:
            scores[c] = 0.0
            continue
        cy = (m.nonzero()[0].mean() + 0.5) / max(y2 - y1, 1)
        slot = (0.15, 0.5, 0.85)[ci]
        pos_score = 1.0 - min(abs(cy - slot) / 0.5, 1.0)
        scores[c] = fr[c] * (1 - pos_w) + pos_score * pos_w
    best = max(scores, key=scores.get)
    return best if fr[best] >= min_fraction else "unknown"


def jitter_box(box, shape, rng: np.random.Generator, scale: float = 0.1) -> np.ndarray:
    box = np.asarray(box, dtype=float).reshape(-1)[:4]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    dx, dy = rng.uniform(-scale, scale, 2) * bw, rng.uniform(-scale, scale, 2) * bh
    dw, dh = rng.uniform(-scale, scale, 2) * bw * 0.5, rng.uniform(-scale, scale, 2) * bh * 0.5
    nb = np.array([x1 + dx, y1 + dy, x2 + dx + dw, y2 + dy + dh], dtype=float)
    nb[0] = np.clip(nb[0], 0, shape[1] - 1)
    nb[1] = np.clip(nb[1], 0, shape[0] - 1)
    nb[2] = np.clip(nb[2], nb[0] + 1, shape[1])
    nb[3] = np.clip(nb[3], nb[1] + 1, shape[0])
    return nb


def color_features_rgb(image_rgb: np.ndarray, box, v_min: int = 150) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = clip_box(box, w, h)
    roi = image_rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return np.zeros(23, dtype=np.float32)
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    bright = hsv[:, :, 2] >= v_min
    if not bright.any():
        return np.zeros(23, dtype=np.float32)
    hb, sb, vb = hsv[bright, 0], hsv[bright, 1], hsv[bright, 2]
    hist_h = np.bincount((hb // 18).astype(int), minlength=10)[:10].astype(np.float32)
    hist_h /= hist_h.sum() + 1e-6
    thirds = []
    rh, rw = bright.shape
    for axis, n in ((0, 3), (1, 3)):
        step = max(rh if axis == 0 else rw, 1) // n
        for t in range(n):
            sl = bright[t * step : (t + 1) * step if t < n - 1 else None, :] if axis == 0 else bright[:, t * step : (t + 1) * step if t < n - 1 else None]
            thirds.append(sl.mean())
    feat = np.concatenate(
        [
            hist_h,
            [hb.mean(), sb.mean(), vb.mean(), vb.max(), bright.mean(), (y2 - y1) / max(h, 1), (x2 - x1) / max(w, 1)],
            np.array(thirds, dtype=np.float32),
        ]
    )
    return np.nan_to_num(feat.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def train_color_classifier(
    stems: list[str],
    truth_lights: dict,
    read_rgb: Callable[[str], np.ndarray],
    val_stems: list[str],
    rng: np.random.Generator,
    v_min: int = 150,
):
    label_map = {c: i for i, c in enumerate(LAMP_COLORS + ["unknown"])}
    X_tr, y_tr = [], []
    for stem in stems:
        img = read_rgb(stem)
        for box, col in zip(*truth_lights[stem]):
            if col not in LAMP_COLORS:
                continue
            X_tr.append(color_features_rgb(img, jitter_box(box, img.shape, rng), v_min=v_min))
            y_tr.append(label_map[col])
    X_va, y_va = [], []
    for stem in val_stems:
        img = read_rgb(stem)
        for box, col in zip(*truth_lights[stem]):
            if col not in LAMP_COLORS:
                continue
            X_va.append(color_features_rgb(img, box, v_min=v_min))
            y_va.append(label_map[col])
    X_tr, y_tr = np.stack(X_tr), np.array(y_tr)
    X_va, y_va = np.stack(X_va), np.array(y_va)
    best = None
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=C, random_state=42))
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        ba = balanced_accuracy_score(y_va, pred)
        if best is None or ba > best[0]:
            best = (ba, C, clf)
    inv = {v: k for k, v in label_map.items()}

    def predict_c(img, _masks, box):
        feat = color_features_rgb(img, box, v_min=v_min).reshape(1, -1)
        return inv[int(best[2].predict(feat)[0])]

    return predict_c, {"C": best[1], "balanced_acc_val": best[0]}


def boxes_from_semantic(sem: np.ndarray, min_area: int = 16) -> tuple[np.ndarray, list[str]]:
    union = np.isin(sem, (2, 3, 4, 5))
    if not union.any():
        return np.zeros((0, 4)), []
    binary = union.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes, colors = [], []
    for lab in range(1, n):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h = stats[lab, :4]
        region = labels == lab
        lamp_counts = {c: int((sem[region] == cid).sum()) for cid, c in CLS_LAMP.items()}
        dom = max(lamp_counts, key=lamp_counts.get)
        col = dom if lamp_counts[dom] > 0 else "unknown"
        boxes.append([float(x), float(y), float(x + w), float(y + h)])
        colors.append(col)
    return np.asarray(boxes, dtype=float), colors


def yolo_ft_lights(scored: Scored, min_conf: float) -> dict[str, np.ndarray]:
    return preds_from_scored(scored, min_conf, cls_id=CLS_HOUSING)


def ft_run_meta_for_weights(weights: Path) -> dict:
    run_dir = weights.parent
    if run_dir.name == "weights":
        run_dir = run_dir.parent
    if run_dir.name == "ultralytics":
        run_dir = run_dir.parent
    meta = run_dir / "run_meta.json"
    if meta.is_file():
        return json.loads(meta.read_text())
    return {}


def ft_sign_detection_metrics(
    test_stems: list[str],
    scored: Scored,
    truth_signs: dict,
    min_conf: float,
) -> dict[str, float]:
    preds = preds_from_scored(scored, min_conf, cls_id=CLS_SIGN)
    return detection_metrics(preds, truth_signs, test_stems)


def ft_pipeline_color_df(
    test_stems: list[str],
    scored: Scored,
    truth_lights: dict,
    min_conf_housing: float,
    min_conf_lamp: float = 0.25,
) -> pd.DataFrame:
    rows = []
    for stem in test_stems:
        boxes, scores, cl = scored.get(stem, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)))
        m = (scores >= min_conf_housing) & (cl == CLS_HOUSING)
        pred_boxes = boxes[m]
        gt_boxes, gt_cols = truth_lights[stem]
        pairs = match(pred_boxes, gt_boxes)
        matched_p = {i for i, _ in pairs}
        matched_g = {j for _, j in pairs}
        for pi, gi in pairs:
            pred_c = color_from_yolo_lamps(scored, stem, pred_boxes[pi], min_conf_lamp)
            rows.append({"kind": "TP", "true": gt_cols[gi], "pred": pred_c})
        for gi in range(len(gt_boxes)):
            if gi not in matched_g:
                rows.append({"kind": "FN", "true": gt_cols[gi], "pred": None})
        for pi in range(len(pred_boxes)):
            if pi not in matched_p:
                rows.append({"kind": "FP", "true": None, "pred": None})
    return pd.DataFrame(rows)


def color_from_yolo_lamps(scored: Scored, stem: str, housing_box, min_conf: float = 0.25) -> str:
    b, sc, cl = scored.get(stem, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)))
    x1, y1, x2, y2 = housing_box
    best_c, best_s = "unknown", 0.0
    for box, conf, cid in zip(b, sc, cl):
        if int(cid) not in (2, 3, 4) or conf < min_conf:
            continue
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if not (x1 <= cx <= x2 and y1 <= cy <= y2):
            continue
        lamp = {2: "red", 3: "yellow", 4: "green"}.get(int(cid), "unknown")
        if conf > best_s:
            best_s, best_c = conf, lamp
    return best_c


def recall_by_color_gt(scored: Scored, truth_lights, stems, conf: float, tl_scored: Scored | None = None) -> pd.DataFrame:
    tl_scored = tl_scored or filter_coco_tl(scored)
    rows = []
    for stem in stems:
        b, sc, _ = tl_scored[stem]
        pred = b[sc >= conf]
        gt_boxes, gt_cols = truth_lights[stem]
        matched = {gi for _, gi in match(pred, gt_boxes)}
        for gi, col in enumerate(gt_cols):
            rows.append({"color": col, "hit": gi in matched})
    df = pd.DataFrame(rows)
    return df.groupby("color")["hit"].agg(["sum", "count", "mean"]).rename(columns={"mean": "recall"})


def recall_by_height(scored: Scored, truth_lights, stems, conf: float, cls_filter=None) -> pd.DataFrame:
    def bucket(h):
        if h < 15:
            return "<15"
        if h <= 30:
            return "15-30"
        return ">30"

    rows = []
    for stem in stems:
        if cls_filter:
            pred = preds_from_scored(scored, conf, cls_id=cls_filter).get(stem, np.zeros((0, 4)))
        else:
            tl = filter_coco_tl(scored)[stem]
            pred = tl[0][tl[1] >= conf]
        gt_boxes, _ = truth_lights[stem]
        matched = {gi for _, gi in match(pred, gt_boxes)}
        for gi in range(len(gt_boxes)):
            h = gt_boxes[gi, 3] - gt_boxes[gi, 1]
            rows.append({"bucket": bucket(h), "hit": gi in matched})
    return pd.DataFrame(rows).groupby("bucket")["hit"].agg(["sum", "count", "mean"]).rename(columns={"mean": "recall"})


def hybrid_color_df(test_stems, preds_tl, truth_lights, read_rgb, color_fn) -> pd.DataFrame:
    rows = []
    for stem in test_stems:
        img = read_rgb(stem)
        masks = color_masks_rgb(img)
        pred_boxes = preds_tl.get(stem, np.zeros((0, 4)))
        gt_boxes, gt_colors = truth_lights[stem]
        pairs = match(pred_boxes, gt_boxes)
        mp, mg = {i for i, _ in pairs}, {j for _, j in pairs}
        for pi, gi in pairs:
            rows.append(
                {
                    "kind": "TP",
                    "stem": stem,
                    "pi": pi,
                    "true": gt_colors[gi],
                    "pred": color_fn(img, masks, pred_boxes[pi]),
                }
            )
        for gi in range(len(gt_boxes)):
            if gi not in mg:
                rows.append({"kind": "FN", "true": gt_colors[gi], "pred": None})
        for pi in range(len(pred_boxes)):
            if pi not in mp:
                rows.append({"kind": "FP", "true": None, "pred": color_fn(img, masks, pred_boxes[pi])})
    return pd.DataFrame(rows)


def color_metrics_tp(tp_df: pd.DataFrame) -> dict:
    tp = tp_df.dropna(subset=["pred"])
    acc = (tp["true"] == tp["pred"]).mean() if len(tp) else 0.0
    lit = tp[tp["true"].isin(LAMP_COLORS)]
    lit_acc = (lit["true"] == lit["pred"]).mean() if len(lit) else 0.0
    unk = tp[tp["true"] == "unknown"]
    unk_acc = (unk["true"] == unk["pred"]).mean() if len(unk) else 0.0
    ba = balanced_accuracy_score(tp["true"], tp["pred"]) if len(tp) else 0.0
    return {"acc_all_tp": acc, "acc_lit": lit_acc, "acc_unknown": unk_acc, "balanced_acc": ba}


def confusion_table(tp_df: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(tp_df["true"], tp_df["pred"], rownames=["true"], colnames=["pred"]).reindex(
        index=COLORS, columns=COLORS, fill_value=0
    )


def measure_fps(predict_fn, stems: list[str], warmup: int = 5, sample_n: int = 200) -> float:
    """Wall time: warmup + sample_n klatek; na GPU cuda.synchronize przed/po pętli."""
    if len(stems) <= warmup:
        warmup = max(0, len(stems) // 5)
    sample = stems[warmup : warmup + sample_n]
    if not sample:
        sample = stems[warmup:]
    for s in stems[:warmup]:
        predict_fn(s)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in sample:
        predict_fn(s)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return len(sample) / max(time.perf_counter() - t0, 1e-9)


def stop_sign_table(
    stems: list[str],
    yolo_predict,
    truth_signs: dict,
    conf_list: tuple[float, ...] = (0.10, 0.25, 0.50),
) -> pd.DataFrame:
    rows = []
    n_gt = sum(len(truth_signs[s]) for s in stems)
    for conf in conf_list:
        tp = fp = 0
        n_pred = 0
        for stem in stems:
            xyxy, sc, cl = yolo_predict(stem, conf=conf)
            m = cl == COCO_STOP
            pred = xyxy[m]
            gt = truth_signs[stem]
            pairs = match(pred, gt)
            tp += len(pairs)
            fp += len(pred) - len(pairs)
            n_pred += len(pred)
        hit_gt = tp  # recall uses all signs as GT
        rows.append(
            {
                "conf": conf,
                "detections": n_pred,
                "tp_among_signs": tp,
                "precision_on_det": tp / max(n_pred, 1),
                "recall_all_signs": tp / max(n_gt, 1),
            }
        )
    return pd.DataFrame(rows)