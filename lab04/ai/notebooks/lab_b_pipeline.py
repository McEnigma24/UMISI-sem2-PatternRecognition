"""Wykonanie raportu Lab B — wywoływane z notebooka lub jako skrypt."""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

# src (infer, classes)
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
_NB = Path(__file__).resolve().parent
if str(_NB) not in sys.path:
    sys.path.insert(0, str(_NB))

os.environ.setdefault("HF_HOME", str(_ROOT / "saved_models" / "pretrained" / "downloaded" / "hf"))
os.environ.setdefault("TORCH_HOME", str(_ROOT / "saved_models" / "pretrained" / "downloaded" / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ROOT / "saved_models" / "pretrained" / "downloaded" / "ultralytics"))

import infer
from lab_b_helpers import (
    COCO_STOP,
    COCO_TL,
    CLS_HOUSING,
    COLORS,
    LAMP_COLORS,
    Scored,
    best_conf_from_scored,
    boxes_from_semantic,
    color_from_yolo_lamps,
    color_masks_rgb,
    color_metrics_tp,
    confusion_table,
    detection_metrics,
    filter_coco_tl,
    find_yolo_ft_run,
    ft_pipeline_color_df,
    ft_run_meta_for_weights,
    ft_sign_detection_metrics,
    hybrid_color_df,
    light_color_a,
    light_color_b,
    load_scored_cache,
    match,
    measure_fps,
    preds_from_scored,
    recall_by_color_gt,
    recall_by_height,
    save_scored_cache,
    stop_sign_table,
    train_color_classifier,
    yolo_ft_lights,
    yolo_infer_scored,
)

PLOT_COLORS = {"red": "red", "yellow": "gold", "green": "lime", "unknown": "lightgray"}


@dataclass
class Ctx:
    root: Path
    raw: Path
    out_dir: Path
    preds_dir: Path
    yolo_dl: Path
    finetuned: Path
    splits: dict[str, list[str]]
    val_stems: list[str]
    test_stems: list[str]
    train_stems: list[str]
    gt_light_boxes: dict
    truth_lights: dict
    truth_signs: dict
    rng: np.random.Generator
    state: dict = field(default_factory=dict)


def project_root() -> Path:
    p = Path.cwd()
    if (p / "src").is_dir():
        return p
    if (p.parent / "src").is_dir():
        return p.parent
    return _ROOT


def read_objects(label_path, stem: str):
    data = json.loads(label_path[stem].read_text())
    light_boxes, light_colors, sign_boxes = [], [], []
    for obj in data["frames"][0].get("objects", []):
        box = obj.get("box2d")
        if not box or box["x2"] <= box["x1"] or box["y2"] <= box["y1"]:
            continue
        b = [float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])]
        cat = obj.get("category", "")
        if cat == "traffic light":
            light_boxes.append(b)
            c = obj.get("attributes", {}).get("trafficLightColor", "none")
            light_colors.append(c if c in LAMP_COLORS else "unknown")
        elif cat == "traffic sign":
            sign_boxes.append(b)
    return (
        np.asarray(light_boxes, dtype=float).reshape(-1, 4),
        light_colors,
        np.asarray(sign_boxes, dtype=float).reshape(-1, 4),
    )


def build_ctx() -> Ctx:
    root = project_root()
    raw = Path("/workspace/data/raw") if Path("/workspace/data/raw").is_dir() else (root.parent / "data").resolve()
    img_root, lbl_root = raw / "images" / "10k", raw / "labels" / "100k"
    image_names = {p.stem: p for p in img_root.glob("*/*.jpg")}
    label_names = {p.stem: p for p in lbl_root.glob("*/*.json")}
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for stem in sorted(image_names):
        if stem not in label_names:
            continue
        img_split = image_names[stem].parent.name
        lbl_split = label_names[stem].parent.name
        splits["test" if img_split == "test" else lbl_split].append(stem)

    def read_bgr(stem):
        return cv2.imdecode(np.frombuffer(image_names[stem].read_bytes(), np.uint8), cv2.IMREAD_COLOR)

    def read_rgb(stem):
        return cv2.cvtColor(read_bgr(stem), cv2.COLOR_BGR2RGB)

    truth_lights = {s: read_objects(label_names, s)[:2] for split in splits.values() for s in split}
    truth_signs = {s: read_objects(label_names, s)[2] for split in splits.values() for s in split}
    gt_light_boxes = {s: truth_lights[s][0] for s in truth_lights}

    out = root / "model_evaluations" / "lab_b"
    preds = out / "preds"
    preds.mkdir(parents=True, exist_ok=True)

    ctx = Ctx(
        root=root,
        raw=raw,
        out_dir=out,
        preds_dir=preds,
        yolo_dl=root / "saved_models" / "pretrained" / "downloaded" / "ultralytics",
        finetuned=root / "saved_models" / "finetuned",
        splits=splits,
        val_stems=splits["val"],
        test_stems=splits["test"],
        train_stems=splits["train"],
        gt_light_boxes=gt_light_boxes,
        truth_lights=truth_lights,
        truth_signs=truth_signs,
        rng=np.random.default_rng(42),
    )
    ctx.state["read_bgr"] = read_bgr
    ctx.state["read_rgb"] = read_rgb
    ctx.state["image_names"] = image_names
    return ctx


def cache_or_infer(ctx: Ctx, tag: str, stems: list[str], weights: Path, imgsz: int, classes=None) -> Scored:
    path = ctx.preds_dir / f"{tag}_{len(stems)}_{imgsz}.npz"
    cached = load_scored_cache(path)
    if cached is not None and set(cached) >= set(stems):
        return {s: cached[s] for s in stems}
    scored = yolo_infer_scored(stems, weights, ctx.state["read_bgr"], imgsz=imgsz, conf=0.01, classes=classes)
    save_scored_cache(path, scored)
    return scored


def task1_coco(ctx: Ctx):
    mseg = ctx.yolo_dl / "yolo11m-seg.pt"
    val_sc = cache_or_infer(ctx, "coco_mseg_val", ctx.val_stems, mseg, 1280, classes=[COCO_TL])
    test_sc = cache_or_infer(ctx, "coco_mseg_test", ctx.test_stems, mseg, 1280, classes=[COCO_TL])
    tl_val = filter_coco_tl(val_sc)
    imgsz_rows = []
    for imgsz in (640, 1280):
        if imgsz == 1280:
            sc = tl_val
        else:
            sc = filter_coco_tl(cache_or_infer(ctx, f"coco_mseg_val", ctx.val_stems, mseg, imgsz, classes=[COCO_TL]))
        m = detection_metrics(preds_from_scored(sc, 0.05), ctx.gt_light_boxes, ctx.val_stems)
        imgsz_rows.append({"imgsz": imgsz, **m})
    imgsz_df = pd.DataFrame(imgsz_rows)
    best_imgsz = int(imgsz_df.loc[imgsz_df["f1"].idxmax(), "imgsz"])
    if best_imgsz != 1280:
        val_sc = cache_or_infer(ctx, "coco_mseg_val", ctx.val_stems, mseg, best_imgsz, classes=[COCO_TL])
        test_sc = cache_or_infer(ctx, "coco_mseg_test", ctx.test_stems, mseg, best_imgsz, classes=[COCO_TL])
        tl_val = filter_coco_tl(val_sc)
    best_conf = best_conf_from_scored(tl_val, ctx.gt_light_boxes, ctx.val_stems)
    tl_test = filter_coco_tl(test_sc)
    test_preds = preds_from_scored(tl_test, best_conf)
    test_m = detection_metrics(test_preds, ctx.gt_light_boxes, ctx.test_stems)
    read_bgr = ctx.state["read_bgr"]
    from ultralytics import YOLO

    model = YOLO(str(mseg))

    def yolo_one(stem, conf, classes=None):
        kw = dict(conf=conf, imgsz=best_imgsz, verbose=False, device=0)
        if classes:
            kw["classes"] = classes
        r = model.predict(read_bgr(stem), **kw)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)

    fps = measure_fps(lambda s: yolo_one(s, best_conf, [COCO_TL]), ctx.test_stems)
    ctx.state["yolo_model"] = model
    test_m["fps"] = fps
    test_m["conf"] = best_conf
    test_m["imgsz"] = best_imgsz
    ctx.state["coco"] = dict(
        best_imgsz=best_imgsz,
        best_conf=best_conf,
        tl_val=tl_val,
        tl_test=tl_test,
        test_preds=test_preds,
        test_m=test_m,
        yolo_one=yolo_one,
    )
    display(pd.DataFrame([test_m]).round(4))
    rec_color = recall_by_color_gt(test_sc, ctx.truth_lights, ctx.test_stems, best_conf)
    rec_h = recall_by_height(test_sc, ctx.truth_lights, ctx.test_stems, best_conf)
    display(rec_color.round(3))
    display(rec_h.round(3))
    ctx.state["rec_color"] = rec_color
    ctx.state["rec_height"] = rec_h
    return test_m


def task1_gallery_and_stop(ctx: Ctx):
    c = ctx.state["coco"]
    yolo_one = c["yolo_one"]
    model = ctx.state.get("yolo_model")
    best_conf, tl_test = c["best_conf"], c["tl_test"]
    stop_val = stop_sign_table(ctx.val_stems, lambda s, conf: yolo_one(s, conf, [COCO_STOP]), ctx.truth_signs)
    stop_test = stop_sign_table(ctx.test_stems, lambda s, conf: yolo_one(s, conf, [COCO_STOP]), ctx.truth_signs)
    stop_val["split"], stop_test["split"] = "val", "test"
    stop_df = pd.concat([stop_val, stop_test], ignore_index=True)
    display(stop_df.round(4))
    ctx.state["stop_df"] = stop_df

    # Galeria: kilka TP/FP/FN
    examples = {"TP": [], "FP": [], "FN": []}
    for stem in ctx.test_stems:
        b, sc, _ = tl_test[stem]
        m = sc >= best_conf
        pred, confs = b[m], sc[m]
        gt, _ = ctx.truth_lights[stem]
        pairs = match(pred, gt)
        mp, mg = {i for i, _ in pairs}, {j for _, j in pairs}
        for pi, gi in pairs:
            if len(examples["TP"]) < 6:
                examples["TP"].append((stem, pred[pi], confs[pi]))
        for pi in range(len(pred)):
            if pi not in mp and len(examples["FP"]) < 6:
                examples["FP"].append((stem, pred[pi], confs[pi]))
        for gi in range(len(gt)):
            if gi not in mg and len(examples["FN"]) < 6:
                examples["FN"].append((stem, gt[gi], 0.0))
        if all(len(examples[k]) >= 6 for k in examples):
            break
    ctx.state["gallery"] = examples

    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    for row, kind in enumerate(("TP", "FP", "FN")):
        for col, ex in enumerate(examples[kind][:6]):
            stem, box, score = ex
            ax = axes[row, col]
            ax.imshow(ctx.state["read_rgb"](stem))
            x1, y1, x2, y2 = box
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="cyan", lw=2))
            ax.set_title(f"{kind} {score:.2f}" if kind != "FN" else "FN", fontsize=8)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(ctx.out_dir / "gallery_tp_fp_fn.png", dpi=120)
    plt.show()
    if model is not None:
        del model
        ctx.state.pop("yolo_model", None)
        torch.cuda.empty_cache()


def task2_colors(ctx: Ctx):
    read_rgb = ctx.state["read_rgb"]
    test_preds = ctx.state["coco"]["test_preds"]

    def predict_a(img, m, b):
        return light_color_a(m, b, img.shape)

    val_grid = []
    best_b = (0.0, 0.02, 150, 0.35)
    for mf in (0.01, 0.02, 0.05, 0.10):
        for vmin in (120, 150, 180):
            for pw in (0.0, 0.25, 0.35, 0.5):
                accs = []
                for stem in ctx.val_stems:
                    img = read_rgb(stem)
                    masks = color_masks_rgb(img)
                    for box, true_c in zip(*ctx.truth_lights[stem]):
                        p = light_color_b(masks, img, box, min_fraction=mf, v_min=vmin, pos_w=pw)
                        accs.append(p == true_c)
                acc = float(np.mean(accs))
                val_grid.append({"mf": mf, "vmin": vmin, "pw": pw, "acc": acc})
                if acc > best_b[0]:
                    best_b = (acc, mf, vmin, pw)
    BEST_B = {"min_fraction": best_b[1], "v_min": best_b[2], "pos_w": best_b[3]}

    def predict_b(img, m, b):
        return light_color_b(m, img, b, **BEST_B)

    predict_c, c_meta = train_color_classifier(
        ctx.train_stems, ctx.truth_lights, read_rgb, ctx.val_stems, ctx.rng, v_min=BEST_B["v_min"]
    )

    rows = {}
    for name, fn in (("A", predict_a), ("B", predict_b), ("C", predict_c)):
        hyb = hybrid_color_df(ctx.test_stems, test_preds, ctx.truth_lights, read_rgb, fn)
        tp = hyb[hyb.kind == "TP"]
        rows[name] = {**color_metrics_tp(tp), "n_tp": len(tp)}
        oracle = []
        for stem in ctx.test_stems:
            img = read_rgb(stem)
            masks = color_masks_rgb(img)
            for box, tc in zip(*ctx.truth_lights[stem]):
                oracle.append(fn(img, masks, box) == tc)
        rows[name]["oracle_acc"] = float(np.mean(oracle))
        ctx.state[f"hyb_{name}"] = hyb
        ctx.state[f"conf_{name}"] = confusion_table(tp)
        per = {}
        for col in LAMP_COLORS + ["unknown"]:
            sub = tp[tp.true == col]
            if len(sub) == 0:
                continue
            per[col] = (sub.true == sub.pred).mean()
        rows[name]["per_color_acc"] = per
    ctx.state["BEST_B"] = BEST_B
    ctx.state["C_meta"] = c_meta
    ctx.state["color_rows"] = rows
    display(pd.DataFrame(rows).T.round(3))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, name in zip(axes, ("A", "B", "C")):
        cm = ctx.state[f"conf_{name}"]
        im = ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(len(COLORS)))
        ax.set_yticks(range(len(COLORS)))
        ax.set_xticklabels(COLORS, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(COLORS, fontsize=8)
        ax.set_title(f"Hybrid {name}")
    plt.tight_layout()
    plt.savefig(ctx.out_dir / "color_confusion_ABC.png", dpi=120)
    plt.show()


def task_fps_classic_lab_a(ctx: Ctx) -> None:
    from lab_a_classic_tl import ClassicLabAPipeline

    read_rgb = ctx.state["read_rgb"]
    pipe = ClassicLabAPipeline.load_or_train(
        ctx.train_stems,
        ctx.val_stems,
        read_rgb,
        ctx.truth_lights,
    )
    fps = measure_fps(lambda s: pipe.run_stem(s, read_rgb), ctx.test_stems)
    ctx.state["fps_classic_pipeline"] = {
        "full": fps,
        "threshold": pipe.threshold,
        "protocol": "measure_fps: warmup 5 + 200 klatek test (detekcja Lab A + HSV)",
    }
    ctx.state["classic_lab_a_pipe"] = pipe


def task2_fps_hybrid(ctx: Ctx):
    c = ctx.state["coco"]
    read_bgr = ctx.state["read_bgr"]
    model = ctx.state["yolo_model"]
    conf, imgsz = c["best_conf"], c["best_imgsz"]
    predict_b = lambda img, m, b: light_color_b(m, img, b, **ctx.state["BEST_B"])

    def yolo_tl_bgr(bgr: np.ndarray):
        return model.predict(bgr, conf=conf, imgsz=imgsz, verbose=False, device=0, classes=[COCO_TL])[0]

    def yolo_only(stem):
        yolo_tl_bgr(read_bgr(stem))

    def full_b(stem):
        bgr = read_bgr(stem)
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = yolo_tl_bgr(bgr)
        if r.boxes is None or len(r.boxes) == 0:
            return
        xyxy = r.boxes.xyxy.cpu().numpy()
        masks = color_masks_rgb(img)
        for box in xyxy:
            predict_b(img, masks, box)

    fps_yolo = measure_fps(yolo_only, ctx.test_stems)
    fps_hyb = measure_fps(full_b, ctx.test_stems)
    ctx.state["fps_hybrid"] = {
        "yolo_only": fps_yolo,
        "yolo_plus_B": fps_hyb,
        "protocol": "measure_fps: warmup 5 + 200 klatek test (YOLO + kolor B)",
    }
    display(pd.DataFrame([ctx.state["fps_hybrid"]]).round(2))


def task_finetune_10k_eval(ctx: Ctx) -> None:
    ft_w = find_yolo_ft_run(ctx.finetuned)
    if ft_w is None:
        log = ctx.out_dir / "finetune_10k_summary.json"
        if log.is_file():
            ctx.state["finetune_10k"] = json.loads(log.read_text())
        return

    meta = ft_run_meta_for_weights(ft_w)
    imgsz = int(meta.get("model_hparams", {}).get("imgsz", 1024))
    tag_val = f"yolo_ft10k_val_{len(ctx.val_stems)}_{imgsz}"
    tag_test = f"yolo_ft10k_test_{len(ctx.test_stems)}_{imgsz}"
    val_sc = cache_or_infer(ctx, tag_val, ctx.val_stems, ft_w, imgsz, classes=None)
    bc_h = best_conf_from_scored(val_sc, ctx.gt_light_boxes, ctx.val_stems, cls_id=CLS_HOUSING)
    test_sc = cache_or_infer(ctx, tag_test, ctx.test_stems, ft_w, imgsz, classes=None)

    color_df = ft_pipeline_color_df(ctx.test_stems, test_sc, ctx.truth_lights, bc_h)
    color_df.to_csv(ctx.out_dir / "finetune_10k_results.csv", index=False)

    light_preds = yolo_ft_lights(test_sc, bc_h)
    det_lights = detection_metrics(light_preds, ctx.gt_light_boxes, ctx.test_stems)
    det_signs = ft_sign_detection_metrics(ctx.test_stems, test_sc, ctx.truth_signs, bc_h)

    tp = color_df[color_df.kind == "TP"]
    color_acc_tp = float((tp.true == tp.pred).mean()) if len(tp) else float("nan")
    e2e_ok = int((tp.true == tp.pred).sum())
    n_gt = sum(len(ctx.truth_lights[s][0]) for s in ctx.test_stems)

    from ultralytics import YOLO

    ft_model = YOLO(str(ft_w))
    read_bgr = ctx.state["read_bgr"]

    def _yolo_ft_one(stem: str) -> None:
        ft_model.predict(read_bgr(stem), conf=bc_h, imgsz=imgsz, verbose=False, device=0)[0]

    def _yolo_ft_full(stem: str) -> None:
        r = ft_model.predict(read_bgr(stem), conf=bc_h, imgsz=imgsz, verbose=False, device=0)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return
        b = r.boxes.xyxy.cpu().numpy()
        sc = r.boxes.conf.cpu().numpy()
        cl = r.boxes.cls.cpu().numpy().astype(int)
        scored = {stem: (b, sc, cl)}
        m = (sc >= bc_h) & (cl == CLS_HOUSING)
        for box in b[m]:
            color_from_yolo_lamps(scored, stem, box, min_conf=0.25)

    fps_yolo = measure_fps(_yolo_ft_one, ctx.test_stems)
    fps_det = measure_fps(_yolo_ft_full, ctx.test_stems)

    per_color = {}
    for col in LAMP_COLORS + ["unknown"]:
        sub = tp[tp.true == col]
        if len(sub):
            per_color[col] = float((sub.true == sub.pred).mean())

    payload = {
        "weights": str(ft_w),
        "data_subset": meta.get("data_subset"),
        "imgsz": imgsz,
        "conf_housing": bc_h,
        "test_images": len(ctx.test_stems),
        "n_gt_lights": n_gt,
        "detection_lights": det_lights,
        "detection_signs": det_signs,
        "color_acc_on_tp": color_acc_tp,
        "e2e_correct_on_gt": e2e_ok,
        "e2e_accuracy_on_gt": e2e_ok / max(n_gt, 1),
        "per_color_acc_tp": per_color,
        "fps_yolo_only": fps_yolo,
        "fps_det": fps_det,
        "fps_pipeline": fps_det,
    }
    (ctx.out_dir / "finetune_10k_summary.json").write_text(json.dumps(payload, indent=2, default=float) + "\n")
    ctx.state["finetune_10k"] = payload
    display(pd.DataFrame([{"lights_f1": det_lights["f1"], "signs_f1": det_signs["f1"], "e2e_acc": payload["e2e_accuracy_on_gt"], "fps": fps_det}]).round(4))


def seg_run_dir(ctx: Ctx, arch: str, session: str) -> Path | None:
    base = ctx.finetuned / arch
    if not base.is_dir():
        return None
    for p in base.iterdir():
        if session in p.name and (p / "run_meta.json").is_file():
            meta = json.loads((p / "run_meta.json").read_text())
            if meta.get("max_train_images", 1) == 0:
                return p
    return None


def task_compare(ctx: Ctx):
    read_bgr = ctx.state["read_bgr"]
    read_rgb = ctx.state["read_rgb"]
    predict_b = lambda img, m, b: light_color_b(m, img, b, **ctx.state["BEST_B"])
    rows = []

    def add_row(name, det, fps_det, color_acc=np.nan, fps_hybrid=np.nan):
        rows.append(
            dict(
                model=name,
                precision=det["precision"],
                recall=det["recall"],
                f1=det["f1"],
                color_acc_tp=color_acc,
                fps_det=fps_det,
                fps_hybrid=fps_hybrid,
            )
        )

    cm = ctx.state["coco"]["test_m"]
    tp_b = ctx.state["hyb_B"][ctx.state["hyb_B"].kind == "TP"]
    add_row(
        "YOLO11m-seg COCO",
        cm,
        cm["fps"],
        (tp_b.true == tp_b.pred).mean(),
        ctx.state["fps_hybrid"]["yolo_plus_B"],
    )
    add_row("Lab A (ref)", {"precision": 0.095, "recall": 0.133, "f1": 0.111}, np.nan, 0.705, np.nan)

    det_weights = [
        ("YOLO11n", "yolo11n.pt"),
        ("YOLO11s", "yolo11s.pt"),
        ("YOLO11m", "yolo11m.pt"),
        ("YOLO11l", "yolo11l.pt"),
        ("YOLO11x", "yolo11x.pt"),
    ]
    for name, wfile in det_weights:
        w = ctx.yolo_dl / wfile
        if not w.is_file():
            w = Path(__file__).resolve().parent / wfile
        if not w.is_file():
            from ultralytics import YOLO
            YOLO(wfile)
            w = Path(__file__).resolve().parent / wfile
        if not w.is_file():
            continue
        val_sc = cache_or_infer(ctx, name.lower(), ctx.val_stems, w, 1280, classes=[COCO_TL])
        tl_val = filter_coco_tl(val_sc)
        bc = best_conf_from_scored(tl_val, ctx.gt_light_boxes, ctx.val_stems)
        test_sc = cache_or_infer(ctx, f"{name.lower()}_test", ctx.test_stems, w, 1280, classes=[COCO_TL])
        preds = preds_from_scored(filter_coco_tl(test_sc), bc)
        det = detection_metrics(preds, ctx.gt_light_boxes, ctx.test_stems)
        add_row(name, det, np.nan)

    for label, arch, sess in (
        ("SegFormer-B2 FULL", "segformer_b2", "8204858826"),
        ("Mask2Former FULL", "mask2former_swin_t", "8204850579"),
    ):
        run_dir = seg_run_dir(ctx, arch, sess)
        if run_dir is None:
            continue
        tag = label.replace(" ", "_").lower()
        cache_path = ctx.preds_dir / f"{tag}_test_boxes.npz"
        if cache_path.is_file():
            z = np.load(cache_path, allow_pickle=True)
            pred_by_stem = {str(z["stems"][i]): z["boxes"][i] for i in range(len(z["stems"]))}
        else:
            adapter, model = infer.load_run_model(run_dir)
            pred_by_stem = {}
            min_area = 16
            for stem in ctx.test_stems:
                pred = infer.predict_image(adapter, model, read_bgr(stem))
                boxes, _cols = boxes_from_semantic(pred.semantic, min_area=min_area)
                pred_by_stem[stem] = boxes
            np.savez_compressed(
                cache_path,
                stems=ctx.test_stems,
                boxes=np.array([pred_by_stem[s] for s in ctx.test_stems], dtype=object),
            )
            del model
            torch.cuda.empty_cache()
        det = detection_metrics(pred_by_stem, ctx.gt_light_boxes, ctx.test_stems)
        add_row(label, det, np.nan)

    ft_w = find_yolo_ft_run(ctx.finetuned)
    if ft_w is not None:
        val_sc = cache_or_infer(ctx, "yolo_ft_val", ctx.val_stems, ft_w, 1024, classes=None)
        bc = best_conf_from_scored(val_sc, ctx.gt_light_boxes, ctx.val_stems, cls_id=1)
        test_sc = cache_or_infer(ctx, "yolo_ft_test", ctx.test_stems, ft_w, 1024, classes=None)
        preds = yolo_ft_lights(test_sc, bc)
        det = detection_metrics(preds, ctx.gt_light_boxes, ctx.test_stems)
        add_row("YOLO11m-seg FT", det, np.nan)

    cmp_df = pd.DataFrame(rows).round(4)
    cmp_df.to_csv(ctx.out_dir / "comparison_test.csv", index=False)
    display(cmp_df)

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = cmp_df.dropna(subset=["fps_det", "f1"])
    ax.scatter(plot_df["fps_det"], plot_df["f1"])
    for _, r in plot_df.iterrows():
        ax.annotate(r["model"], (r["fps_det"], r["f1"]), fontsize=7)
    ax.set_xlabel("fps (detektor)")
    ax.set_ylabel("F1 światła")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ctx.out_dir / "f1_vs_fps.png", dpi=120)
    plt.show()
    ctx.state["comparison"] = cmp_df


def save_summary(ctx: Ctx):
    stop = ctx.state.get("stop_df")
    payload = {
        "test_tl_metrics": ctx.state["coco"]["test_m"],
        "stop_by_split": stop.to_dict(orient="records") if stop is not None else [],
        "color_B_params": ctx.state["BEST_B"],
        "color_C_meta": ctx.state["C_meta"],
        "color_metrics": ctx.state["color_rows"],
        "fps_hybrid": ctx.state["fps_hybrid"],
        "labA_reference": {"detection_f1": 0.111, "color_acc_on_tp": 0.705},
        "recall_by_color_test": ctx.state["rec_color"].round(4).to_dict(),
        "finetune_10k": ctx.state.get("finetune_10k"),
        "fps_classic_pipeline": ctx.state.get("fps_classic_pipeline"),
    }
    (ctx.out_dir / "task1_2_summary.json").write_text(json.dumps(payload, indent=2, default=float))
    if "comparison" in ctx.state:
        ctx.state["comparison"].to_csv(ctx.out_dir / "comparison_test.csv", index=False)
    return payload


def run_all():
    ctx = build_ctx()
    task1_coco(ctx)
    task1_gallery_and_stop(ctx)
    task2_colors(ctx)
    task_fps_classic_lab_a(ctx)
    task2_fps_hybrid(ctx)
    task_finetune_10k_eval(ctx)
    task_compare(ctx)
    summary = save_summary(ctx)
    return ctx, summary


if __name__ == "__main__":
    run_all()