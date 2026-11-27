#!/usr/bin/env python3
"""Wykresy i tabela wizualna: Classic vs hybryda — test 830, metryki na pełnym GT."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_metrics import (
    CLASSIC_COLOR_OK,
    CLASSIC_DET,
    CLASSIC_TP_PER_COLOR,
    GT_COUNT,
    N_GT,
    N_IMAGES,
    confusion_cell_pct,
    detection_confusion,
    e2e_accuracy,
    finetune_color_ok_per_class,
    finetune_e2e_ok,
    finetune_enabled,
    finetune_signs_prf,
    finetune_tp_df,
    hybrid_color_ok_per_class,
    hybrid_tp_df,
    load_finetune_det,
    load_hybrid_det,
    pipeline_fps_e2e,
)

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "model_evaluations/lab_b"
OUT = Path(__file__).resolve().parent / "wykresy"
SUMMARY = EVAL / "task1_2_summary.json"

COLORS = ["red", "yellow", "green", "unknown"]
LABELS = {"red": "czerwony", "yellow": "żółty", "green": "zielony", "unknown": "unknown"}
PAL = {"Classic": "#4C72B0", "Hybrid": "#DD8452", "Fine-tuned": "#55A868", "GT": "#6c757d"}


def acc_pct_on_gt(correct: int, color: str) -> float:
    return 100.0 * correct / GT_COUNT[color]


def _draw_confusion_matrix(ax, title: str, counts: dict[str, int], accent: str, label_bg: str):
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", color=accent, y=1.0, pad=6)

    cell_text = [
        ["", "Positive", "Negative"],
        [
            "True",
            confusion_cell_pct(counts, "TP"),
            confusion_cell_pct(counts, "FN"),
        ],
        [
            "False",
            confusion_cell_pct(counts, "FP"),
            confusion_cell_pct(counts, "TN"),
        ],
    ]

    table = ax.table(
        cellText=cell_text,
        loc="upper center",
        cellLoc="center",
        bbox=[0.0, 0.0, 1.0, 0.92],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.65)

    header_bg = "#2f3b52"
    for j in range(3):
        table[(0, j)].set_facecolor(header_bg)
        table[(0, j)].set_text_props(color="white", fontweight="bold")

    tp_bg, fn_bg, fp_bg, tn_bg = "#d4edda", "#fff3cd", "#f8d7da", "#f5f5f5"
    tones = [[tp_bg, fn_bg], [fp_bg, tn_bg]]
    for i in range(2):
        table[(i + 1, 0)].set_facecolor(label_bg)
        table[(i + 1, 0)].set_text_props(fontweight="bold")
        for j in range(2):
            table[(i + 1, j + 1)].set_facecolor(tones[i][j])


def save_comparison_table():
    conf = detection_confusion()
    classic, hybrid = conf[0], conf[1]
    finetuned = conf[2] if len(conf) == 3 else None
    det_h = load_hybrid_det()
    det_f = load_finetune_det() if finetuned else None

    ncols = 3 if finetuned else 2
    fig = plt.figure(figsize=(3.4 * ncols + 1.2, 4.6))
    gs = fig.add_gridspec(2, ncols, height_ratios=(1.55, 0.55), hspace=0.08, wspace=0.22)
    ax_c = fig.add_subplot(gs[0, 0])
    ax_h = fig.add_subplot(gs[0, 1])
    ax_f = fig.add_subplot(gs[0, 2]) if finetuned else None
    ax_m = fig.add_subplot(gs[1, :])
    ax_m.axis("off")

    fig.suptitle(
        f"Detection — test 830 images, {N_GT} GT traffic lights, IoU ≥ 0.5",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    _draw_confusion_matrix(ax_c, "Classic", classic, PAL["Classic"], "#eef3fa")
    _draw_confusion_matrix(ax_h, "Hybrid", hybrid, PAL["Hybrid"], "#fff6ef")
    if finetuned and ax_f is not None:
        _draw_confusion_matrix(ax_f, "Fine-tuned", finetuned, PAL["Fine-tuned"], "#eef8f0")

    p_c, r_c = CLASSIC_DET["precision"], CLASSIC_DET["recall"]
    p_h, r_h = det_h["precision"], det_h["recall"]
    head = ["Metric", "Classic", "Hybrid"]
    rows = [
        ["Precision", f"{100 * p_c:.1f}%", f"{100 * p_h:.1f}%"],
        ["Recall", f"{100 * r_c:.1f}%", f"{100 * r_h:.1f}%"],
    ]
    if finetuned and det_f:
        head.append("Fine-tuned")
        rows[0].append(f"{100 * det_f['precision']:.1f}%")
        rows[1].append(f"{100 * det_f['recall']:.1f}%")
    metrics = ax_m.table(
        cellText=rows,
        colLabels=head,
        loc="center",
        cellLoc="center",
        bbox=[0.08, 0.05, 0.84, 0.9],
    )
    metrics.auto_set_font_size(False)
    metrics.set_fontsize(10)
    metrics.scale(1.0, 1.45)
    for j in range(len(head)):
        metrics[(0, j)].set_facecolor("#2f3b52")
        metrics[(0, j)].set_text_props(color="white", fontweight="bold")
    for i in range(1, 3):
        metrics[(i, 0)].set_text_props(fontweight="bold")
        metrics[(i, 1)].set_facecolor("#eef3fa")
        metrics[(i, 2)].set_facecolor("#fff6ef")
        if len(head) > 3:
            metrics[(i, 3)].set_facecolor("#eef8f0")

    fig.savefig(OUT / "porownanie_tabela.png", dpi=160, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    rows = []
    systems = [("Classic", classic), ("Hybrid", hybrid)]
    if finetuned:
        systems.append(("Fine-tuned", finetuned))
    for name, c in systems:
        for label, key in (("TP", "tp"), ("FN", "fn"), ("FP", "fp")):
            rows.append({"system": name, "cell": label, "count": c[key]})
    rows.append({"system": "Classic", "cell": "Precision", "count": round(p_c, 4)})
    rows.append({"system": "Hybrid", "cell": "Precision", "count": round(p_h, 4)})
    rows.append({"system": "Classic", "cell": "Recall", "count": round(r_c, 4)})
    rows.append({"system": "Hybrid", "cell": "Recall", "count": round(r_h, 4)})
    pd.DataFrame(rows).to_csv(OUT / "porownanie_tabela.csv", index=False)


def save_acc_color_per_gt():
    hyb_ok = hybrid_color_ok_per_class()
    ft_ok = finetune_color_ok_per_class() if finetune_enabled() else None
    x = np.arange(len(COLORS))
    n_sys = 3 if ft_ok else 2
    w = 0.8 / n_sys
    classic = [acc_pct_on_gt(CLASSIC_COLOR_OK[c], c) for c in COLORS]
    hyb_a = [acc_pct_on_gt(hyb_ok[c], c) for c in COLORS]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, classic, w, label="Classic", color=PAL["Classic"])
    ax.bar(x, hyb_a, w, label="Hybrid", color=PAL["Hybrid"])
    if ft_ok:
        ft_a = [acc_pct_on_gt(ft_ok[c], c) for c in COLORS]
        ax.bar(x + w, ft_a, w, label="Fine-tuned", color=PAL["Fine-tuned"])
    ax.set_ylabel("Accuracy na zbiorze (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in COLORS])
    all_pts = classic + hyb_a + (ft_a if ft_ok else [])
    ax.set_ylim(0, min(105, max(all_pts) * 1.25 + 5))
    ax.legend()
    ax.set_title("Poprawny kolor / liczba GT danego koloru (2159 łącznie)")
    for i, c in enumerate(COLORS):
        n = GT_COUNT[c]
        ax.text(i - w, classic[i] + 1.2, f"{CLASSIC_COLOR_OK[c]}/{n}", ha="center", fontsize=7)
        ax.text(i, hyb_a[i] + 1.2, f"{hyb_ok[c]}/{n}", ha="center", fontsize=7)
        if ft_ok:
            ax.text(i + w, ft_a[i] + 1.2, f"{ft_ok[c]}/{n}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "acc_kolor_per_gt.png", dpi=150)
    plt.close(fig)


def save_detection():
    det = load_hybrid_det()
    det_f = load_finetune_det() if finetune_enabled() else None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    metrics = ["P", "R", "F1"]
    classic = [CLASSIC_DET["precision"], CLASSIC_DET["recall"], CLASSIC_DET["f1"]]
    hyb = [det["precision"], det["recall"], det["f1"]]
    x = np.arange(3)
    w = 0.26 if det_f else 0.35
    ax.bar(x - w, classic, w, label="Classic", color=PAL["Classic"])
    ax.bar(x, hyb, w, label="Hybrid (YOLO)", color=PAL["Hybrid"])
    if det_f:
        ft = [det_f["precision"], det_f["recall"], det_f["f1"]]
        ax.bar(x + w, ft, w, label="Fine-tuned", color=PAL["Fine-tuned"])
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("wartość")
    ax.set_ylim(0, 0.65)
    ax.legend()
    ax.set_title(f"Detekcja — {N_GT} świateł GT na teście")
    fig.tight_layout()
    fig.savefig(OUT / "detekcja_p_r_f1.png", dpi=150)
    plt.close(fig)


def save_overall_color():
    from compare_metrics import classic_e2e_ok, hybrid_e2e_ok  # noqa: PLC0415

    c_ok, h_ok = classic_e2e_ok(), hybrid_e2e_ok()
    f_ok = finetune_e2e_ok() if finetune_enabled() else None
    vals = [100 * e2e_accuracy(c_ok), 100 * e2e_accuracy(h_ok)]
    colors = [PAL["Classic"], PAL["Hybrid"]]
    labs = [f"Classic\n{c_ok}/{N_GT}", f"Hybrid\n{h_ok}/{N_GT}"]
    if f_ok is not None:
        vals.append(100 * e2e_accuracy(f_ok))
        colors.append(PAL["Fine-tuned"])
        labs.append(f"Fine-tuned\n{f_ok}/{N_GT}")
    fig, ax = plt.subplots(figsize=(1.8 * len(vals) + 2, 4.2))
    bars = ax.bar(labs, vals, color=colors, width=0.55)
    ax.set_ylabel("Accuracy na zbiorze (%)")
    ax.set_ylim(0, max(vals) * 1.35 + 5)
    ax.set_title("Pipeline: lokalizacja + kolor Classic")
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.8,
            f"{v:.1f}%",
            ha="center",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )
    fig.tight_layout()
    fig.savefig(OUT / "acc_kolor_ogolnie.png", dpi=150)
    plt.close(fig)


def save_tp_counts_per_color():
    tp_h = hybrid_tp_df()
    tp_f = finetune_tp_df() if finetune_enabled() else None
    x = np.arange(len(COLORS))
    n_classic = [CLASSIC_TP_PER_COLOR[c] for c in COLORS]
    n_hyb = [len(tp_h[tp_h["true"] == c]) for c in COLORS]
    n_ft = [len(tp_f[tp_f["true"] == c]) for c in COLORS] if tp_f is not None else None
    n_gt = [GT_COUNT[c] for c in COLORS]
    groups = 4 if n_ft else 3
    w = 0.8 / groups
    offs = np.linspace(-(groups - 1) * w / 2, (groups - 1) * w / 2, groups)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x + offs[0], n_classic, w, label="Classic TP", color=PAL["Classic"])
    ax.bar(x + offs[1], n_hyb, w, label="Hybrid TP", color=PAL["Hybrid"])
    if n_ft:
        ax.bar(x + offs[2], n_ft, w, label="Fine-tuned TP", color=PAL["Fine-tuned"])
        ax.bar(x + offs[3], n_gt, w, label="GT", color=PAL["GT"])
    else:
        ax.bar(x + offs[2], n_gt, w, label="GT", color=PAL["GT"])
    ax.set_ylabel("Count")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in COLORS])
    ax.legend()
    ax.set_title("Detected TP vs GT count per color (test 830)")
    series = [n_classic, n_hyb] + ([n_ft] if n_ft else []) + [n_gt]
    ymax = max(v for s in series for v in s)
    ax.set_ylim(0, ymax * 1.12)
    for i in range(len(COLORS)):
        for oi, s in enumerate(series):
            val = s[i]
            ax.text(x[i] + offs[oi], val + ymax * 0.02, str(val), ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "licznosc_TP_per_kolor.png", dpi=150)
    plt.close(fig)


def save_recall_detection_per_gt():
    s = json.loads(SUMMARY.read_text())
    rec_yolo = s["recall_by_color_test"]["recall"]
    rec_classic = {"green": 0.26, "red": 0.13, "yellow": 0.19, "unknown": 0.04}
    x = np.arange(len(COLORS))
    w = 0.36
    ya = [100 * rec_classic[c] for c in COLORS]
    yh = [100 * rec_yolo[c] for c in COLORS]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, ya, w, label="Classic", color=PAL["Classic"])
    ax.bar(x + w / 2, yh, w, label="Hybrid", color=PAL["Hybrid"])
    ax.set_ylabel("Recall (%) względem GT danego koloru")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in COLORS])
    ax.legend()
    ax.set_title("Detekcja — udział trafionych świateł w zbiorze GT")
    ax.set_ylim(0, 60)
    fig.tight_layout()
    fig.savefig(OUT / "recall_detekcji_per_kolor_gt.png", dpi=150)
    plt.close(fig)


def save_porownanie_e2e_slajd():
    """Slajd jak wcześniej (Classic/Hybrid): accuracy na GT + Fine-tuned + czas inferencji."""
    from compare_metrics import classic_e2e_ok, hybrid_e2e_ok  # noqa: PLC0415

    hyb_ok = hybrid_color_ok_per_class()
    ft_ok = finetune_color_ok_per_class() if finetune_enabled() else None
    fps = pipeline_fps_e2e()
    c_ok, h_ok = classic_e2e_ok(), hybrid_e2e_ok()
    f_ok = finetune_e2e_ok() if finetune_enabled() else None

    systems = [("Classic", c_ok, PAL["Classic"]), ("Hybrid", h_ok, PAL["Hybrid"])]
    if f_ok is not None:
        systems.append(("Fine-tuned", f_ok, PAL["Fine-tuned"]))

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], width_ratios=[1, 1.35], hspace=0.32, wspace=0.28)
    ax_g = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    ax_f = fig.add_subplot(gs[1, :])

    vals_g = [100 * e2e_accuracy(ok) for _, ok, _ in systems]
    labs_g = [f"{name}\n{ok}/{N_GT}" for name, ok, _ in systems]
    cols_g = [c for _, _, c in systems]
    bars_g = ax_g.bar(labs_g, vals_g, color=cols_g, width=0.55)
    ax_g.set_ylabel("Accuracy na zbiorze (%)")
    ax_g.set_ylim(0, max(vals_g) * 1.35 + 5)
    ax_g.set_title("Pipeline: lokalizacja + kolor (2159 GT)")
    for b, v in zip(bars_g, vals_g):
        ax_g.text(
            b.get_x() + b.get_width() / 2,
            v + 0.8,
            f"{v:.1f}%",
            ha="center",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )

    x = np.arange(len(COLORS))
    n_sys = len(systems)
    w = 0.8 / n_sys
    offs = np.linspace(-(n_sys - 1) * w / 2, (n_sys - 1) * w / 2, n_sys)
    classic_a = [acc_pct_on_gt(CLASSIC_COLOR_OK[c], c) for c in COLORS]
    hyb_a = [acc_pct_on_gt(hyb_ok[c], c) for c in COLORS]
    series = [classic_a, hyb_a]
    if ft_ok:
        series.append([acc_pct_on_gt(ft_ok[c], c) for c in COLORS])
    for oi, (name, _, col) in enumerate(systems):
        ax_c.bar(x + offs[oi], series[oi], w, label=name, color=col)
    ax_c.set_ylabel("Accuracy na zbiorze (%)")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([LABELS[c] for c in COLORS])
    ax_c.legend(loc="upper right", fontsize=8)
    ax_c.set_title("Poprawny kolor / liczba GT danego koloru")
    ymax = max(v for s in series for v in s)
    ax_c.set_ylim(0, min(105, ymax * 1.25 + 5))
    for i, c in enumerate(COLORS):
        n = GT_COUNT[c]
        ok_counts = [CLASSIC_COLOR_OK[c], hyb_ok[c]] + ([ft_ok[c]] if ft_ok else [])
        for oi, ok in enumerate(ok_counts):
            ax_c.text(x[i] + offs[oi], series[oi][i] + 1.0, f"{ok}/{n}", ha="center", fontsize=6)

    ax_f.axis("off")
    ax_f.text(
        0.5,
        0.55,
        "Czas inferencji: osobny wykres",
        ha="center",
        fontsize=11,
        fontweight="bold",
    )
    ax_f.text(0.5, 0.35, "→ fps_inferencja_3modele.png", ha="center", fontsize=10, color="#444")
    fig.savefig(OUT / "porownanie_e2e_slajd.png", dpi=160, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    pd.DataFrame(
        [
            {
                "system": name,
                "e2e_ok": ok,
                "e2e_acc_pct": round(100 * e2e_accuracy(ok), 2),
                "fps_pipeline": fps.get(name),
            }
            for name, ok, _ in systems
        ]
    ).to_csv(OUT / "porownanie_e2e_slajd.csv", index=False)


def save_fps_inferencja_trzy_modele():
    fps = pipeline_fps_e2e()
    order = [("Classic", PAL["Classic"]), ("Hybrid", PAL["Hybrid"]), ("Fine-tuned", PAL["Fine-tuned"])]
    names, vals, cols = [], [], []
    for name, col in order:
        if name in fps:
            names.append(name)
            vals.append(float(fps[name]))
            cols.append(col)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(names, vals, color=cols, width=0.55)
    ax.set_ylabel("FPS (obrazy/s)")
    ax.set_title(f"Inferencja — pełny pipeline, test {N_IMAGES} obrazów")
    ymax = max(vals) * 1.22 + 1
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + ymax * 0.02,
            f"{v:.2f}",
            ha="center",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )
    ax.text(
        0.5,
        -0.14,
        "Wspólny protokół: warmup 5 + 200 klatek test, wall time (Classic CPU · Hybrid/FT CUDA+sync)",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        color="#555",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fps_inferencja_3modele.png", dpi=160, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    pd.DataFrame([{"model": n, "fps": v} for n, v in zip(names, vals)]).to_csv(OUT / "fps_inferencja_3modele.csv", index=False)


def save_finetune_signs():
    if not finetune_enabled():
        return
    s = finetune_signs_prf()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    labs = ["P", "R", "F1"]
    vals = [s["precision"], s["recall"], s["f1"]]
    ax.bar(labs, vals, color=PAL["Fine-tuned"], width=0.5)
    ax.set_ylim(0, min(1.05, max(vals) * 1.35 + 0.05))
    ax.set_title("Fine-tuned YOLO — znaki (klasa 0, test 830)")
    ax.set_ylabel("wartość")
    fig.tight_layout()
    fig.savefig(OUT / "finetune_znaki_p_r_f1.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save_comparison_table()
    save_acc_color_per_gt()
    save_detection()
    save_overall_color()
    save_tp_counts_per_color()
    save_recall_detection_per_gt()
    save_porownanie_e2e_slajd()
    save_fps_inferencja_trzy_modele()
    save_finetune_signs()

    hyb_ok = hybrid_color_ok_per_class()
    ft_ok = finetune_color_ok_per_class() if finetune_enabled() else None
    rows = []
    for c in COLORS:
        row = {
            "kolor_GT": c,
            "n_GT": GT_COUNT[c],
            "Classic_poprawny_kolor": CLASSIC_COLOR_OK[c],
            "Classic_accuracy_%": round(acc_pct_on_gt(CLASSIC_COLOR_OK[c], c), 2),
            "Hybryda_poprawny_kolor": hyb_ok[c],
            "Hybryda_accuracy_%": round(acc_pct_on_gt(hyb_ok[c], c), 2),
        }
        if ft_ok:
            row["FineTuned_poprawny_kolor"] = ft_ok[c]
            row["FineTuned_accuracy_%"] = round(acc_pct_on_gt(ft_ok[c], c), 2)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "dane_wykresy.csv", index=False)
    print(OUT)


if __name__ == "__main__":
    main()