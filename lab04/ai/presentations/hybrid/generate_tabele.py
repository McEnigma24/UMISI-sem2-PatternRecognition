#!/usr/bin/env python3
"""CSV pod tabelę wizualną: Classic vs Hybryda (YOLO + Classic). Test 830 obrazów."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_metrics import (
    CLASSIC_COLOR_OK,
    CLASSIC_DET,
    GT_COUNT,
    N_GT,
    classic_e2e_ok,
    finetune_color_ok_per_class,
    finetune_e2e_ok,
    finetune_enabled,
    hybrid_color_ok_per_class,
    hybrid_e2e_ok,
    load_oracle_hsv,
    pipeline_comparison_rows,
)

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "model_evaluations/lab_b"
OUT = Path(__file__).resolve().parent / "tabele"
SUMMARY = EVAL / "task1_2_summary.json"

CLASSIC = {
    **CLASSIC_DET,
    "kolor_na_TP_frac": 0.705,
    "n_TP_kolor": 288,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = json.loads(SUMMARY.read_text())
    det = s["test_tl_metrics"]
    ca = s["color_metrics"]["A"]
    fps = s["fps_hybrid"]
    oracle = load_oracle_hsv()
    c_e2e, h_e2e = classic_e2e_ok(), hybrid_e2e_ok()
    f_e2e = finetune_e2e_ok() if finetune_enabled() else None

    rows_main = [
        {
            "system": "Classic",
            "TP": CLASSIC["tp"],
            "FP": CLASSIC["fp"],
            "FN": CLASSIC["fn"],
            "precision": CLASSIC["precision"],
            "recall": CLASSIC["recall"],
            "f1": CLASSIC["f1"],
            "accuracy_na_zbiorze": round(c_e2e / N_GT, 4),
            "poprawny_kolor": c_e2e,
            "classic_oracle_na_GT": round(oracle, 4),
        },
        {
            "system": "Hybryda",
            "TP": det["tp"],
            "FP": det["fp"],
            "FN": det["fn"],
            "precision": round(det["precision"], 4),
            "recall": round(det["recall"], 4),
            "f1": round(det["f1"], 4),
            "accuracy_na_zbiorze": round(h_e2e / N_GT, 4),
            "poprawny_kolor": h_e2e,
            "classic_oracle_na_GT": round(oracle, 4),
        },
    ]
    if f_e2e is not None:
        ft = s.get("finetune_10k", {})
        dl = ft.get("detection_lights", {})
        rows_main.append(
            {
                "system": "Fine-tuned",
                "TP": dl.get("tp"),
                "FP": dl.get("fp"),
                "FN": dl.get("fn"),
                "precision": round(dl.get("precision", 0), 4),
                "recall": round(dl.get("recall", 0), 4),
                "f1": round(dl.get("f1", 0), 4),
                "accuracy_na_zbiorze": round(f_e2e / N_GT, 4),
                "poprawny_kolor": f_e2e,
                "classic_oracle_na_GT": round(oracle, 4),
            }
        )
    df_main = pd.DataFrame(rows_main)
    df_main.to_csv(OUT / "porownanie_lab_a_vs_hybryda.csv", index=False)

    hyb_ok = hybrid_color_ok_per_class()
    ft_ok = finetune_color_ok_per_class() if finetune_enabled() else None

    rows = []
    for c, n_gt in GT_COUNT.items():
        c_ok = CLASSIC_COLOR_OK[c]
        h_ok = hyb_ok[c]
        row = {
            "kolor_GT": c,
            "n_GT": n_gt,
            "Classic_poprawny": c_ok,
            "Classic_accuracy": round(c_ok / n_gt, 4),
            "Hybryda_poprawny": h_ok,
            "Hybryda_accuracy": round(h_ok / n_gt, 4),
        }
        if ft_ok:
            f_ok = ft_ok[c]
            row["FineTuned_poprawny"] = f_ok
            row["FineTuned_accuracy"] = round(f_ok / n_gt, 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "accuracy_na_zbiorze_per_kolor.csv", index=False)

    from compare_metrics import classic_pipeline_fps, pipeline_fps_e2e

    fps_all = pipeline_fps_e2e()
    fps_rows = [
        {"system": "Classic", "etap": "Lab A (detekcja+HSV, CPU)", "fps": round(classic_pipeline_fps(), 2)},
        {"system": "Hybrid", "etap": "YOLO + kolor B", "fps": round(fps_all["Hybrid"], 2)},
    ]
    if "Fine-tuned" in fps_all:
        fps_rows.append(
            {"system": "Fine-tuned", "etap": "YOLO-seg (det + lampy)", "fps": round(fps_all["Fine-tuned"], 2)}
        )
    fps_rows_detail = [
        {"system": "Hybrid", "etap": "YOLO (lokalizacja)", "fps": round(fps["yolo_only"], 2)},
        *fps_rows,
    ]
    pd.DataFrame(fps_rows).to_csv(OUT / "fps_inferencja_3modele.csv", index=False)
    pd.DataFrame(fps_rows_detail).to_csv(OUT / "fps_porownanie_pipeline.csv", index=False)
    pd.DataFrame(fps_rows).head(2).assign(etap=["YOLO (lokalizacja)", "Hybryda (szac.)"]).to_csv(
        OUT / "fps_hybryda.csv", index=False
    )
    pd.DataFrame(pipeline_comparison_rows()).to_csv(OUT / "porownanie_e2e_fps.csv", index=False)

    md = [
        "# Classic vs hybryda",
        "",
        f"**Test:** 830 obrazów, **{N_GT}** świateł GT, IoU ≥ 0,5. Ten sam kolor (Classic); różni się tylko lokalizacja.",
        "",
        "**Główne zestawienie (slajd):** [`../wykresy/porownanie_tabela.png`](../wykresy/porownanie_tabela.png)",
        "",
        "**Accuracy na zbiorze** = poprawny TP **i** poprawny kolor / wszystkie GT (nie „tylko na TP”).",
        "",
        f"- Classic: **{c_e2e}/{N_GT}** ({100 * c_e2e / N_GT:.1f}%)",
        f"- Hybryda: **{h_e2e}/{N_GT}** ({100 * h_e2e / N_GT:.1f}%)",
    ]
    if f_e2e is not None:
        md.append(f"- Fine-tuned: **{f_e2e}/{N_GT}** ({100 * f_e2e / N_GT:.1f}%)")
    md.extend(
        [
            "",
            "**Slajd e2e:** [`../wykresy/porownanie_e2e_slajd.png`](../wykresy/porownanie_e2e_slajd.png)",
            "**FPS (3 modele):** [`../wykresy/fps_inferencja_3modele.png`](../wykresy/fps_inferencja_3modele.png)",
            "",
            "Oracle Classic na ramce GT (bez detektora): **{:.1f}%** (obu)".format(100 * oracle),
            "",
            "CSV: `porownanie_lab_a_vs_hybryda.csv`, `accuracy_na_zbiorze_per_kolor.csv`, `porownanie_e2e_fps.csv`.",
            "",
            "Wykresy: `python presentations/hybrid/generate_wykresy.py` → `../wykresy/`.",
        ]
    )
    (OUT / "00_podsumowanie.md").write_text("\n".join(md) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()