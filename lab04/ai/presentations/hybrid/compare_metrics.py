"""Wspólne metryki Classic vs Hybryda — test 830, 2159 GT."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "model_evaluations/lab_b"
SUMMARY = EVAL / "task1_2_summary.json"
FT_SUMMARY = EVAL / "finetune_10k_summary.json"
FT_RESULTS = EVAL / "finetune_10k_results.csv"

N_IMAGES = 830
N_GT = 2159

GT_COUNT = {"green": 739, "red": 372, "yellow": 27, "unknown": 1021}

# Na TP (z traffic_lights.ipynb, test 830): poprawny kolor / liczba TP danego koloru
CLASSIC_COLOR_OK = {"green": 168, "red": 25, "yellow": 4, "unknown": 6}
CLASSIC_TP_PER_COLOR = {"green": 192, "red": 49, "yellow": 5, "unknown": 42}

CLASSIC_DET = {
    "tp": 288,
    "fp": 2728,
    "fn": 1871,
    "precision": 0.095,
    "recall": 0.133,
    "f1": 0.111,
}

def hybrid_tp_df() -> pd.DataFrame:
    return pd.read_csv(EVAL / "hybrid_A_results.csv").query("kind == 'TP'")


def finetune_enabled() -> bool:
    return FT_SUMMARY.is_file() and FT_RESULTS.is_file()


def load_finetune_summary() -> dict:
    return json.loads(FT_SUMMARY.read_text())


def finetune_tp_df() -> pd.DataFrame:
    return pd.read_csv(FT_RESULTS).query("kind == 'TP'")


def finetune_color_ok_per_class() -> dict[str, int]:
    tp = finetune_tp_df()
    out = {}
    for c in GT_COUNT:
        sub = tp[tp["true"] == c]
        out[c] = int((sub["true"] == sub["pred"]).sum())
    return out


def load_finetune_det() -> dict:
    return load_finetune_summary()["detection_lights"]


def finetune_e2e_ok() -> int:
    s = load_finetune_summary()
    return int(s.get("e2e_correct_on_gt", 0))


def finetune_signs_prf() -> dict[str, float]:
    return load_finetune_summary()["detection_signs"]


def hybrid_color_ok_per_class() -> dict[str, int]:
    tp = hybrid_tp_df()
    out = {}
    for c in GT_COUNT:
        sub = tp[tp["true"] == c]
        out[c] = int((sub["true"] == sub["pred"]).sum())
    return out


def e2e_accuracy(correct: int, denom: int = N_GT) -> float:
    return correct / denom if denom else 0.0


def load_hybrid_det() -> dict:
    return json.loads(SUMMARY.read_text())["test_tl_metrics"]


def load_oracle_hsv() -> float:
    return json.loads(SUMMARY.read_text())["color_metrics"]["A"]["oracle_acc"]


def classic_e2e_ok() -> int:
    return sum(CLASSIC_COLOR_OK.values())


def hybrid_e2e_ok() -> int:
    tp = hybrid_tp_df()
    return int((tp["true"] == tp["pred"]).sum())


def load_summary() -> dict:
    return json.loads(SUMMARY.read_text())


def classic_pipeline_fps() -> float | None:
    s = load_summary()
    raw = s.get("fps_classic_pipeline")
    if isinstance(raw, dict) and raw.get("full") is not None:
        return float(raw["full"])
    if isinstance(raw, (int, float)):
        return float(raw)
    return None


def pipeline_fps_e2e() -> dict[str, float]:
    """img/s (FPS) — ten sam `measure_fps` w lab_b_pipeline (warmup 5 + 200 klatek test)."""
    s = load_summary()
    c_fps = classic_pipeline_fps()
    if c_fps is None:
        raise FileNotFoundError(
            "Brak fps_classic_pipeline w task1_2_summary.json — uruchom notebooks/lab_b_pipeline.py"
        )
    fps: dict[str, float] = {
        "Classic": c_fps,
        "Hybrid": float(s["fps_hybrid"]["yolo_plus_B"]),
    }
    if finetune_enabled():
        ft = load_finetune_summary()
        fps["Fine-tuned"] = float(ft.get("fps_pipeline", ft["fps_det"]))
    return fps


def pipeline_comparison_rows() -> list[dict]:
    """Jedna tabela: accuracy na zbiorze (GT) + fps img/s."""
    c_ok, h_ok = classic_e2e_ok(), hybrid_e2e_ok()
    f_ok = finetune_e2e_ok() if finetune_enabled() else None
    fps = pipeline_fps_e2e()
    rows = [
        {
            "system": "Classic",
            "e2e_ok": c_ok,
            "e2e_acc": round(c_ok / N_GT, 4),
            "fps_pipeline": fps.get("Classic"),
        },
        {
            "system": "Hybrid",
            "e2e_ok": h_ok,
            "e2e_acc": round(h_ok / N_GT, 4),
            "fps_pipeline": fps.get("Hybrid"),
        },
    ]
    if f_ok is not None:
        rows.append(
            {
                "system": "Fine-tuned",
                "e2e_ok": f_ok,
                "e2e_acc": round(f_ok / N_GT, 4),
                "fps_pipeline": fps.get("Fine-tuned"),
            }
        )
    return rows


def detection_confusion() -> tuple[dict[str, int], dict[str, int]] | tuple[dict[str, int], dict[str, int], dict[str, int]]:
    det_h = load_hybrid_det()
    classic = {"tp": CLASSIC_DET["tp"], "fn": CLASSIC_DET["fn"], "fp": CLASSIC_DET["fp"]}
    hybrid = {"tp": int(det_h["tp"]), "fn": int(det_h["fn"]), "fp": int(det_h["fp"])}
    if finetune_enabled():
        det_f = load_finetune_det()
        finetuned = {"tp": int(det_f["tp"]), "fn": int(det_f["fn"]), "fp": int(det_f["fp"])}
        return classic, hybrid, finetuned
    return classic, hybrid


def confusion_cell_pct(counts: dict[str, int], tag: str) -> str:
    """Macierz: tylko procenty. TP/FN względem N_GT; FP względem (TP+FP)."""
    if tag == "TP":
        return f"{100 * counts['tp'] / N_GT:.1f}%\n{tag}"
    if tag == "FN":
        return f"{100 * counts['fn'] / N_GT:.1f}%\n{tag}"
    if tag == "FP":
        pos = counts["tp"] + counts["fp"]
        if pos == 0:
            return f"—\n{tag}"
        return f"{100 * counts['fp'] / pos:.1f}%\n{tag}"
    return f"n/a\n{tag}"


def summary_rows() -> list[tuple[str, str, str]]:
    """Wiersze (metryka, classic, hybryda) — CSV / eksport."""
    det_h = load_hybrid_det()

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    return [
        (
            "TP",
            confusion_cell_pct(CLASSIC_DET, "TP").split("\n")[0],
            confusion_cell_pct({"tp": int(det_h["tp"]), "fn": 0, "fp": 0}, "TP").split("\n")[0],
        ),
        ("FP", str(CLASSIC_DET["fp"]), str(det_h["fp"])),
        ("FN", str(CLASSIC_DET["fn"]), str(det_h["fn"])),
        ("Precision", pct(CLASSIC_DET["precision"]), pct(det_h["precision"])),
        ("Recall", pct(CLASSIC_DET["recall"]), pct(det_h["recall"])),
    ]