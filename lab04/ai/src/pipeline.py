"""Orkiestracja: maski, trening, ewaluacja, porównanie — szczegóły poza main.py."""

from __future__ import annotations

import json
import os
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import subprocess

from _utils_.log_print import log_print, reset_log_timer, tensorboard_run_dir
from _utils_.mem_info import log_memory
from _utils_.run_paths import (
    FINISHED_MARKER,
    find_finished_run,
    group_evaluation_root,
    project_root,
    resolve_evaluation_dir,
)
from data.prepare import prepare_masks
from infer import compare_models, evaluate_run
from metrics.plot_training import plot_training_run
from metrics.plot_training_compare import main as plot_training_compare

EVAL_KEYS = ("eval_val_images", "eval_test_images", "render_images")
TRAIN_META_KEYS = (
    "run_tag",
    "run_group",
    "max_train_images",
    "max_val_images",
    "epochs",
    "time_budget_min",
    "batch_size",
    "baseline_batch_size",
    "baseline_learning_rate",
    "lr_scaling",
    "learning_rate_max",
    "lightning_devices",
    "num_workers",
    "precision",
    "model_hparams",
    "data_subset",
)
PREPARE_WORKERS = 8
COMPARE_EXAMPLES = 6
PROGRESS_PREFIX = "PROGRESS LOG - "


def log_progress(msg: str) -> None:
    log_print(f"{PROGRESS_PREFIX}{msg}")


@dataclass
class RunOutcome:
    architecture: str
    run_dir: Path
    reports: dict[str, dict]
    run_group: str | None = None
    training_skipped: bool = False
    eval_skipped: bool = False
    failed: bool = False


def init_session(when: datetime | None = None) -> str:
    """TensorBoard root + banner GPU (jak lab03 main)."""
    reset_log_timer()
    when = when or datetime.now()
    log_memory("start sesji")
    tb = tensorboard_run_dir(
        os.environ.get("TENSORBOARD_LOGDIR", str(project_root() / "runs")),
        when,
    )
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        names = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if names:
            log_print(f"GPU: {len(names)}x {names}")
        else:
            log_print("UWAGA: nvidia-smi bez GPU — trening może iść na CPU")
    except (FileNotFoundError, subprocess.CalledProcessError):
        log_print("UWAGA: brak nvidia-smi / CUDA — trening na CPU")
    log_print(f"TensorBoard logi: {tb}")
    log_memory("po bannerze GPU")
    return tb


def _mask_limits(presets: list[dict]) -> dict[str, int]:
    def need(*keys: str) -> int:
        vals = [int(p[k]) for p in presets for k in keys]
        return 0 if any(v == 0 for v in vals) else max(vals)

    return {
        "train": need("max_train_images"),
        "val": need("max_val_images", "eval_val_images"),
        "test": need("eval_test_images"),
    }


def ensure_masks(presets: list[dict]) -> None:
    limits = _mask_limits(presets)
    log_print(f"Maski: limity per split {limits} (0 = cały split)")
    stems_by_split = None
    subset_names = {p.get("data_subset") for p in presets if p.get("data_subset")}
    if len(subset_names) == 1:
        name = subset_names.pop()
        from data.lab_a_split import load_splits

        stems_by_split = load_splits(name)
        log_print(f"data_subset={name}: train={len(stems_by_split['train'])} val={len(stems_by_split['val'])} test={len(stems_by_split['test'])}")
    log_memory("przed maskami")
    agg = prepare_masks(limits, workers=PREPARE_WORKERS, stems_by_split=stems_by_split)
    log_memory("po maskach")
    log_print(f"Maski gotowe: nowe={agg['processed']} istniejące={agg['skipped']}")


def _warn_job_mismatch(run_dir: Path, preset: dict) -> None:
    job_path = run_dir / "job.json"
    if not job_path.is_file():
        return
    job = json.loads(job_path.read_text(encoding="utf-8"))
    for key in TRAIN_META_KEYS:
        if key not in preset:
            continue
        if job.get(key) != preset[key]:
            log_print(
                f"UWAGA: job.json {key}={job.get(key)!r} != preset {preset[key]!r} ({run_dir.name})"
            )


def _eval_cfg_matches(eval_out: Path, run_dir: Path, eval_cfg: dict) -> bool:
    src_path = eval_out / "eval_source.json"
    if not src_path.is_file():
        return False
    src = json.loads(src_path.read_text(encoding="utf-8"))
    if src.get("run_dir") != str(run_dir):
        return False
    return all(src.get(k) == eval_cfg.get(k) for k in EVAL_KEYS)


def _load_cached_reports(eval_out: Path) -> dict[str, dict]:
    return {
        "val": json.loads((eval_out / "metrics_val.json").read_text(encoding="utf-8")),
        "test": json.loads((eval_out / "metrics_test.json").read_text(encoding="utf-8")),
    }


def _mark_eval_done(eval_out: Path, run_dir: Path, eval_cfg: dict) -> None:
    eval_out.mkdir(parents=True, exist_ok=True)
    (eval_out / "eval_source.json").write_text(
        json.dumps({"run_dir": str(run_dir), **eval_cfg}, indent=2) + "\n"
    )
    (eval_out / FINISHED_MARKER).touch()


def train_and_eval(
    tensorboard_dir: str,
    *,
    kind: str,
    phase: str,
    preset: dict,
    run_fn: Callable[..., Path],
    eval_root: Path,
    index: int,
    total: int,
) -> RunOutcome:
    preset = dict(preset)
    eval_cfg = {k: preset.pop(k) for k in EVAL_KEYS}
    arch = preset["architecture"]
    run_tag = preset["run_tag"]
    run_group = preset.get("run_group")
    label = f"{kind}/{arch} ({run_tag})"
    group_txt = f" group={run_group}" if run_group else ""

    run_dir: Path | None = None
    training_skipped = False

    if run_group:
        existing = find_finished_run(phase, arch, run_tag, run_group)
        if existing is not None:
            _warn_job_mismatch(existing, preset)
            run_dir = existing
            training_skipped = True
            log_progress(f"[{index}/{total}] SKIPPED: {label}{group_txt} -> {run_dir}")
        else:
            log_progress(f"[{index}/{total}] STARTED: {label}{group_txt}")
    else:
        log_progress(f"[{index}/{total}] STARTED: {label}")

    try:
        if run_dir is None:
            log_memory(f"przed treningiem {arch}")
            run_dir = run_fn(tensorboard_dir=tensorboard_dir, **preset)
            log_memory(f"po treningu {arch}", run_dir=run_dir)
            plot_training_run(run_dir)
            log_progress(f"[{index}/{total}] FINISHED: {label} -> {run_dir}")
        else:
            plot_training_run(run_dir)

        if run_group:
            eval_out = group_evaluation_root(run_group) / kind / arch
        else:
            eval_out = eval_root / kind / arch

        eval_skipped = False
        if (
            run_group
            and (eval_out / FINISHED_MARKER).is_file()
            and _eval_cfg_matches(eval_out, run_dir, eval_cfg)
        ):
            reports = _load_cached_reports(eval_out)
            eval_skipped = True
            log_progress(f"[{index}/{total}] eval SKIPPED: {label} -> {eval_out}")
        else:
            if run_group and (eval_out / FINISHED_MARKER).is_file():
                (eval_out / FINISHED_MARKER).unlink(missing_ok=True)
            log_memory(f"przed ewaluacją {arch}")
            reports = {
                split: evaluate_run(
                    run_dir,
                    split=split,
                    max_images=eval_cfg[f"eval_{split}_images"],
                    render_images=eval_cfg["render_images"],
                    out_dir=eval_out,
                )
                for split in ("val", "test")
            }
            if run_group:
                _mark_eval_done(eval_out, run_dir, eval_cfg)
            log_memory(f"po ewaluacji {arch}")

        for split, r in reports.items():
            log_print(
                f"{label} {split}: mIoU={r['mIoU']:.4f} mIoU_fg={r['mIoU_fg']:.4f} "
                f"F1={r['det_f1']:.4f} ({r['n_images']} obr., {r['img_per_s']:.1f} img/s)"
            )
        return RunOutcome(
            architecture=arch,
            run_dir=run_dir,
            reports=reports,
            run_group=run_group,
            training_skipped=training_skipped,
            eval_skipped=eval_skipped,
        )
    except Exception:
        log_progress(f"[{index}/{total}] FAILED: {label}")
        log_print(f"BŁĄD {label}:\n{traceback.format_exc()}")
        return RunOutcome(architecture=arch, run_dir=Path(), reports={}, run_group=run_group, failed=True)


def compare_group(
    eval_root: Path,
    kind: str,
    outcomes: list[RunOutcome],
    *,
    run_group: str | None = None,
) -> None:
    ok = [o for o in outcomes if not o.failed]
    if len(ok) < 2:
        return
    entries = [(o.architecture, o.run_dir) for o in ok]
    if run_group:
        compare_base = group_evaluation_root(run_group) / kind / "compare"
    else:
        compare_base = eval_root / kind / "compare"
    for split in ("val", "test"):
        compare_models(
            entries,
            [o.reports[split] for o in ok],
            split=split,
            n_examples=COMPARE_EXAMPLES,
            out_dir=compare_base,
        )
    plot_training_compare([o.run_dir for o in ok], compare_base / "training_mIoU_fg.png")


def finalize(
    eval_root: Path,
    *,
    started_at: float,
    groups: dict[str, list[RunOutcome]],
    queue_stats: dict[str, int] | None = None,
) -> None:
    failed = [f"{g}/{o.architecture}" for g, items in groups.items() for o in items if o.failed]
    summary = {
        "elapsed_min": round((time.monotonic() - started_at) / 60.0, 2),
        "failed": failed,
        "queue": queue_stats or {},
        "runs": {
            g: [
                {
                    "architecture": o.architecture,
                    "run_dir": str(o.run_dir),
                    "run_group": o.run_group,
                    "training_skipped": o.training_skipped,
                    "eval_skipped": o.eval_skipped,
                }
                for o in items
                if not o.failed
            ]
            for g, items in groups.items()
        },
    }
    (eval_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    stats = queue_stats or {}
    log_progress(
        f"Kolejka: started={stats.get('started', 0)} skipped={stats.get('skipped', 0)} "
        f"failed={stats.get('failed', 0)}"
    )
    log_print(f"Koniec: {summary['elapsed_min']} min, błędy: {failed or 'brak'} -> {eval_root}")
    if failed:
        raise SystemExit(1)