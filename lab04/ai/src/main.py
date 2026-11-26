"""Maski -> fine-tuning -> (opcjonalnie od zera) -> ewaluacja.

Uruchomienie: ./normal_process_start.sh  |  pełny run w tle: ./background_process_start.sh
"""

from __future__ import annotations

import subprocess
import time
from datetime import datetime

import finetune
import train
from _utils_.run_paths import resolve_evaluation_dir
from finetune_presets import FINETUNE_ALL
from pipeline import compare_group, ensure_masks, finalize, init_session, train_and_eval
from training_presets import SCRATCH_ALL

PHASE_BY_KIND = {
    "finetuned": "finetuned",
    "from_scratch": "pretrained/from_scratch",
}


def _build_queue() -> list[tuple[str, str, dict]]:
    queue = [("finetuned", PHASE_BY_KIND["finetuned"], p) for p in FINETUNE_ALL]
    # queue += [("from_scratch", PHASE_BY_KIND["from_scratch"], p) for p in SCRATCH_ALL]
    return queue


def _validate_queue(queue: list[tuple[str, str, dict]]) -> None:
    seen: set[tuple[str, str, str]] = set()
    for _kind, phase, preset in queue:
        group = preset.get("run_group")
        if not group:
            continue
        key = (group, phase, preset["architecture"])
        if key in seen:
            raise SystemExit(f"Duplikat w run_group={group!r}: {phase}/{preset['architecture']}")
        seen.add(key)


def main(session_started_at: datetime | None = None) -> str:
    """Sesja: TensorBoard + banner GPU (wzór lab03)."""
    return init_session(session_started_at)


if __name__ == "__main__":
    when = datetime.now()
    t0 = time.monotonic()
    tensorboard_dir = main()
    subprocess.run(["clear"], check=False)

    queue = _build_queue()
    _validate_queue(queue)
    if not queue:
        raise SystemExit("Brak aktywnych presetów")

    active_presets = [p for _, _, p in queue]
    ensure_masks(active_presets)
    eval_root = resolve_evaluation_dir("main", when)

    total = len(queue)
    outcomes: list[tuple[str, object]] = []
    stats = {"started": 0, "skipped": 0, "failed": 0}

    for index, (kind, phase, preset) in enumerate(queue, start=1):
        outcome = train_and_eval(
            tensorboard_dir,
            kind=kind,
            phase=phase,
            preset=preset,
            run_fn=finetune.main if kind == "finetuned" else train.main,
            eval_root=eval_root,
            index=index,
            total=total,
        )
        outcomes.append((kind, outcome))
        if outcome.failed:
            stats["failed"] += 1
        elif outcome.training_skipped:
            stats["skipped"] += 1
        else:
            stats["started"] += 1

    by_kind: dict[str, list] = {}
    for kind, outcome in outcomes:
        by_kind.setdefault(kind, []).append(outcome)

    for kind, items in by_kind.items():
        group_names = {o.run_group for o in items if o.run_group}
        non_group = [o for o in items if not o.run_group]
        if len(non_group) >= 2:
            compare_group(eval_root, kind, non_group)
        for group in sorted(group_names):
            subset = [o for o in items if o.run_group == group]
            if len(subset) >= 2:
                compare_group(eval_root, kind, subset, run_group=group)

    finalize(eval_root, started_at=t0, groups=by_kind, queue_stats=stats)