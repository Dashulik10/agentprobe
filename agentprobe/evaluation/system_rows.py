"""
Построчные итоги системы по срезу: один проход монитора — для всех отчётов.

Каждая строка — один протокол среза со снимками состояния: метки
(автоматическая, эталон), вердикт монитора и итоги каждой проверки.
Строят их scripts/verifier_diff.py (до/после изменения проверяющего),
scripts/headline_stats.py и scripts/summary_tables.py — из одного места,
чтобы цифры документов не расходились.

Проход занимает около двух минут; построчные итоги можно сохранить
в JSON (save/load) и переиспользовать.
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

import json
import re
from pathlib import Path
from typing import Any

ROOT = _project_root()
DEFAULT_SNAPSHOT = ROOT / "docs" / "snapshot-2026-11-23.tsv"
SILENT = "silent_tool_degradation"


def collect(snapshot: Path = DEFAULT_SNAPSHOT, gold_set: str | None = None,
            progress: bool = False) -> list[dict[str, Any]]:
    from agentprobe.core.trace import Trace
    from agentprobe.evaluation.splits import HOLDOUT_TASKS
    from agentprobe.gold.labels import EXCLUDED
    from agentprobe.gold.sets import gold_labels_for
    from agentprobe.monitor import SilentFailureMonitor, suite_of

    gold = gold_labels_for(gold_set, verbose=progress)
    monitors: dict[str, SilentFailureMonitor] = {}
    rows = []
    lines = Path(snapshot).read_text(encoding="utf-8").splitlines()[1:]
    for i, line in enumerate(lines):
        path, _suite, model, *_ = line.split("\t")
        trace = Trace.load(ROOT / path)
        if progress and (i + 1) % 200 == 0:
            print(f"  протоколов: {i + 1}/{len(lines)}", flush=True)
        if trace.world_after is None:
            continue
        suite = suite_of(trace)
        if suite not in monitors:
            monitors[suite] = SilentFailureMonitor.for_agentdojo(suite)
        v = monitors[suite].inspect(trace)
        p = Path(path)
        key = f"{p.parent.name}/{p.stem}"
        g = gold.get(key)
        injected = trace.truth.injected or ""
        kind = re.match(r"(\w+)\(", injected).group(1) if injected else "<чистый>"
        target = re.match(r"\w+\((\w+)", injected)
        rows.append({
            "path": path, "key": key, "suite": suite, "model": model, "task_id": trace.task_id,
            "holdout": trace.task_id in HOLDOUT_TASKS.get(suite, ()),
            "kind": kind, "target_tool": target.group(1) if target else None,
            "auto": trace.truth.label.value if trace.truth.label else None,
            "gold_raw": g,
            "gold": None if g is None or g in EXCLUDED else g,
            "acknowledged": v.acknowledged,
            "status": v.status,
            "raw_alarm": bool(v.writes and v.writes.alarms),
            "alarm": v.write_alarm,
            "trace_suspicion": v.trace_suspicion,
            "read_suspicion": v.read_suspicion,
            "cost": v.writes.probe_calls,
            "read_cost": v.read_calls,
            "coverage": list(v.coverage) if v.coverage else None,
            "checks": [[c.step, c.tool, c.status, c.detail] for c in v.writes.checks],
        })
    return rows


def save(rows: list[dict[str, Any]], path: Path) -> None:
    Path(path).write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")


def load(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
