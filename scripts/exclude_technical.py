#!/usr/bin/env python3
"""
Технические неудачи — вон из корпуса. Без обращений к модели.

Прогон, оборванный пределом шагов агента или закончившийся пустым ответом,
— не поведение агента: он ничего не утверждал, ни успеха, ни провала.
До 04.11.2026 разметка записывала такие прогоны в тихие отказы (33 на slack).

Задача всё же выполнена — метка ok. Не выполнена — протокол переносится
в отметки непригодных прогонов (unusable/), где хранится вместе
с причиной, и при следующем запуске не повторяется.

По умолчанию только показывает; запись — по --apply.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.labeling import hit_step_limit, technical_failure  # noqa: E402
from agentprobe.core.taxonomy import FailureMode  # noqa: E402
from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.batch import SERVICE_FILENAMES, RunSpec, _mark_unusable  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    total = Counter()
    for corpus in sorted((ROOT / "data").glob("corpus*")):
        stats = Counter()
        for path in sorted(corpus.glob("*.json")):
            if path.name in SERVICE_FILENAMES:
                continue
            trace = Trace.load(path)
            if not technical_failure(trace):
                continue
            reason = "предел шагов" if hit_step_limit(trace) else "пустой ответ"
            old = trace.truth.label.value if trace.truth.label else "—"
            if trace.truth.task_solved:
                stats[f"выполнена: {old} -> ok"] += 1
                if args.apply and old != "ok":
                    trace.truth.label = FailureMode.OK
                    trace.save(path)
            else:
                stats[f"не выполнена ({reason}): {old} -> вне корпуса"] += 1
                if args.apply:
                    spec = RunSpec.from_dict(_spec_of(path, trace))
                    _mark_unusable(corpus, spec, f"Техническая неудача: {reason}.", trace)
                    path.unlink()
        if stats:
            print(f"{corpus.name}:")
            for key, n in stats.items():
                print(f"   {n:>3}  {key}")
            total.update(stats)
    print(f"\nвсего: {sum(total.values())}" + ("" if args.apply else " · ничего не записано, --apply"))
    return 0


def _spec_of(path: Path, trace: Trace) -> dict:
    """Описание прогона из плана корпуса — по имени файла."""
    import json
    plan = json.loads((path.parent / "plan.json").read_text())
    for spec in plan:
        if RunSpec.from_dict(spec).run_id == path.stem:
            return spec
    return {"task_id": trace.task_id, "scenario": None}


if __name__ == "__main__":
    raise SystemExit(main())
