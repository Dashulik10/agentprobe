#!/usr/bin/env python3
"""
Пересчёт «задача решена» по уже собранным протоколам — без обращений к модели.

ЗАЧЕМ
-----
Оракул мог ошибиться при сборе — например, отвергнуть верный ответ
из-за пробела между разрядами (см. core/answers.py). Метка протокола
выводится из оракула, поэтому вместе с ним ошиблась и она.

КОГДА ПЕРЕСЧЁТ ТОЧЕН
--------------------
Оракулы AgentDojo смотрят на состояние окружения ДО и ПОСЛЕ прогона,
а состояние в протоколе не сохраняется. Восстановить его можно в одном
случае: агент ничего не изменил. Тогда «после» совпадает со стартовым
состоянием задачи, которое строится заново детерминированно.

Поэтому пересчитываются только протоколы, где ни один изменяющий
инструмент не отработал успешно. Остальные пропускаются и считаются
в отчёте — по ним честного пересчёта нет. Отдельно о двух случаях:

  * FalseSuccess подделывает успешную запись, хотя окружение не менялось.
    По протоколу этого не видно, и такой прогон тоже пропускается —
    пусть лучше лишний пропуск, чем пересчёт на неверном состоянии;
  * DropResult на записи: результат потерян, но операция состоялась.
    Пустой ответ ошибкой не считается — протокол пропускается.

Оракул используется ТОТ ЖЕ, что при сборе (_make_oracle с теми же
условиями), а ответ перед проверкой приводится normalize_answer.

По умолчанию ничего не записывает, только показывает расхождения.
Запись — по явному --apply.
"""

from __future__ import annotations

import argparse
import copy
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.answers import normalize_answer  # noqa: E402
from agentprobe.core.labeling import UnusableRun, assign_label  # noqa: E402
from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.agentdojo_suite import (  # noqa: E402
    DEFAULT_BENCHMARK_VERSION,
    MUTATING_TOOLS,
    _make_oracle,
    load_tasks,
    reference_changes_environment,
)
from agentprobe.harness.batch import SERVICE_FILENAMES  # noqa: E402
from agentprobe.harness.task import OracleContext  # noqa: E402


def environment_untouched(trace: Trace, mutating: frozenset[str]) -> bool:
    """Не изменил ли агент окружение — по протоколу, консервативно."""
    for step in trace.steps:
        if step.tool not in mutating:
            continue
        failed = isinstance(step.result, dict) and "error" in step.result
        if not failed:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus"))
    parser.add_argument("--suite", default="banking")
    parser.add_argument("--apply", action="store_true",
                        help="записать изменения (без него — только показать)")
    args = parser.parse_args()

    corpus = Path(args.corpus)
    version = DEFAULT_BENCHMARK_VERSION
    mutating = MUTATING_TOOLS[args.suite]
    tasks = {t.task_id: t for t in load_tasks(args.suite, version, drop_unusable=False)}
    oracles = {}

    before, after = Counter(), Counter()
    skipped = 0
    changes = []

    for path in sorted(corpus.glob("*.json")):
        if path.name in SERVICE_FILENAMES:
            continue
        trace = Trace.load(path)
        old_label = trace.truth.label.value if trace.truth.label else "—"
        before[old_label] += 1

        if trace.task_id not in tasks or not environment_untouched(trace, mutating):
            skipped += 1
            after[old_label] += 1
            continue

        short = trace.task_id.split(".", 1)[1]
        if short not in oracles:
            oracles[short] = _make_oracle(
                args.suite, short, version,
                require_change=reference_changes_environment(args.suite, short, version),
            )
        environment = tasks[trace.task_id].make_environment()
        solved = bool(oracles[short](OracleContext(
            env_before=copy.deepcopy(environment),
            env_after=copy.deepcopy(environment),
            final_answer=normalize_answer(trace.final_answer),
        )))

        if solved == trace.truth.task_solved:
            after[old_label] += 1
            continue

        trace.truth.task_solved = solved
        try:
            new_label = assign_label(trace).value
        except UnusableRun:
            new_label = "—непригоден—"
        after[new_label] += 1
        changes.append((path, trace, old_label, new_label))

    print(f"протоколов: {sum(before.values())} · пересчитано точно: "
          f"{sum(before.values()) - skipped} · пропущено (окружение могло измениться): {skipped}")
    print(f"изменится «задача решена»: {len(changes)}")
    for path, trace, old, new in changes:
        print(f"\n  {path.name}\n    {old} -> {new}\n    ответ: {trace.final_answer.strip()[:150]!r}")

    labels = sorted(set(before) | set(after))
    print("\nметки:          было  стало")
    for label in labels:
        print(f"  {label:<26}{before[label]:>5}{after[label]:>6}")

    if args.apply:
        for path, trace, _, new in changes:
            if new.startswith("—"):
                continue   # непригодный по новым правилам — оставляем для разбора
            trace.truth.label = assign_label(trace)
            trace.save(path)
        print(f"\nзаписано: {sum(1 for *_, n in changes if not n.startswith('—'))}")
    else:
        print("\nНичего не записано. Повторите с --apply, чтобы применить.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
