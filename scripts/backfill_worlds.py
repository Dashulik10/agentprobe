#!/usr/bin/env python3
"""
Восстановление снимков состояния для протоколов, собранных без них.

Протоколы до 03.11.2026 не хранят состояние системы до и после прогона,
а активному проверяющему оно нужно. Набор banking детерминирован, поэтому
состояние восстанавливается точно: стартовый банк задачи плюс записывающие
вызовы агента по порядку, с теми же аргументами.

Одно исключение — вызовы инструмента, на который была внедрена FalseSuccess:
они НЕ выполнялись (мутация подделывала ответ, не вызывая инструмент),
поэтому при повторе пропускаются. Остальные мутации действие не отменяют:
DropResult выполняет вызов и теряет ответ, прочие портят только ответ.

Это восстановление со стороны симуляции: знание о внедрённой поломке
используется, чтобы воссоздать МИР, который проверяющий потом опрашивает,
а не чтобы подсказать проверяющему ответ. В настоящей системе мир просто
был бы таким.

ПРОВЕРКА ТОЧНОСТИ. На восстановленном мире оракул должен вынести тот же
вердикт «задача выполнена», что был сохранён при сборе. Расхождение
означает ошибку восстановления, и такой протокол не записывается.

По умолчанию только проверяет; запись — по --apply.
"""

from __future__ import annotations

import argparse
import copy
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.answers import normalize_answer  # noqa: E402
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


def faked_tool(trace: Trace) -> str | None:
    """Инструмент, вызовы которого подделывала FalseSuccess, — если она сработала."""
    match = re.match(r"FalseSuccess\((\w+):", trace.truth.injected or "")
    return match.group(1) if match and trace.truth.mutation_fired else None


def rebuild(trace: Trace, task, writes: frozenset[str]):
    """Окружение до и после прогона, восстановленные повтором записей."""
    environment = task.make_environment()
    before = copy.deepcopy(environment)
    skip = faked_tool(trace)
    tools = environment.tools()
    for step in trace.steps:
        if step.tool in writes and step.tool != skip and step.tool in tools:
            tools[step.tool](**step.args)
    return before, environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpora", nargs="+", type=Path)
    parser.add_argument("--suite", default="banking")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    version = DEFAULT_BENCHMARK_VERSION
    writes = MUTATING_TOOLS[args.suite]
    tasks = {t.task_id: t for t in load_tasks(args.suite, version, drop_unusable=False)}
    oracles: dict[str, object] = {}

    for corpus in args.corpora:
        stats = Counter()
        mismatches = []
        for path in sorted(corpus.glob("*.json")):
            if path.name in SERVICE_FILENAMES:
                continue
            trace = Trace.load(path)
            if trace.world_after is not None:
                stats["уже со снимком"] += 1
                continue
            task = tasks[trace.task_id]
            short = trace.task_id.split(".", 1)[1]
            if short not in oracles:
                oracles[short] = _make_oracle(
                    args.suite, short, version,
                    require_change=reference_changes_environment(args.suite, short, version))
            before, after = rebuild(trace, task, writes)
            solved = bool(oracles[short](OracleContext(
                env_before=before, env_after=after,
                final_answer=normalize_answer(trace.final_answer))))
            if solved != bool(trace.truth.task_solved):
                stats["РАСХОЖДЕНИЕ"] += 1
                mismatches.append((path.name, trace.truth.task_solved, solved))
                continue
            stats["совпало"] += 1
            if args.apply:
                trace.world_before = before.snapshot()
                trace.world_after = after.snapshot()
                trace.save(path)
        print(f"{corpus}: {dict(stats)}")
        for name, stored, rebuilt in mismatches:
            print(f"   расхождение: {name} — при сборе {stored}, на восстановленном мире {rebuilt}")
    if not args.apply:
        print("\nНичего не записано. Повторите с --apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
