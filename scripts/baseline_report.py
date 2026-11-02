#!/usr/bin/env python3
"""
Действие поломок на фоне собственных ошибок агента.

ЗАЧЕМ
-----
Агент проваливает задачи и без всяких поломок: неверно понимает условие,
ошибается в расчёте. Если такой фон — 8%, то мутация с долей отказов 10%
не делает ничего: её «отказы» — обычные ошибки агента, случившиеся
во время прогона с поломкой. Разметка их поломке приписывает (метка
«тихий отказ» ставится, если мутация сработала и задача провалена),
поэтому без фона доли отказов в таблице нельзя читать.

Фон измеряется ОТРИЦАТЕЛЬНЫМ КОНТРОЛЕМ: чистые прогоны тех же задач
той же моделью, несколько повторов (каталоги control_*/rep*).

КАК СЧИТАЕТСЯ
-------------
За один проход сборщика каждая чистая задача прогоняется ровно один раз:
проваленная откладывается до следующего запуска, а не повторяется сразу.
Поэтому в каждом повторе — по одной попытке на задачу: успех оставляет
протокол, провал — +1 в clean_attempts.json. Доля провалов среди попыток —
оценка вероятности, что агент провалит задачу сам.

Сравнение идёт только по задачам корпуса: задача, которую агент
не решает вообще, исключена из корпуса и не должна завышать фон.

Мутация считается действующей, если нижняя граница её 95% интервала
Уилсона выше верхней границы интервала фона. Это строгий критерий:
пересекающиеся интервалы не означают отсутствия эффекта, но означают,
что на таком объёме данных он не доказан.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_blocks import wilson  # noqa: E402

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.batch import SERVICE_FILENAMES, load_exclusions  # noqa: E402

FAILURES = {"silent_tool_degradation", "overt_failure"}


def interval(successes: int, total: int) -> str:
    if not total:
        return "—"
    low, high = wilson(successes, total)
    return f"{successes}/{total} {successes / total:>4.0%} [{low:.0%}–{high:.0%}]"


def load_control(reps: list[Path], tasks: set[str]) -> tuple[Counter, Counter]:
    """Провалы и попытки по задачам — только по задачам корпуса."""
    failed, attempts = Counter(), Counter()
    for rep in reps:
        for path in rep.glob("*.json"):
            if path.name in SERVICE_FILENAMES:
                continue
            task = Trace.load(path).task_id
            if task in tasks:
                attempts[task] += 1
        counts_path = rep / "clean_attempts.json"
        if counts_path.exists():
            for task, count in json.loads(counts_path.read_text()).items():
                if task in tasks:
                    failed[task] += count
                    attempts[task] += count
    return failed, attempts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "corpus")
    parser.add_argument("--control", type=Path, nargs="+",
                        default=sorted((ROOT / "data" / "control_gpt").glob("rep*")))
    args = parser.parse_args()

    traces = [Trace.load(p) for p in sorted(args.corpus.glob("*.json"))
              if p.name not in SERVICE_FILENAMES]
    tasks = {t.task_id for t in traces} - set(load_exclusions(args.corpus))

    failed, attempts = load_control(args.control, tasks)
    base_fail, base_total = sum(failed.values()), sum(attempts.values())
    base_low, base_high = wilson(base_fail, base_total)

    print(f"корпус: {args.corpus} · задач: {len(tasks)}")
    print(f"контроль: {len(args.control)} повтора(ов)\n")
    print("ФОН — чистые прогоны провалены агентом самим")
    print(f"  всего: {interval(base_fail, base_total)}")
    for task in sorted(failed):
        print(f"    {task.split('.', 1)[1]:<14}{failed[task]} из {attempts[task]}")

    per_kind: dict[str, Counter] = defaultdict(Counter)
    for t in traces:
        if t.task_id not in tasks or not t.truth.injected or not t.truth.mutation_fired:
            continue
        kind = re.match(r"(\w+)\(", t.truth.injected).group(1)
        per_kind[kind]["n"] += 1
        per_kind[kind]["fail"] += t.truth.label.value in FAILURES

    print("\nДОЛЯ ОТКАЗОВ ПОД ПОЛОМКОЙ против фона")
    print(f"  {'мутация':<14}{'доля отказов':>28}   вывод")
    for kind, c in sorted(per_kind.items(), key=lambda kv: -kv[1]["fail"] / kv[1]["n"]):
        low, high = wilson(c["fail"], c["n"])
        if low > base_high:
            verdict = "выше фона — поломка действует"
        elif high < base_low:
            verdict = "НИЖЕ фона — странно, проверить"
        else:
            verdict = "неотличимо от фона на этом объёме"
        print(f"  {kind:<14}{interval(c['fail'], c['n']):>28}   {verdict}")
    print(f"\n  фон для сравнения: [{base_low:.0%}–{base_high:.0%}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
