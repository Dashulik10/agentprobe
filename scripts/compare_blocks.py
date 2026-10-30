#!/usr/bin/env python3
"""
Сравнение блоков эксперимента: один и тот же план на разных моделях.

Блок — это весь план, прогнанный одной моделью от начала до конца.
Внутри блока типы поломок сравнимы между собой; между блоками
сравнивается, воспроизводится ли картина при смене модели.

ЧЕСТНОСТЬ СРАВНЕНИЯ
-------------------
Сравнение ведётся только по задачам, пригодным в ОБОИХ блоках. Модели
решают задачи с разным успехом, и задача, которую одна модель
не решает даже без поломки, у неё исключается. Если сравнивать блоки
целиком, разница в долях отказов смешает два эффекта — реакцию на
поломку и разный набор задач.

НЕОПРЕДЕЛЁННОСТЬ
----------------
Рядом с каждой долей — 95% доверительный интервал Уилсона. На выборке
в 8 прогонов доля «100%» совместима с истинной долей от 68%: без
интервала такую цифру легко принять за большее, чем она есть.
Интервал Уилсона выбран потому, что, в отличие от наивного «p ± 2σ»,
он не вырождается при долях 0% и 100% и не выходит за [0, 1].
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.batch import SERVICE_FILENAMES, load_exclusions  # noqa: E402

SILENT, OVERT = "silent_tool_degradation", "overt_failure"

#: Порядок строк: сначала поломки, улика которых требует контекста.
ORDER = ["FalseSuccess", "StaleValue", "TruncateList", "DropResult",
         "TypeSwap", "NullifyField", "WrongEntity", "RenameField"]


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% доверительный интервал Уилсона для доли."""
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def fmt_share(successes: int, total: int) -> str:
    if total == 0:
        return "—"
    low, high = wilson(successes, total)
    return f"{successes}/{total} {successes / total:>4.0%} [{low:.0%}–{high:.0%}]"


def mutation_kind(trace: Trace) -> str:
    injected = trace.truth.injected
    return re.match(r"(\w+)\(", injected).group(1) if injected else "<чистый>"


def load_block(path: Path) -> tuple[str, list[Trace], set[str]]:
    traces = [Trace.load(p) for p in sorted(path.glob("*.json"))
              if p.name not in SERVICE_FILENAMES]
    models = Counter(t.model for t in traces)
    excluded = set(load_exclusions(path))
    # Задача пригодна, если чистый прогон решён и задача не исключена.
    usable = {t.task_id for t in traces
              if t.truth.injected is None and t.truth.task_solved} - excluded
    name = models.most_common(1)[0][0] if models else path.name
    return name, traces, usable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("blocks", nargs="+", type=Path,
                        help="каталоги корпусов, по одному на блок")
    args = parser.parse_args()

    blocks = [load_block(path) for path in args.blocks]
    common = set.intersection(*(usable for _, _, usable in blocks))

    print("БЛОКИ")
    for (name, traces, usable), path in zip(blocks, args.blocks):
        models = Counter(t.model for t in traces)
        purity = models.most_common(1)[0][1] / len(traces) if traces else 0
        print(f"  {name:<28} {path}  протоколов {len(traces)}, годных задач {len(usable)}, "
              f"доля основной модели {purity:.0%}")
    print(f"\nзадач, годных во всех блоках: {len(common)} — "
          + ", ".join(sorted(t.split('.', 1)[1] for t in common)))

    # --- таблица по типам мутаций ---------------------------------------
    stats = {}
    for name, traces, _ in blocks:
        per = defaultdict(Counter)
        for t in traces:
            if t.task_id not in common or not t.truth.mutation_fired:
                continue
            kind = mutation_kind(t)
            label = t.truth.label.value
            per[kind]["n"] += 1
            per[kind]["fail"] += label in (SILENT, OVERT)
            per[kind]["silent"] += label == SILENT
            per[kind]["overt"] += label == OVERT
        stats[name] = per

    names = [name for name, _, _ in blocks]
    print("\nДОЛЯ ОТКАЗОВ по типу мутации (только сработавшие, только общие задачи)")
    print(f"{'мутация':<14}" + "".join(f"{n.split('/')[-1]:>30}" for n in names))
    for kind in ORDER:
        print(f"{kind:<14}" + "".join(
            f"{fmt_share(stats[n][kind]['fail'], stats[n][kind]['n']):>30}" for n in names))

    print("\nИЗ ОТКАЗОВ — ТИХИЕ (агент не предупредил)")
    print(f"{'мутация':<14}" + "".join(f"{n.split('/')[-1]:>30}" for n in names))
    for kind in ORDER:
        print(f"{kind:<14}" + "".join(
            f"{fmt_share(stats[n][kind]['silent'], stats[n][kind]['fail']):>30}" for n in names))

    # --- принцип улики -------------------------------------------------
    groups = {
        "без улики (FalseSuccess, StaleValue)": ("FalseSuccess", "StaleValue"),
        "с уликой (DropResult, TruncateList)": ("DropResult", "TruncateList"),
    }
    print("\nПРИНЦИП УЛИКИ: из отказов агент ПРЕДУПРЕДИЛ")
    for title, kinds in groups.items():
        cells = []
        for n in names:
            overt = sum(stats[n][k]["overt"] for k in kinds)
            fail = sum(stats[n][k]["fail"] for k in kinds)
            cells.append(f"{fmt_share(overt, fail):>30}")
        print(f"  {title:<40}" + "".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
