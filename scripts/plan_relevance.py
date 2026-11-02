#!/usr/bin/env python3
"""
План эксперимента «порча нужной записи».

ВОПРОС
------
В блоках A и B пять мутаций внутри списков (NullifyField, RenameField,
TypeSwap, StaleValue, WrongEntity) дали долю отказов, неотличимую
от фона, и ни одного тихого отказа. Два объяснения:

    агент замечает видимую порчу и справляется с ней;
    порча попадала в первую запись списка, а она задаче часто не нужна.

От того, какое верно, зависит главный вывод работы. Этот план портит
запись, которую использует эталонное решение (ScenarioGenerator,
target_items="used"), — на тех же задачах, той же моделью.

СОСТАВ
------
Только мутации внутри списков; по одной каждого вида на задачу
(послойная выборка, то же зерно). Чистых прогонов нет: фон уже измерен
отрицательным контролем. Задачи, где эталон только агрегирует записи
(итог в ответе, слагаемых не видно), в план не попадают — нужную
запись там не определить.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.harness.agentdojo_suite import (  # noqa: E402
    GroundTruthAgent,
    load_tasks,
    mutating_tools,
)
from agentprobe.harness.batch import RunSpec, save_plan  # noqa: E402
from agentprobe.harness.runner import run_task  # noqa: E402
from agentprobe.injector.scenarios import ScenarioGenerator, sample_scenarios  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="banking")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "corpus_relevant")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    generator = ScenarioGenerator(mutating_tools=mutating_tools(args.suite), target_items="used")
    plan: list[RunSpec] = []
    for task in load_tasks(args.suite):
        short = task.task_id.split(".", 1)[1]
        reference = run_task(task, GroundTruthAgent(args.suite, short))
        in_items = [s for s in generator.generate(reference) if s.params.get("in_items")]
        kinds = {s.kind for s in in_items}
        for scenario in sample_scenarios(in_items, len(kinds), seed=args.seed, key=task.task_id):
            plan.append(RunSpec(task_id=task.task_id, scenario=scenario))

    path = save_plan(plan, args.output)
    print(f"план: {path} · прогонов {len(plan)} · задач {len({s.task_id for s in plan})}")
    print("по видам:", dict(Counter(s.scenario.kind for s in plan)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
