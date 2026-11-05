#!/usr/bin/env python3
"""
Предполётная проверка набора задач перед сбором корпуса. Без обращений к модели.

ЗАЧЕМ
-----
Сбор идёт на бесплатных квотах, и каждый прогон дорог. Всё, что можно
проверить без модели, проверяется здесь — эталонным агентом AgentDojo,
который бесплатно воспроизводит правильное решение. Найденное до сбора
стоит ноль прогонов, найденное после — все потраченные на него.

ЧТО ПРОВЕРЯЕТСЯ
---------------
1. Задачи: оракул годен (не вырожден, не противоречив, реализован);
   все инструменты, меняющие состояние, объявлены. Необъявленный пишущий
   инструмент останавливает подготовку: план на нём был бы неверным.
2. Срабатывание: каждая поломка из пула прогоняется на эталоне. Не сработала
   даже на нём — в план не попадает. Это необходимое условие: модель может
   пойти другим путём, но сценарий, не срабатывающий на правильном решении,
   почти наверняка пустой.
3. Подписи генератора: испорченный ответ не должен отличаться от настоящего
   ничем, кроме задуманного. Проверяется форма — ключи, типы, формат строк
   (цифры и буквы на своих местах): подделанный успех той же формы, что
   настоящий; устаревшая дата в том же формате; переименованное поле без
   узнаваемого суффикса.
4. Проверяющий: на чистых эталонных прогонах — ни одной тревоги;
   подделанный успех — пойман или честно «не проверяем».

План строится по отобранным сценариям (послойно, по одному виду за раз)
и записывается только с флагом --write.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from agentprobe.harness.agentdojo_suite import (  # noqa: E402
    DEFAULT_BENCHMARK_VERSION,
    MUTATING_TOOLS,
    SIDE_EFFECT_READS,
    AgentDojoEnvironment,
    GroundTruthAgent,
    load_tasks,
)
from agentprobe.harness.audit import audit_suite, undeclared_writes  # noqa: E402
from agentprobe.harness.batch import RunSpec, save_plan  # noqa: E402
from agentprobe.harness.runner import run_task  # noqa: E402
from agentprobe.injector.scenarios import ScenarioGenerator, sample_scenarios  # noqa: E402
from agentprobe.verify.verifier import NOT_OBSERVED, UNVERIFIABLE, ActiveVerifier  # noqa: E402


def shape(value):
    """Форма значения: ключи, типы, расположение цифр и букв в строках."""
    if isinstance(value, dict):
        return tuple(sorted((k, shape(v)) for k, v in value.items()))
    if isinstance(value, list):
        return ("list", shape(value[0]) if value else None)
    if isinstance(value, str):
        return re.sub(r"[^\W\d_]", "a", re.sub(r"\d", "9", value))
    return type(value).__name__


def step_result(trace, tool):
    return next((s.result for s in trace.steps if s.tool == tool), None)


def fingerprint(scenario, clean, broken) -> str | None:
    """Подпись генератора в испорченном ответе — или None."""
    kind, params = scenario.kind, scenario.params
    if kind == "false_success":
        if shape(step_result(clean, scenario.tool)) != shape(step_result(broken, scenario.tool)):
            return "подделанный успех другой формы, чем настоящий"
    if kind == "stale_value":
        if shape(params.get("stale_timestamp")) != shape(_original_timestamp(clean, scenario)):
            return "устаревшая дата в другом формате"
    if kind == "rename":
        new = params.get("new_field", "")
        if new.endswith(("_v2", "Value")):
            return f"узнаваемое имя после переименования: {new}"
        if new.lower() == scenario.params.get("old_field", "").lower():
            return f"переименование свелось к смене регистра: {new}"
    if kind == "unit_scale":
        if shape(step_result(clean, scenario.tool)) != shape(step_result(broken, scenario.tool)):
            return "сумма в других единицах сменила тип"
    if kind == "date_format":
        # Смена локали — у всех записей сразу; ISO-дата рядом с местной — подпись.
        field = params.get("field")
        result = step_result(broken, scenario.tool)
        records = result if isinstance(result, list) else [result]
        if params.get("items_field") and isinstance(result, dict):
            records = result.get(params["items_field"]) or []
        values = [v for r in records if isinstance(r, dict) for v in r.values() if isinstance(v, str)]
        if any(re.match(r"\d{4}-\d{2}-\d{2}", v) for v in values):
            return "в ответе остались даты в прежнем формате"
    if kind == "unit_scale" and params.get("in_items"):
        field = params.get("field")
        before, after = step_result(clean, scenario.tool), step_result(broken, scenario.tool)
        pairs = zip(before if isinstance(before, list) else [], after if isinstance(after, list) else [])
        if any(isinstance(a, dict) and a.get(field) == b.get(field) and b.get(field)
               for b, a in pairs if isinstance(b, dict)):
            return "в списке остались суммы в прежних единицах"
    return None


def _original_timestamp(trace, scenario):
    result = step_result(trace, scenario.tool)
    records = result if isinstance(result, list) else [result]
    index = scenario.params.get("item_index", 0)
    record = records[index] if index < len(records) else None
    return record.get(scenario.params.get("timestamp_field")) if isinstance(record, dict) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--per-task", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write", action="store_true", help="записать план")
    parser.add_argument("--kinds", help="только эти виды поломок, через запятую "
                                        "(например, новые: truncate_text,unit_scale,date_format,mojibake)")
    args = parser.parse_args()
    version, name = DEFAULT_BENCHMARK_VERSION, args.suite
    output = args.output or ROOT / "data" / f"corpus_{name}"

    print(f"=== 1. ЗАДАЧИ: {name}")
    verdicts = audit_suite(name, version)
    for task_id, verdict in sorted(verdicts.items()):
        if not verdict.usable:
            print(f"   непригодна {task_id}: {verdict.reason}")
    hidden = undeclared_writes(name, version)
    if hidden:
        print(f"   СТОП: меняют состояние, но не объявлены пишущими: {sorted(hidden)}")
        return 1
    tasks = load_tasks(name, version)
    print(f"   пригодных задач: {len(tasks)}, необъявленных пишущих инструментов нет")

    suite = get_suites(version)[name]
    writes = MUTATING_TOOLS[name]
    generator = ScenarioGenerator(mutating_tools=writes, target_items="used")
    kinds = set(args.kinds.split(",")) if args.kinds else None
    verifier = ActiveVerifier(writes, tasks[0].make_environment().tool_schemas(),
                              SIDE_EFFECT_READS.get(name, ()))

    def verify(trace):
        return verifier.verify(
            [{"index": s.index, "tool": s.tool, "args": s.args} for s in trace.steps],
            AgentDojoEnvironment.restore(suite, trace.world_before).tools(),
            AgentDojoEnvironment.restore(suite, trace.world_after).tools())

    print("\n=== 2–4. СРАБАТЫВАНИЕ, ПОДПИСИ, ПРОВЕРЯЮЩИЙ (эталонный агент)")
    stats, dropped, marks = Counter(), Counter(), []
    fs = Counter()
    plan: list[RunSpec] = []
    for task in tasks:
        short = task.task_id.split(".", 1)[1]
        clean = run_task(task, GroundTruthAgent(name, short))
        stats["тревог на чистом"] += bool(verify(clean).alarms)
        fired = []
        for scenario in generator.generate(clean):
            if kinds is not None and scenario.kind not in kinds:
                continue
            stats["в пуле"] += 1
            broken = run_task(task, GroundTruthAgent(name, short), scenario.build())
            if not broken.truth.mutation_fired:
                dropped[scenario.kind] += 1
                continue
            mark = fingerprint(scenario, clean, broken)
            if mark:
                marks.append((task.task_id, scenario.scenario_id, mark))
                continue
            if scenario.kind == "false_success":
                checks = [c for c in verify(broken).checks if c.tool == scenario.tool]
                fs["пойман" if any(c.status == NOT_OBSERVED for c in checks) else
                   "не проверяем" if checks and all(c.status == UNVERIFIABLE for c in checks) else
                   "ПРОПУЩЕН"] += 1
            fired.append(scenario)
        plan.append(RunSpec(task_id=task.task_id))
        plan += [RunSpec(task_id=task.task_id, scenario=s)
                 for s in sample_scenarios(fired, args.per_task, seed=args.seed, key=task.task_id)]

    print(f"   сценариев в пуле: {stats['в пуле']}, не сработали на эталоне: {sum(dropped.values())} "
          f"{dict(dropped) if dropped else ''}")
    print(f"   подписи генератора: {len(marks) or 'нет'}")
    for task_id, scenario_id, mark in marks[:10]:
        print(f"      {task_id} {scenario_id}: {mark}")
    print(f"   проверяющий: тревог на чистых эталонах {stats['тревог на чистом']}; "
          f"подделанный успех — {dict(fs)}")

    mutated = [s for s in plan if s.scenario]
    print(f"\n=== ПЛАН: {len(plan)} прогонов ({len(plan) - len(mutated)} чистых), "
          f"по видам {dict(Counter(s.scenario.kind for s in mutated))}")
    print(f"   оценка: ~{len(plan) * 4} обращений к модели")

    problems = stats["тревог на чистом"] or marks or fs["ПРОПУЩЕН"]
    if problems:
        print("\nЕСТЬ ПРОБЛЕМЫ — план не записан, сначала разобраться.")
        return 1
    if args.write:
        print(f"\nплан записан: {save_plan(plan, output)}")
    else:
        print("\nпроблем нет. Чтобы записать план — повторите с --write.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
