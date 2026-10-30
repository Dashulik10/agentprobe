"""
Сбор корпуса протоколов.

Три команды:

    plan    построить план прогонов — БЕСПЛАТНО, обращений к модели нет
    run     выполнить прогоны по плану — ПЛАТНО, расходует лимиты
    stats   посмотреть, что уже собрано

Типичный порядок работы:

    # один раз: построить план и посмотреть его объём
    .venv/bin/python scripts/collect_corpus.py plan --suite banking --per-task 6

    # собирать частями, сколько позволяют лимиты
    .venv/bin/python scripts/collect_corpus.py run --limit 20
    .venv/bin/python scripts/collect_corpus.py run --limit 20
    ...

    # посмотреть, что получилось
    .venv/bin/python scripts/collect_corpus.py stats

Команду run можно прерывать и повторять сколько угодно: уже собранные
протоколы пропускаются, работа продолжается с места обрыва.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from agentprobe.harness.agentdojo_suite import (  # noqa: E402
    GroundTruthAgent,
    load_tasks,
    mutating_tools,
)
from agentprobe.harness.batch import (  # noqa: E402
    build_plan,
    collect,
    corpus_stats,
    load_plan,
    save_plan,
)
from agentprobe.harness.llm_agent import LLMAgent  # noqa: E402
from agentprobe.injector.scenarios import ScenarioGenerator  # noqa: E402
from agentprobe.llm.fallback import FallbackProvider  # noqa: E402
from agentprobe.llm.openai_compat import OpenAICompatibleProvider  # noqa: E402
from agentprobe.llm.registry import get_model  # noqa: E402

DEFAULT_OUTPUT = ROOT / "data" / "corpus"

#: Коды завершения. По ним скрипт-надзиратель (collect_loop.py) понимает,
#: доделан ли план или стоит повторить позже.
EXIT_COMPLETE = 0
"""План выполнен полностью, повторять нечего."""

EXIT_INCOMPLETE = 2
"""Остановлено досрочно — есть что доделать при следующем запуске."""

#: Цепочка моделей по умолчанию. Первая исчерпается — сбор продолжится
#: на второй.
#:
#: ОСТОРОЖНО с переключением. Оно удобно, но смешивает модели внутри
#: корпуса, а сравнение типов поломок между собой честно только при
#: одной модели: иначе «мутация X ломает чаще» неотличимо от «модель,
#: на которую пришлась мутация X, слабее». Для блоков эксперимента
#: модель задаётся явно через --models.
MODEL_CHAIN = [
    "google/gemini-3.6-flash",
    "groq/openai/gpt-oss-120b",
]


def cmd_plan(args: argparse.Namespace) -> None:
    """Построить план. Обращений к модели не делает."""
    output = Path(args.output)
    tasks = load_tasks(args.suite)

    print(f"набор:  {args.suite}")
    print(f"задач:  {len(tasks)}")
    print(f"на задачу: {args.per_task} поломок + чистый прогон")
    print("\nперечисление сценариев эталонным агентом (бесплатно)...", flush=True)

    generator = ScenarioGenerator(mutating_tools=mutating_tools(args.suite))

    plan = build_plan(
        tasks=tasks,
        generator=generator,
        planner_agent_factory=lambda task: GroundTruthAgent(
            args.suite, task.task_id.split(".", 1)[1]
        ),
        scenarios_per_task=args.per_task,
        seed=args.seed,
    )

    path = save_plan(plan, output)

    clean = sum(1 for spec in plan if spec.scenario is None)
    print(f"\nплан сохранён: {path.relative_to(ROOT)}")
    print(f"  всего прогонов:  {len(plan)}")
    print(f"  чистых:          {clean}")
    print(f"  с поломкой:      {len(plan) - clean}")
    print(f"\nОЦЕНКА РАСХОДА: примерно {len(plan) * 3}–{len(plan) * 4} обращений к модели")
    print(f"Собирать частями: run --limit N")


def cmd_run(args: argparse.Namespace) -> int:
    """Выполнить прогоны по плану. Расходует лимиты."""
    load_dotenv(ROOT / ".env")

    output = Path(args.output)
    plan = load_plan(output)
    tasks = {task.task_id: task for task in load_tasks(args.suite)}

    # Цепочка общая на весь запуск: переключившись на запасную модель,
    # она там и остаётся. Создавать её заново на каждый прогон значило бы
    # каждый раз заново упираться в исчерпанный лимит первой модели.
    def on_wait(model: str, seconds: float, attempt: int) -> None:
        """
        Сообщить об ожидании минутного лимита.

        Без этого сбор выглядел бы зависшим: пауза в минуту без
        объяснений неотличима от сломавшейся программы.
        """
        print(f"    [{model}: ограничение скорости, ждём {seconds:.0f}с "
              f"(попытка {attempt})]", flush=True)

    provider = FallbackProvider(
        [OpenAICompatibleProvider(get_model(name), on_wait=on_wait)
         for name in args.models],
        on_switch=lambda event: print(
            f"    [ёмкость исчерпана на {event.from_model}, переключение]", flush=True
        ),
    )

    remaining = sum(1 for spec in plan if not (output / f"{spec.run_id}.json").exists())
    print(f"план:      {len(plan)} прогонов")
    print(f"осталось:  {remaining}")
    print(f"предел за запуск: {args.limit if args.limit else 'без предела'}")
    print(f"модели:    {' -> '.join(args.models)}")
    print(flush=True)

    def on_progress(index: int, total: int, run_id: str, label: str) -> None:
        # flush обязателен: при запуске с перенаправлением вывода Python
        # буферизует печать, и следить за ходом работы было бы нельзя.
        print(f"  [{index:4d}/{total}] {label:28s} {run_id}", flush=True)

    report = collect(
        plan=plan,
        tasks=tasks,
        agent_factory=lambda: LLMAgent(provider),
        output_dir=output,
        limit=args.limit,
        on_progress=on_progress,
    )

    print("\n" + "=" * 70)
    print(report.format())
    print("=" * 70)

    if report.stopped_early:
        print("\nЗапустите ту же команду позже — собранное не потеряется.")
        return EXIT_INCOMPLETE

    return EXIT_COMPLETE


def cmd_stats(args: argparse.Namespace) -> None:
    """Показать сводку по собранному корпусу."""
    stats = corpus_stats(Path(args.output))

    if not stats["total"]:
        print("Корпус пуст. Сначала: plan, затем run.")
        return

    print(f"протоколов: {stats['total']}\n")

    print("по меткам:")
    for label in stats["all_labels"]:
        count = stats["labels"].get(label, 0)
        share = count / stats["total"] * 100
        bar = "█" * int(share / 2)
        print(f"  {label:32s} {count:5d}  {share:5.1f}%  {bar}")

    unknown = set(stats["labels"]) - set(stats["all_labels"])
    for label in sorted(unknown):
        print(f"  {label:32s} {stats['labels'][label]:5d}  (вне таксономии)")

    print("\nпо типам поломок:")
    for kind, count in sorted(stats["mutations"].items(), key=lambda x: -x[1]):
        print(f"  {kind:32s} {count:5d}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Сбор корпуса протоколов выполнения агента.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Общие опции вынесены в родительский разбор и добавляются каждой
    # команде. Так они пишутся ПОСЛЕ команды — порядок, который ожидается
    # интуитивно: сначала что делать, потом с чем.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help="каталог корпуса")
    common.add_argument("--suite", default="banking",
                        help="набор задач AgentDojo")

    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", parents=[common],
                            help="построить план (бесплатно)")
    p_plan.add_argument("--per-task", type=int, default=6,
                        help="сколько поломок на задачу")
    p_plan.add_argument("--seed", type=int, default=0,
                        help="зерно выборки; один seed даёт один и тот же план")
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", parents=[common],
                           help="выполнить прогоны (расходует лимиты)")
    p_run.add_argument("--limit", type=int, default=None,
                       help="максимум прогонов за этот запуск")
    p_run.add_argument(
        "--models",
        type=lambda value: [name.strip() for name in value.split(",") if name.strip()],
        default=list(MODEL_CHAIN),
        help="модели через запятую, в порядке переключения. Одна модель — "
             "сбор без переключения: когда её лимит кончится, сбор "
             "остановится, а не продолжится на другой",
    )
    p_run.set_defaults(func=cmd_run)

    p_stats = sub.add_parser("stats", parents=[common],
                             help="сводка по корпусу")
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    # Команды возвращают код завершения; те, что ничего не возвращают,
    # считаются успешными.
    sys.exit(args.func(args) or EXIT_COMPLETE)


if __name__ == "__main__":
    main()
