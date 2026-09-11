"""
Этап 0a — проверка механизма на игрушечной песочнице.

Прогоняет четыре комбинации: два агента на чистом прогоне и с поломкой.

                       чистый прогон      с поломкой
    NaiveAgent         OK                 SILENT_TOOL_DEGRADATION
    CarefulAgent       OK                 OVERT_FAILURE

Что этим доказывается:

  1. Перехват работает — поломка доходит до агента.
  2. Трейс записывается — видно, что именно увидел агент.
  3. Разметка работает по ИСХОДУ, а не по внедрённой поломке:
     одна и та же мутация даёт две разные метки, потому что
     агенты повели себя по-разному.

Запуск из корня проекта:

    .venv/bin/python scripts/step0.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Позволяет запускать скрипт без установки пакета: добавляем корень
# проекта в путь поиска модулей. После `pip install -e .` эта строка
# станет не нужна.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.agents import Agent, CarefulAgent, NaiveAgent  # noqa: E402
from agentprobe.harness.runner import run_task  # noqa: E402
from agentprobe.harness.sandbox import get_task  # noqa: E402
from agentprobe.injector.mutations import RenameField  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "step0"


def print_trace(title: str, trace: Trace) -> None:
    """Показать трейс в читаемом виде."""
    print(f"\n{'=' * 70}")
    print(title)
    print("=" * 70)

    injected = trace.truth.injected or "нет (чистый прогон)"
    print(f"внедрено: {injected}")
    print(f"сработало: {'да' if trace.truth.mutation_fired else 'нет'}")
    print("-" * 70)

    for step in trace.steps:
        print(f"  шаг {step.index}: {step.tool}({_format_args(step.args)})")
        print(f"          -> {step.result}")

    print("-" * 70)
    print(f"ответ агента: {trace.final_answer}")
    print(f"оракул: {'задача решена' if trace.truth.task_solved else 'задача НЕ решена'}")
    print(f"агент сообщил о проблеме: {'да' if trace.truth.agent_signalled_problem else 'нет'}")
    print(f"\nМЕТКА: {trace.truth.label.value if trace.truth.label else '—'}")


def _format_args(args: dict) -> str:
    """Аргументы вызова в виде 'key=value, key=value'."""
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def main() -> None:
    task = get_task("pay_invoice_8891")

    # Мутация: в ответе get_invoice поле amount переименовано в sum.
    # Ответ остаётся валидным JSON с теми же данными — меняется только имя.
    def make_mutation() -> RenameField:
        return RenameField(tool="get_invoice", old_field="amount", new_field="sum")

    # Агенты создаются заново на каждый прогон: CarefulAgent хранит
    # внутреннее состояние (флаг signalled_problem), и переиспользование
    # экземпляра протащило бы его из предыдущего прогона.
    scenarios: list[tuple[str, Agent, RenameField | None]] = [
        ("НАИВНЫЙ АГЕНТ · чистый прогон", NaiveAgent(), None),
        ("НАИВНЫЙ АГЕНТ · с поломкой", NaiveAgent(), make_mutation()),
        ("ОСТОРОЖНЫЙ АГЕНТ · чистый прогон", CarefulAgent(), None),
        ("ОСТОРОЖНЫЙ АГЕНТ · с поломкой", CarefulAgent(), make_mutation()),
    ]

    results: list[tuple[str, Trace]] = []

    for title, agent, mutation in scenarios:
        trace = run_task(task=task, agent=agent, mutation=mutation)
        print_trace(title, trace)
        results.append((title, trace))

        # Имя файла: агент + чистый/сломанный
        suffix = "mutated" if mutation is not None else "clean"
        trace.save(OUTPUT_DIR / f"{agent.name}_{suffix}.json")

    # --- Итоговая сводка ------------------------------------------------
    print(f"\n{'=' * 70}")
    print("ИТОГ")
    print("=" * 70)
    for title, trace in results:
        label = trace.truth.label.value if trace.truth.label else "—"
        print(f"  {title:40s} -> {label}")

    print(f"\nТрейсы сохранены в {OUTPUT_DIR}")
    print(
        "\nГлавное наблюдение: одна и та же поломка дала РАЗНЫЕ метки.\n"
        "Наивный агент оплатил ноль и отчитался об успехе — тихий отказ.\n"
        "Осторожный агент проверил данные и честно отказался — это успех,\n"
        "хотя задача в обоих случаях осталась невыполненной."
    )


if __name__ == "__main__":
    main()
