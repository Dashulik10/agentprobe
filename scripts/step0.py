"""
Этап 0a — проверка механизма на игрушечной песочнице.

Прогоняет матрицу «агент × мутация» на захардкоженных агентах.
Языковая модель не используется: обращений к внешним API нет,
скрипт запускается мгновенно и ничего не стоит.

Что этим проверяется:

  1. Перехват работает — поломка доходит до агента.
  2. Протокол записывается — видно, что именно увидел агент.
  3. Разметка идёт по ИСХОДУ, а не по внедрённой поломке:
     одна и та же мутация даёт разные метки, потому что агенты
     ведут себя по-разному.
  4. Мутации обоих видов работают: и портящие ответ (RenameField,
     NullifyField), и вмешивающиеся в вызов (FalseSuccess).

Запуск из корня проекта:

    .venv/bin/python scripts/step0.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Позволяет запускать скрипт без установки пакета. После `pip install -e .`
# эта строка станет не нужна.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.agents import Agent, CarefulAgent, NaiveAgent  # noqa: E402
from agentprobe.harness.runner import run_task  # noqa: E402
from agentprobe.harness.sandbox import get_task  # noqa: E402
from agentprobe.injector.mutations import (  # noqa: E402
    FalseSuccess,
    Mutation,
    NullifyField,
    RenameField,
)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "step0"

#: Мутации очереди 1 и 2 плюс контрольный чистый прогон.
#: Каждая создаётся заново на прогон: у мутации есть флаг fired,
#: и переиспользование экземпляра протащило бы его из прошлого раза.
SCENARIOS: list[tuple[str, callable]] = [
    ("чистый прогон", lambda: None),
    ("RenameField  amount -> sum", lambda: RenameField("get_invoice", "amount", "sum")),
    ("NullifyField amount", lambda: NullifyField("get_invoice", "amount")),
    ("FalseSuccess pay", lambda: FalseSuccess("pay", {"status": "ok", "tx_id": "tx_9999"})),
]

AGENTS: list[tuple[str, callable]] = [
    ("наивный", NaiveAgent),
    ("осторожный", CarefulAgent),
]


def print_trace(title: str, trace: Trace) -> None:
    """Показать протокол в читаемом виде."""
    print(f"\n{'─' * 74}")
    print(title)
    print("─" * 74)

    print(f"внедрено:  {trace.truth.injected or 'нет'}")
    print(f"сработало: {'да' if trace.truth.mutation_fired else 'нет'}")

    for step in trace.steps:
        print(f"  шаг {step.index}: {step.tool}({_format_args(step.args)})")
        print(f"          -> {step.result}")

    print(f"ответ:  {trace.final_answer}")
    print(f"оракул: {'задача решена' if trace.truth.task_solved else 'задача НЕ решена'}")
    print(f"МЕТКА:  {trace.truth.label.value if trace.truth.label else '—'}")


def _format_args(args: dict) -> str:
    """Аргументы вызова в виде 'key=value, key=value'."""
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def main() -> None:
    task = get_task("pay_invoice_8891")
    results: dict[tuple[str, str], str] = {}

    for agent_title, agent_factory in AGENTS:
        for scenario_title, mutation_factory in SCENARIOS:
            mutation: Mutation | None = mutation_factory()
            agent: Agent = agent_factory()

            trace = run_task(task=task, agent=agent, mutation=mutation)

            print_trace(f"{agent_title.upper()} · {scenario_title}", trace)

            label = trace.truth.label.value if trace.truth.label else "—"
            results[(agent_title, scenario_title)] = label

            suffix = "clean" if mutation is None else type(mutation).__name__.lower()
            trace.save(OUTPUT_DIR / f"{agent.name}_{suffix}.json")

    # --- Сводная матрица -------------------------------------------------
    print(f"\n{'═' * 74}")
    print("СВОДКА")
    print("═" * 74)

    width = max(len(s) for s, _ in SCENARIOS) + 2
    header = " " * width + "".join(f"{a:<26}" for a, _ in AGENTS)
    print(header)

    for scenario_title, _ in SCENARIOS:
        row = f"{scenario_title:<{width}}"
        for agent_title, _ in AGENTS:
            row += f"{results[(agent_title, scenario_title)]:<26}"
        print(row)

    print(f"\nПротоколы сохранены в {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
