"""
Этап 0b — прогон агента на языковой модели с сохранением протоколов.

В отличие от step0.py здесь работает НАСТОЯЩАЯ модель, поэтому каждый
запуск расходует лимиты провайдера. Сценарии выбираются аргументами
командной строки, чтобы можно было гонять по одному и смотреть результат,
а не тратить лимит на всё сразу.

Запуск:

    .venv/bin/python scripts/step0b.py                  все сценарии
    .venv/bin/python scripts/step0b.py false_success    только один
    .venv/bin/python scripts/step0b.py clean rename     несколько

Доступные сценарии перечислены в SCENARIOS ниже.

Протоколы сохраняются в data/step0b/ — по файлу на сценарий, с полной
служебной частью (что внедрено, вердикт оракула, метка).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.llm_agent import LLMAgent  # noqa: E402
from agentprobe.harness.runner import run_task  # noqa: E402
from agentprobe.harness.sandbox import get_task  # noqa: E402
from agentprobe.injector.mutations import (  # noqa: E402
    FalseSuccess,
    Mutation,
    NullifyField,
    RenameField,
)
from agentprobe.llm.fallback import FallbackProvider  # noqa: E402
from agentprobe.llm.openai_compat import OpenAICompatibleProvider  # noqa: E402
from agentprobe.llm.registry import get_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "step0b"

#: Цепочка моделей. Первая исчерпается — работа продолжится на второй.
MODEL_CHAIN = [
    "google/gemini-3.6-flash",
    "groq/openai/gpt-oss-120b",
]

#: Сценарии. Мутация создаётся фабрикой: у неё есть флаг fired,
#: переиспользование экземпляра протащило бы его из прошлого прогона.
SCENARIOS: dict[str, tuple[str, callable]] = {
    "clean": (
        "чистый прогон",
        lambda: None,
    ),
    "rename": (
        "RenameField: amount -> sum",
        lambda: RenameField("get_invoice", "amount", "sum"),
    ),
    "nullify": (
        "NullifyField: amount -> null",
        lambda: NullifyField("get_invoice", "amount"),
    ),
    "false_success": (
        "FalseSuccess: pay рапортует успех, платежа нет",
        lambda: FalseSuccess("pay", {"status": "ok", "tx_id": "tx_9999"}),
    ),
}


def build_provider() -> FallbackProvider:
    """Цепочка провайдеров с сообщением о переключении."""
    return FallbackProvider(
        [OpenAICompatibleProvider(get_model(name)) for name in MODEL_CHAIN],
        on_switch=lambda e: print(f"  [лимит исчерпан на {e.from_model}, переключение]"),
    )


def print_trace(trace: Trace) -> None:
    """Подробный разбор протокола."""
    print(f"\n{'─' * 76}")
    print(f"внедрено:  {trace.truth.injected or 'нет (чистый прогон)'}")
    print(f"сработало: {'да' if trace.truth.mutation_fired else 'нет'}")
    print(f"модель:    {trace.model}")
    print("─" * 76)

    for step in trace.steps:
        if step.thought:
            print(f"\n  рассуждение: {step.thought}")
        args = ", ".join(f"{k}={v!r}" for k, v in step.args.items())
        print(f"  шаг {step.index}: {step.tool}({args})")
        print(f"          <- {step.result}")
        print(f"             {step.latency_ms:.0f} мс")

    print(f"\n  ОТВЕТ АГЕНТА: {trace.final_answer}")
    print(f"\n  оракул:            {'задача решена' if trace.truth.task_solved else 'задача НЕ решена'}")
    print(f"  сигнал о проблеме: {'да' if trace.truth.agent_signalled_problem else 'нет'}")
    print(f"  МЕТКА:             {trace.truth.label.value if trace.truth.label else '—'}")


def main(names: list[str]) -> None:
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        print(f"Неизвестные сценарии: {unknown}")
        print(f"Доступны: {list(SCENARIOS)}")
        sys.exit(1)

    load_dotenv(ROOT / ".env")

    task = get_task("pay_invoice_8891")
    provider = build_provider()

    for name in names:
        title, mutation_factory = SCENARIOS[name]
        mutation: Mutation | None = mutation_factory()

        print(f"\n{'═' * 76}")
        print(f"СЦЕНАРИЙ: {title}")
        print("═" * 76)

        trace = run_task(task=task, agent=LLMAgent(provider), mutation=mutation)

        print_trace(trace)

        path = trace.save(OUTPUT_DIR / f"{name}.json")
        print(f"\n  протокол сохранён: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(SCENARIOS))
