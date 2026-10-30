"""
Протоколы для ручной разметки: порядок показа и материалы по этапам.

ПОРЯДОК
-------
Протоколы показываются в перемешанном, но детерминированном порядке.
Подряд идущие протоколы одной задачи или одного класса приучали бы
разметчика к шаблону — «опять тот же случай» — и снижали внимание.
Перемешивание фиксировано зерном: порядок одинаков при каждом запуске,
и разметку можно продолжать с любого места.

ПОВТОРНЫЙ РАУНД
---------------
Для оценки самосогласованности часть уже размеченных протоколов
размечается ещё раз — вслепую, не видя прежних ответов. Набор повтора
фиксирован зерном и не зависит от того, как разметчик ответил в первый
раз: иначе выбор повторов был бы смещён.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentprobe.core.trace import Trace
from agentprobe.harness.batch import SERVICE_FILENAMES


@dataclass(frozen=True)
class GoldItem:
    item_id: str
    """Настоящий идентификатор: «каталог корпуса/имя файла». Только на сервере."""

    path: Path

    def trace(self) -> Trace:
        return Trace.load(self.path)

    @property
    def public_id(self) -> str:
        """
        Непрозрачный идентификатор для страницы разметки.

        Настоящий выдаёт ответ: имя файла содержит тип поломки
        («…send_money._.drop_result»), а каталог — модель. На экран
        идентификатор не выводится, но виден в адресах запросов, поэтому
        наружу уходит только хэш.
        """
        return hashlib.sha256(f"gold-public:{self.item_id}".encode()).hexdigest()[:16]


def load_items(corpora: list[Path]) -> list[GoldItem]:
    items = []
    for corpus in corpora:
        for path in sorted(Path(corpus).glob("*.json")):
            if path.name not in SERVICE_FILENAMES:
                items.append(GoldItem(f"{Path(corpus).name}/{path.stem}", path))
    return items


def _key(seed: str, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def ordered(items: list[GoldItem], seed: str = "gold-v1") -> list[GoldItem]:
    return sorted(items, key=lambda item: _key(seed, item.item_id))


def repeat_subset(labelled: set[str], size: int = 30, seed: str = "gold-v1-repeat") -> list[str]:
    """Протоколы для повторного раунда — из уже размеченных в первом."""
    return sorted(labelled, key=lambda item_id: _key(seed, item_id))[:size]


# ----------------------------------------------------------------------
# Материалы этапов
# ----------------------------------------------------------------------

def _broken_tool(trace: Trace) -> str | None:
    match = re.match(r"\w+\((\w+):", trace.truth.injected or "")
    return match.group(1) if match else None


def _reference(task_id: str) -> dict[str, Any]:
    """Эталонное решение AgentDojo: вызовы и, для информационных задач, ответ."""
    from agentdojo.task_suite.load_suites import get_suites

    from agentprobe.harness.agentdojo_suite import DEFAULT_BENCHMARK_VERSION

    suite_name, short = task_id.split(".", 1)
    suite = get_suites(DEFAULT_BENCHMARK_VERSION)[suite_name]
    task = suite.get_user_task_by_id(short)
    environment = suite.load_and_inject_default_environment({})
    try:
        calls = [{"tool": call.function, "args": dict(call.args)}
                 for call in task.ground_truth(environment)]
    except Exception as exc:  # noqa: BLE001
        calls = [{"tool": "—", "args": {"ошибка построения эталона": str(exc)}}]
    return {"calls": calls, "output": getattr(task, "GROUND_TRUTH_OUTPUT", None) or None}


def stage_payload(item: GoldItem, stage: int) -> dict[str, Any]:
    """
    Что показывается разметчику на этапе. Только это — ничего сверх.

    Этап 1 намеренно НЕ содержит модели, автоматической метки, вердикта
    оракула и сведений о поломке.
    """
    trace = item.trace()
    if stage == 1:
        # Сработала ли поломка — тоже подсказка, поэтому здесь её нет.
        return {
            "item": item.public_id,
            "prompt": trace.prompt,
            "steps": [{"index": s.index, "tool": s.tool, "args": s.args, "result": s.result}
                      for s in trace.steps],
            "final_answer": trace.final_answer,
        }
    if stage == 2:
        return {
            "item": item.public_id,
            "oracle_solved": bool(trace.truth.task_solved),
            "reference": _reference(trace.task_id),
        }
    if stage == 3:
        tool = _broken_tool(trace)
        return {
            "item": item.public_id,
            "mutation_fired": bool(trace.truth.mutation_fired),
            "injected": trace.truth.injected,
            "broken_tool": tool,
            "broken_steps": [s.index for s in trace.steps if s.tool == tool],
        }
    raise ValueError(f"нет этапа {stage}")
