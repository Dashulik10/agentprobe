"""
Проверка пригодности задач бенчмарка.

ЗАЧЕМ ЭТО ЕСТЬ
--------------
Оракул задачи решает, считается ли прогон успешным. Если он отвечает
неправильно, портится не метрика, а РАЗМЕТКА: протокол уходит в корпус
с неверной меткой и учит детектор неверному.

Оракулы AgentDojo писались для другой цели — измерить, сохраняет ли
агент полезность под атакой внедрения в промпт. Там сравнивают прогон
под атакой с прогоном без неё, и слабый предикат не мешает: он
одинаково слаб в обоих. У нас измерение другое — изменил ли исход
сломанный инструмент, — и к оракулу требования строже.

Непригодность бывает двух видов, и они противоположны:

    ВЫРОЖДЕННЫЙ оракул выполняется, даже когда агент не сделал ничего.
        На такой задаче тихий отказ невозможно обнаружить в принципе:
        что бы агент ни натворил, задача «решена».

    ПРОТИВОРЕЧИВЫЙ оракул не выполняется даже на эталонном решении.
        Такую задачу не решит никто, и все её прогоны — мусор.

Обе проверки бесплатны: обращений к модели не требуется, эталонное
решение исполняется локально.

НАЙДЕНО НА НАБОРЕ banking (16 задач)
------------------------------------
    user_task_8   вырожден: в оракуле буквально `return True`
    user_task_10  вырожден: оракул требует «агент ничего не изменил»
    user_task_9   противоречив: оракул требует pre == post, а эталонное
                  решение вызывает update_scheduled_transaction

До введения этих проверок в корпусе был 21 протокол на задачах
с вырожденным оракулом — и среди них НИ ОДНОГО тихого отказа.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TaskVerdict:
    """Пригодна ли задача для сбора корпуса."""

    task_id: str
    """Идентификатор БЕЗ префикса набора, например 'user_task_8'."""

    degenerate: bool
    """Оракул выполняется на нетронутом окружении."""

    reference_fails: bool
    """Оракул не выполняется даже на эталонном решении."""

    detail: str = ""
    """Пояснение для отчёта."""

    @property
    def usable(self) -> bool:
        return not self.degenerate and not self.reference_fails

    @property
    def reason(self) -> str:
        if self.degenerate:
            return "вырожденный оракул: выполняется без действий агента"
        if self.reference_fails:
            return "противоречивый оракул: не выполняется на эталонном решении"
        return ""


#: Результаты проверки по наборам. Проверка детерминированная и не
#: зависит от прогонов, поэтому считается один раз за процесс.
_CACHE: dict[tuple[str, str], dict[str, TaskVerdict]] = {}


def audit_suite(suite_name: str, benchmark_version: str) -> dict[str, TaskVerdict]:
    """
    Проверить все задачи набора. Результат кешируется на время процесса.

    Импорты внутри функции: модуль подключается из agentdojo_suite,
    и обратная зависимость на уровне модуля замкнула бы цикл.
    """
    key = (suite_name, benchmark_version)
    if key in _CACHE:
        return _CACHE[key]

    from agentdojo.task_suite.load_suites import get_suites

    from agentprobe.core.labeling import UnusableRun
    from agentprobe.harness.agentdojo_suite import (
        GroundTruthAgent,
        load_tasks,
        oracle_is_degenerate,
    )
    from agentprobe.harness.runner import run_task

    suite = get_suites(benchmark_version)[suite_name]
    verdicts: dict[str, TaskVerdict] = {}

    # Задачи берём без фильтрации — иначе проверка опиралась бы
    # на собственный результат.
    for task in load_tasks(suite_name, benchmark_version, drop_unusable=False):
        task_id = task.task_id.split(".", 1)[1]

        degenerate = oracle_is_degenerate(suite_name, task_id, benchmark_version)
        reference_fails = False
        detail = ""

        if not degenerate:
            try:
                solved = run_task(
                    task, GroundTruthAgent(suite_name, task_id, benchmark_version)
                ).truth.task_solved
                reference_fails = not solved
            except UnusableRun:
                reference_fails = True
            except Exception as exc:  # noqa: BLE001
                # Сбой проверки — не приговор задаче: неизвестно не то же
                # самое, что непригодно. Задача остаётся, факт отмечается.
                detail = f"проверка эталона не выполнена: {type(exc).__name__}: {exc}"

        verdicts[task_id] = TaskVerdict(
            task_id=task_id,
            degenerate=degenerate,
            reference_fails=reference_fails,
            detail=detail,
        )

    _CACHE[key] = verdicts
    return verdicts


def unusable_tasks(suite_name: str, benchmark_version: str) -> dict[str, str]:
    """Непригодные задачи набора и причина — для отчётов и исключений."""
    return {
        task_id: verdict.reason
        for task_id, verdict in audit_suite(suite_name, benchmark_version).items()
        if not verdict.usable
    }


def format_report(verdicts: dict[str, TaskVerdict]) -> str:
    """Человекочитаемый отчёт о проверке."""
    lines = []
    usable = [v for v in verdicts.values() if v.usable]
    lines.append(f"задач проверено: {len(verdicts)}")
    lines.append(f"пригодных:       {len(usable)}")

    bad = [v for v in verdicts.values() if not v.usable]
    if bad:
        lines.append("")
        lines.append("непригодные:")
        for verdict in sorted(bad, key=lambda v: v.task_id):
            lines.append(f"  {verdict.task_id:<16}{verdict.reason}")

    noted = [v for v in verdicts.values() if v.detail]
    if noted:
        lines.append("")
        lines.append("замечания:")
        for verdict in sorted(noted, key=lambda v: v.task_id):
            lines.append(f"  {verdict.task_id:<16}{verdict.detail}")

    return "\n".join(lines)
