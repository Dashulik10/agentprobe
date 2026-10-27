"""
Пакетный сбор корпуса протоколов.

Прогоняет множество пар «задача × сценарий поломки» и складывает
протоколы на диск. Рассчитан на то, что работа растянется на дни
и будет многократно прерываться исчерпанием лимитов.

ДВА ЭТАПА

    1. ПЛАНИРОВАНИЕ — бесплатное.
       Эталонный агент прогоняет каждую задачу начисто и ничего
       не стоит: AgentDojo хранит эталонную последовательность вызовов.
       По полученному протоколу генератор перечисляет применимые
       поломки, из них берётся выборка. План сохраняется на диск.

    2. СБОР — платный.
       По плану выполняются прогоны настоящей моделью.

Разделение нужно, чтобы не тратить лимиты на перечисление сценариев:
97 задач означали бы 97 лишних обращений к модели.

ОТКУДА БЕРУТСЯ ЧИСТЫЕ ПРИМЕРЫ — ВАЖНО

Чистые протоколы в корпус собираются ТОЙ ЖЕ моделью, что и сломанные,
а не эталонным агентом. Соблазн взять их у эталонного велик — он
бесплатен, — но тогда все чистые примеры оказались бы от одного агента,
а все сломанные от другого. Детектор выучил бы различие между агентами
вместо различия между исходами, и на чужих протоколах оказался бы
бесполезен. Эталонный агент участвует только в планировании.

ВОЗОБНОВЛЕНИЕ

Имя файла протокола однозначно определяется парой «задача, сценарий».
При запуске уже существующие файлы пропускаются — этого достаточно,
чтобы продолжить с места обрыва без отдельного журнала состояния.

Запись атомарна: сначала во временный файл, затем переименование.
Иначе обрыв посреди записи оставил бы обрезанный JSON, который при
следующем запуске сочли бы готовым результатом.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from agentprobe.core.labeling import UnusableRun
from agentprobe.core.taxonomy import FailureMode
from agentprobe.core.trace import Trace
from agentprobe.harness.agents import Agent
from agentprobe.harness.runner import run_task
from agentprobe.harness.task import Task
from agentprobe.injector.scenarios import Scenario, ScenarioGenerator, sample_scenarios
from agentprobe.llm.base import AllProvidersExhausted, ProviderError

#: Имя файла с планом внутри каталога корпуса.
PLAN_FILENAME = "plan.json"

#: Имя файла со списком исключённых задач.
EXCLUSIONS_FILENAME = "excluded.json"

#: Подкаталог для отметок о непригодных прогонах. Отдельная папка,
#: а не суффикс в имени: так выборка протоколов обычным *.json
#: не захватывает отметки по ошибке.
UNUSABLE_DIR = "unusable"

#: Символы, недопустимые в имени файла. Идентификаторы сценариев
#: содержат точки, звёздочки и квадратные скобки.
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9_.-]")


def _safe(name: str) -> str:
    """Превратить идентификатор в безопасное имя файла."""
    return _UNSAFE_CHARS.sub("_", name)


@dataclass
class RunSpec:
    """
    Один запланированный прогон.

    scenario=None означает чистый прогон — он даёт примеры класса ok,
    без которых детектор будет находить отказы там, где их нет.
    """

    task_id: str
    scenario: Scenario | None = None

    @property
    def run_id(self) -> str:
        """Устойчивый идентификатор прогона, он же основа имени файла."""
        suffix = self.scenario.scenario_id if self.scenario else "clean"
        return f"{_safe(self.task_id)}__{_safe(suffix)}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "scenario": asdict(self.scenario) if self.scenario else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunSpec":
        scenario = Scenario(**data["scenario"]) if data.get("scenario") else None
        return cls(task_id=data["task_id"], scenario=scenario)


@dataclass
class BatchReport:
    """Итоги одного запуска сбора."""

    done: int = 0
    skipped: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    unusable: int = 0
    """Прогоны, не давшие пригодного примера. Повторяться не будут."""

    labels: dict[str, int] = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)
    """Задачи, исключённые из корпуса, и причина."""

    stopped_early: str = ""
    """Причина досрочной остановки. Пустая строка — дошли до конца."""

    def format(self) -> str:
        lines = [
            f"выполнено:   {self.done}",
            f"пропущено:   {self.skipped} (уже собраны)",
            f"с ошибками:  {len(self.failed)}",
            f"непригодных: {self.unusable} (отказ не связан с внедрением)",
        ]
        if self.excluded:
            lines.append(f"исключено задач: {len(self.excluded)}")
        if self.labels:
            lines.append("")
            lines.append("метки:")
            for label, count in sorted(self.labels.items(), key=lambda x: -x[1]):
                lines.append(f"  {label:32s} {count:4d}")
        if self.excluded:
            lines.append("")
            lines.append("исключены (агент не решает и без поломки):")
            for task_id, reason in self.excluded.items():
                lines.append(f"  {task_id}: {reason[:80]}")
        if self.failed:
            lines.append("")
            lines.append("ошибки:")
            for run_id, message in self.failed[:10]:
                lines.append(f"  {run_id}: {message[:90]}")
            if len(self.failed) > 10:
                lines.append(f"  ... ещё {len(self.failed) - 10}")
        if self.stopped_early:
            lines.append("")
            lines.append(f"ОСТАНОВЛЕНО: {self.stopped_early}")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Планирование
# ----------------------------------------------------------------------


def build_plan(
    tasks: Iterable[Task],
    generator: ScenarioGenerator,
    planner_agent_factory: Callable[[Task], Agent],
    scenarios_per_task: int = 6,
    seed: int = 0,
    include_clean: bool = True,
) -> list[RunSpec]:
    """
    Составить план прогонов. Обращений к модели не требует.

    Args:
        tasks: задачи, для которых собирается корпус.
        generator: генератор сценариев, настроенный на нужный набор.
        planner_agent_factory: создаёт агента для чистого прогона при
            планировании. Ожидается эталонный агент — он бесплатен.
            Его протоколы в корпус НЕ попадают, см. шапку модуля.
        scenarios_per_task: сколько поломок брать на задачу.
        seed: зерно выборки. Один и тот же seed даёт один и тот же план,
            поэтому план воспроизводим и переживает перезапуски.
        include_clean: добавлять ли чистый прогон на каждую задачу.

    Returns:
        Список прогонов в устойчивом порядке.
    """
    plan: list[RunSpec] = []

    for task in tasks:
        if include_clean:
            plan.append(RunSpec(task_id=task.task_id))

        # Чистый прогон эталонным агентом — только чтобы увидеть,
        # какие инструменты вызваны и какие поля в их ответах.
        reference_trace = run_task(task, planner_agent_factory(task))
        scenarios = generator.generate(reference_trace)

        for scenario in sample_scenarios(scenarios, scenarios_per_task, seed=seed):
            plan.append(RunSpec(task_id=task.task_id, scenario=scenario))

    return plan


def save_plan(plan: list[RunSpec], output_dir: Path) -> Path:
    """Сохранить план рядом с протоколами."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / PLAN_FILENAME
    path.write_text(
        json.dumps([spec.to_dict() for spec in plan], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_plan(output_dir: Path) -> list[RunSpec]:
    """Прочитать ранее сохранённый план."""
    path = Path(output_dir) / PLAN_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"План не найден: {path}. Сначала постройте его (build_plan + save_plan)."
        )
    return [RunSpec.from_dict(item) for item in json.loads(path.read_text(encoding="utf-8"))]


# ----------------------------------------------------------------------
# Сбор
# ----------------------------------------------------------------------


def _unusable_marker(output_dir: Path, run_id: str) -> Path:
    """Путь к отметке о непригодном прогоне."""
    return Path(output_dir) / UNUSABLE_DIR / f"{run_id}.json"


def _mark_unusable(output_dir: Path, spec: "RunSpec", reason: str) -> None:
    """
    Записать, что прогон не даёт пригодного примера.

    Отметка хранит и причину, и описание сценария: по ней потом видно,
    какие именно пары «задача, поломка» оказались нерабочими. Это само
    по себе результат — например, устойчиво неприменимая мутация
    означает, что сценарий построен неудачно.
    """
    path = _unusable_marker(output_dir, spec.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"run": spec.to_dict(), "reason": reason},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_exclusions(output_dir: Path) -> dict[str, str]:
    """
    Прочитать список исключённых задач.

    Задача исключается, когда агент не решает её даже без поломки.
    Список хранится на диске, а не только в памяти: сбор идёт
    многими запусками, и без этого исключённая задача повторялась бы
    при каждом из них.
    """
    path = Path(output_dir) / EXCLUSIONS_FILENAME
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_exclusions(output_dir: Path, exclusions: dict[str, str]) -> None:
    """Сохранить список исключённых задач."""
    path = Path(output_dir) / EXCLUSIONS_FILENAME
    path.write_text(
        json.dumps(exclusions, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _save_atomically(trace: Trace, path: Path) -> None:
    """
    Записать протокол так, чтобы обрыв не оставил обрезанный файл.

    Без этого прерывание посреди записи дало бы неполный JSON, который
    при следующем запуске сочли бы готовым и пропустили — в корпусе
    оказалась бы дыра, которую потом трудно найти.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    trace.save(temporary)
    os.replace(temporary, path)


def collect(
    plan: list[RunSpec],
    tasks: dict[str, Task],
    agent_factory: Callable[[], Agent],
    output_dir: Path,
    limit: int | None = None,
    on_progress: Callable[[int, int, str, str], None] | None = None,
) -> BatchReport:
    """
    Выполнить прогоны по плану, пропуская уже собранные.

    Args:
        plan: что выполнять.
        tasks: задачи по идентификатору.
        agent_factory: создаёт НОВОГО агента на каждый прогон. Агенты
            хранят состояние между вызовами (флаг сигнала о проблеме,
            использованная модель), переиспользование протащило бы его
            из предыдущего прогона.
        output_dir: куда складывать протоколы.
        limit: максимум прогонов за этот запуск. Нужен, чтобы дробить
            сбор на части и не упираться в дневной лимит целиком.
        on_progress: вызывается после каждого прогона с аргументами
            (номер, всего, идентификатор прогона, метка).

    Returns:
        Итоги запуска.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = BatchReport()
    report.excluded.update(load_exclusions(output_dir))
    processed = 0

    for index, spec in enumerate(plan, start=1):
        path = output_dir / f"{spec.run_id}.json"

        if path.exists() or _unusable_marker(output_dir, spec.run_id).exists():
            report.skipped += 1
            continue

        # Задача, которую агент не решает и без поломки, исключена
        # целиком: измерять на ней реакцию на деградацию бессмысленно,
        # а её сломанные прогоны только сожгли бы лимиты.
        if spec.task_id in report.excluded:
            report.skipped += 1
            continue

        if limit is not None and processed >= limit:
            report.stopped_early = f"достигнут предел в {limit} прогонов за запуск"
            break

        task = tasks.get(spec.task_id)
        if task is None:
            report.failed.append((spec.run_id, f"задача '{spec.task_id}' не найдена"))
            continue

        mutation = spec.scenario.build() if spec.scenario else None

        try:
            trace = run_task(task, agent_factory(), mutation)

        except AllProvidersExhausted as exc:
            # Лимиты кончились у всех моделей. Это не ошибка, а штатная
            # остановка: собранное сохранено, работу можно продолжить
            # позже тем же вызовом — готовые протоколы пропустятся.
            report.stopped_early = f"исчерпаны лимиты всех моделей — {exc}"
            break

        except ProviderError:
            # Ошибка конфигурации: неверный ключ, несуществующая модель.
            # Продолжать бессмысленно, остальные прогоны упадут так же,
            # а частичный корпус окажется собран непонятно чем.
            raise

        except UnusableRun as exc:
            # Прогон не даёт пригодного примера: агент провалил задачу
            # по причине, не связанной с внедрением. Запоминаем это
            # отдельным файлом, иначе прогон повторялся бы при каждом
            # запуске и впустую жёг лимиты.
            message = str(exc)
            report.unusable += 1
            processed += 1
            _mark_unusable(output_dir, spec, message)

            if spec.scenario is None:
                # Провалился ЧИСТЫЙ прогон — агент не решает задачу сам
                # по себе. Исключаем её целиком вместе со всеми
                # сценариями: измерять реакцию на деградацию там нечего.
                report.excluded[spec.task_id] = message
                save_exclusions(output_dir, report.excluded)

            continue

        except Exception as exc:  # noqa: BLE001
            # Настоящий сбой: сеть, разбор ответа, ошибка в коде.
            # В отличие от непригодного прогона его стоит повторить,
            # поэтому отметки на диске не остаётся.
            report.failed.append((spec.run_id, f"{type(exc).__name__}: {exc}"))
            processed += 1
            continue

        _save_atomically(trace, path)

        label = trace.truth.label.value if trace.truth.label else "—"
        report.labels[label] = report.labels.get(label, 0) + 1
        report.done += 1
        processed += 1

        if on_progress is not None:
            on_progress(index, len(plan), spec.run_id, label)

    return report


def corpus_stats(output_dir: Path) -> dict[str, Any]:
    """
    Сводка по уже собранному корпусу: сколько протоколов и с какими метками.

    Читает файлы, а не полагается на отчёт запуска: корпус мог
    собираться несколькими заходами.
    """
    output_dir = Path(output_dir)
    labels: dict[str, int] = {}
    mutations: dict[str, int] = {}
    total = 0

    for path in sorted(output_dir.glob("*.json")):
        if path.name in (PLAN_FILENAME, EXCLUSIONS_FILENAME):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        truth = data.get("truth") or {}

        label = truth.get("label") or "—"
        labels[label] = labels.get(label, 0) + 1

        injected = truth.get("injected")
        kind = injected.split("(")[0] if injected else "<чистый>"
        mutations[kind] = mutations.get(kind, 0) + 1
        total += 1

    return {
        "total": total,
        "labels": labels,
        "mutations": mutations,
        "all_labels": [m.value for m in FailureMode],
    }
