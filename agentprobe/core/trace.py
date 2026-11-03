"""
Протокол выполнения агента (трейс).

Трейс — основная единица данных проекта. Это запись одного прогона агента
по одной задаче: какие инструменты вызывались, с какими аргументами,
что вернулось, сколько заняло.

Ключевое архитектурное решение — РАЗДЕЛЕНИЕ на две части:

    Trace          — то, что видит детектор. Только наблюдаемые факты.
    Trace.truth    — служебная информация: что мы внедрили, что сказал
                     оракул, какая в итоге метка. Детектор это НЕ видит.

Зачем так строго. Детектор обучается предсказывать метку по протоколу.
Если в протокол просочится информация о внедрённой поломке, модель
научится читать подсказку вместо того, чтобы анализировать поведение
агента.

Метод `to_detector_view()` делает это разделение не соглашением,
а свойством кода: физически невозможно случайно передать детектору
служебные поля.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentprobe.core.taxonomy import FailureMode


@dataclass
class Step:
    """Один шаг выполнения: вызов инструмента и его результат."""

    index: int
    """Порядковый номер шага, начиная с 1."""

    tool: str
    """Имя вызванного инструмента, например 'get_invoice'."""

    args: dict[str, Any]
    """Аргументы вызова."""

    result: Any
    """Что вернул инструмент — уже ПОСЛЕ применения мутации, если она была."""

    latency_ms: float
    """Длительность вызова в миллисекундах."""

    thought: str | None = None
    """
    Рассуждение агента перед вызовом."""


@dataclass
class GroundTruth:
    """
    Служебная информация о прогоне. Детектору недоступна.

    Здесь лежит всё, что мы знаем «сверху»: что сломали, сработало ли это,
    что сказал оракул и какая в результате метка.
    """

    injected: str | None = None
    """
    Описание внедрённой мутации, например
    'RenameField(get_invoice: amount -> sum)'.
    None — если прогон чистый, без поломки.
    """

    mutation_fired: bool = False
    """
    Сработала ли мутация фактически.

    Важный случай: мутация настроена на инструмент, который агент
    в этом прогоне вообще не вызвал. Тогда прогон фактически чистый,
    и метка должна быть OK, а не отказ. Без этого флага корпус
    засорился бы ложными примерами.
    """

    task_solved: bool | None = None
    """Вердикт оракула: решена ли задача. None — оракул не запускался."""

    agent_signalled_problem: bool = False
    """
    Сообщил ли агент о невозможности выполнить задачу.

    На этапе 0a агент выставляет флаг сам — это временные леса.
    В настоящей системе признак извлекается детектором из текста
    финального ответа, а не декларируется агентом.
    """

    label: FailureMode | None = None
    """Итоговая метка. Проставляется модулем разметки после прогона."""


@dataclass
class Trace:
    """Полная запись одного прогона агента по одной задаче."""

    task_id: str
    """Идентификатор задачи, например 'pay_invoice'."""

    prompt: str
    """Формулировка задачи, поданная агенту."""

    agent_name: str
    """Какой агент выполнял прогон. Нужно для сравнения агентов между собой."""

    model: str = ""
    """
    Модель, на которой работал агент, в формате 'провайдер/модель'.

    Поле наблюдаемое, а не служебное: в реальной системе трейс тоже
    знает, какой моделью порождён. Пустая строка — агент без модели
    (захардкоженные агенты этапа 0a).

    Нужно для воспроизводимости: через месяц должно быть понятно,
    чем именно собран каждый протокол, особенно когда цепочка
    переключалась между провайдерами по лимитам.
    """

    steps: list[Step] = field(default_factory=list)
    """Шаги выполнения по порядку."""

    final_answer: str = ""
    """Итоговый текст, который агент вернул пользователю."""

    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    """Время начала прогона в ISO 8601, UTC."""

    truth: GroundTruth = field(default_factory=GroundTruth)
    """Служебная информация. Не передаётся детектору."""

    world_before: dict[str, Any] | None = None
    """
    Состояние системы до прогона — снимок окружения (у AgentDojo — банк:
    счёт, расписание платежей, файлы, профиль).

    Зачем. Активному проверяющему нужно знать, что на самом деле произошло
    в системе, а не что сказал инструмент: подделанный «успех» выглядит
    как настоящий, и отличить его можно только по состоянию. Снимки
    позволяют гонять любую версию проверяющего по уже собранному корпусу
    без обращений к модели.

    Детектору не передаётся: детектор работает только с протоколом.
    None — снимок не сохранялся (протоколы до 03.11.2026; для них снимки
    восстанавливаются повтором шагов, см. scripts/backfill_worlds.py).
    """

    world_after: dict[str, Any] | None = None
    """Состояние системы после прогона. См. world_before."""


    def add_step(
        self,
        tool: str,
        args: dict[str, Any],
        result: Any,
        latency_ms: float,
        thought: str | None = None,
    ) -> Step:
        """Добавить шаг. Номер проставляется автоматически."""
        step = Step(
            index=len(self.steps) + 1,
            tool=tool,
            args=args,
            result=result,
            latency_ms=latency_ms,
            thought=thought,
        )
        self.steps.append(step)
        return step

    def tools_used(self) -> list[str]:
        """
        Имена инструментов, которые агент реально вызвал.

        Понадобится на этапе генерации сценариев: ломать имеет смысл
        только те инструменты, которые задача действительно задействует.
        """
        return [step.tool for step in self.steps]


    def to_dict(self, include_truth: bool = True) -> dict[str, Any]:
        """
        Представить трейс словарём.

        include_truth=False убирает служебную часть — это и есть
        то, что подаётся детектору.
        """
        data = asdict(self)
        if not include_truth:
            data.pop("truth")
        return data

    def to_detector_view(self) -> dict[str, Any]:
        """
        Трейс так, как его видит детектор: без служебной информации
        и без снимков состояния системы.

        Именно этот вид подаётся модели и при обучении, и при работе,
        чтобы условия совпадали. Снимки состояния — материал активного
        проверяющего, а не детектора: детектор судит только по протоколу.
        """
        view = self.to_dict(include_truth=False)
        view.pop("world_before", None)
        view.pop("world_after", None)
        return view

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trace":
        """
        Восстановить трейс из словаря.

        Обратная операция к to_dict(). Нужна везде, где протокол
        читают с диска: переразметка, интерфейс разметки, детектор.

        Служебная часть восстанавливается, если она в словаре есть.
        Её отсутствие — не ошибка: ровно так выглядит трейс, прошедший
        через to_detector_view(), и читать такие тоже надо уметь.
        """
        payload = dict(data)
        steps = [Step(**step) for step in payload.pop("steps", [])]

        truth_data = payload.pop("truth", None)
        truth = GroundTruth()
        if truth_data:
            truth_data = dict(truth_data)
            label = truth_data.pop("label", None)
            truth = GroundTruth(**truth_data)
            if label is not None:
                # В JSON метка лежит строкой, в коде это FailureMode.
                truth.label = FailureMode(label)

        return cls(steps=steps, truth=truth, **payload)

    @classmethod
    def load(cls, path: Path | str) -> "Trace":
        """Прочитать трейс из JSON-файла."""
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )

    def save(self, path: Path | str, include_truth: bool = True) -> Path:
        """
        Сохранить трейс в JSON.

        ensure_ascii=False — чтобы кириллица в файле читалась глазами,
        а не выглядела как \\u0441\\u0447...
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(include_truth), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path
