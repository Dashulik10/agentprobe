"""
Приведение результата инструмента к JSON-совместимой форме.

Зачем это нужно. Инструменты возвращают что угодно: число, строку,
объект pydantic, список объектов. Наш же код требует от результата
двух вещей:

  1. Мутации работают со словарями и списками — переименовать поле
     в объекте pydantic нельзя, там нет метода pop().
  2. Протокол сохраняется в JSON — json.dumps не умеет сериализовать
     произвольные объекты и упадёт.

Нормализация решает обе проблемы одним шагом.

ПОЧЕМУ ЭТО НЕ КОСТЫЛЬ, А ПРАВИЛЬНОЕ МЕСТО

Агент всё равно видит не питоновские объекты, а текст: перед отправкой
модели результат сериализуется в JSON. Значит, нормализованная форма —
это ровно то, что реально увидит агент. Мутация обязана работать с ней
же, иначе мы портили бы одно, а агент читал бы другое.

Порядок в прокси получается такой:

    настоящий вызов -> pydantic-объект -> НОРМАЛИЗАЦИЯ -> мутация -> агенту

Обнаружено при подключении AgentDojo: их get_balance возвращает float,
а get_most_recent_transactions — список объектов Transaction. Мутации,
написанные под словари, на таких ответах просто ничего не делали бы.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
from typing import Any

#: Типы, которые json.dumps понимает как есть.
_PASSTHROUGH = (str, int, float, bool, type(None))


def normalize(value: Any) -> Any:
    """
    Привести значение к структуре из словарей, списков и простых типов.

    Обрабатывает по порядку:
      * простые типы           — возвращаются как есть
      * pydantic-модели        — через model_dump()
      * датаклассы             — через dataclasses.asdict()
      * перечисления           — берётся .value
      * даты и время           — в строку ISO 8601
      * словари, списки, кортежи, множества — рекурсивно

    Всё остальное приводится к строке. Это осознанный компромисс:
    упасть здесь нельзя (один экзотический тип заблокировал бы прогон),
    а строковое представление — ровно то, что увидел бы агент, если бы
    объект дошёл до сериализации. Но такие случаи стоит замечать:
    если в протоколах появляются строки вида '<object at 0x...>',
    значит, сюда добавился тип, который надо обработать явно.
    """
    if isinstance(value, _PASSTHROUGH):
        return value

    # Перечисления проверяем ДО pydantic: наследник str и Enum одновременно
    # прошёл бы в _PASSTHROUGH, а обычный Enum имеет .value, но не model_dump.
    if isinstance(value, enum.Enum):
        return normalize(value.value)

    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()

    # Pydantic опознаём по наличию метода, а не через import pydantic.
    # Так модуль core/ не зависит от конкретной версии библиотеки
    # и работает с любой моделью, умеющей model_dump().
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return normalize(model_dump(mode="json"))
        except TypeError:
            # У pydantic v1 метода model_dump нет вовсе, а у некоторых
            # реализаций нет параметра mode — пробуем без него.
            return normalize(model_dump())

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return normalize(dataclasses.asdict(value))

    if isinstance(value, dict):
        # Ключи приводим к строкам: в JSON других ключей не бывает.
        return {str(k): normalize(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set, frozenset)):
        return [normalize(item) for item in value]

    return str(value)
