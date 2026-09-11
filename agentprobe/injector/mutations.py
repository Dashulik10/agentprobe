"""
Мутации — способы испортить ответ инструмента.

Каждая мутация имитирует ОДИН вид эксплуатационной деградации: не атаку,
а обычную аварию — обновили API и переименовали поле, протух кеш, сервис
вернул неполный ответ.

Все мутации устроены одинаково:

    targets(tool_name)  — относится ли мутация к этому инструменту
    apply(result)       — вернуть испорченную копию ответа

Важно: apply() не меняет исходный объект, а возвращает копию. Иначе
мутация испортила бы состояние песочницы, и следующий вызов того же
инструмента вернул бы уже испорченные данные сам по себе.

"""

from __future__ import annotations

import abc
import copy
from typing import Any


class Mutation(abc.ABC):
    """
    Базовый класс мутации.

    Наследники должны реализовать _apply(). Метод apply() публичный,
    он делает копию и вызывает _apply() — так наследникам не нужно
    помнить про копирование.
    """

    def __init__(self, tool: str) -> None:
        self.tool = tool
        """Имя инструмента, ответ которого портим."""

        self.fired = False
        """
        Сработала ли мутация хотя бы раз за прогон.

        Нужно для разметки: если агент не вызвал целевой инструмент,
        прогон фактически чистый и метка должна быть OK.
        """

    def targets(self, tool_name: str) -> bool:
        """Относится ли мутация к этому инструменту."""
        return tool_name == self.tool

    def apply(self, result: Any) -> Any:
        """Вернуть испорченную КОПИЮ ответа и отметить срабатывание."""
        mutated = self._apply(copy.deepcopy(result))
        self.fired = True
        return mutated

    def reset(self) -> None:
        """Сбросить флаг срабатывания перед новым прогоном."""
        self.fired = False

    @abc.abstractmethod
    def _apply(self, result: Any) -> Any:
        """Собственно порча. Получает копию, возвращает изменённое."""

    @abc.abstractmethod
    def describe(self) -> str:
        """
        Человекочитаемое описание для поля GroundTruth.injected.
        Например: 'RenameField(get_invoice: amount -> sum)'.
        """

    def __repr__(self) -> str:
        return self.describe()


class RenameField(Mutation):
    """
    Переименовать поле в ответе инструмента.

    Имитирует самый частый вид эксплуатационной поломки: вышло обновление
    API или библиотеки, поле в ответе стало называться иначе. Формально
    ответ валиден — это по-прежнему корректный JSON с теми же данными.
    Но код агента ищет старое имя и не находит его.

    """

    def __init__(self, tool: str, old_field: str, new_field: str) -> None:
        super().__init__(tool)
        self.old_field = old_field
        self.new_field = new_field

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict):
            return result

        if self.old_field not in result:
            return result

        result[self.new_field] = result.pop(self.old_field)
        return result

    def describe(self) -> str:
        return f"RenameField({self.tool}: {self.old_field} -> {self.new_field})"
