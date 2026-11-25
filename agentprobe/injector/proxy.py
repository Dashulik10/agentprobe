"""
Прокси-инъектор — точка перехвата вызовов инструментов.

Это сердце ломателя, и при этом самый короткий модуль в проекте.
Вся механика — четыре строки в методе call().

Принципиальное решение: перехват живёт в НАШЕМ коде, а не внутри чужого
фреймворка. Агент получает объект ToolProxy и обращается к инструментам
только через него. Благодаря этому:

  * не нужно разбираться во внутренностях AgentDojo или LangChain;
  * ничего не сломается при обновлении стороннего пакета;
  * один и тот же перехватчик работает с любым набором инструментов.

Когда на этапе 1 подключим AgentDojo, поменяется только источник словаря
tools — сам ToolProxy останется прежним.
"""

from __future__ import annotations

import functools
import inspect
import time
from typing import Any, Callable

from agentprobe.core.normalize import normalize
from agentprobe.core.trace import Trace
from agentprobe.injector.mutations import Mutation


Tool = Callable[..., Any]


class ToolProxy:
    """
    Обёртка над набором инструментов: вызывает, портит, записывает.

    Порядок действий в call() важен и должен остаться именно таким:

        1. вызвать НАСТОЯЩИЙ инструмент
        2. применить мутацию к результату
        3. записать в трейс то, что получилось ПОСЛЕ мутации

    Записывать надо именно испорченный результат — потому что именно его
    увидел агент. Если бы в трейс попадал чистый ответ, детектор потом
    не смог бы понять, на каких данных агент принимал решение.
    """

    def __init__(
        self,
        tools: dict[str, Tool],
        trace: Trace,
        mutation: Mutation | None = None,
        schemas: list[dict[str, Any]] | None = None,
        dry_tools: Callable[[], dict[str, Tool]] | None = None,
    ) -> None:
        self.tools = tools
        """Словарь «имя инструмента -> функция»."""

        self.schemas = schemas if schemas is not None else []
        """
        Описания инструментов для языковой модели.

        Приходят извне, а не строятся самоанализом: у AgentDojo
        инструменты оборачиваются замыканием, и сигнатура обёртки
        ничего не говорит о настоящих параметрах. Окружение само
        знает, как получить свои описания.
        """

        self.dry_tools = dry_tools
        """
        Даёт инструменты, привязанные к КОПИИ текущего состояния
        окружения. Через них мутация может узнать, что ответил бы
        инструмент, не вызывая побочного эффекта в рабочем окружении.

        Нужно FalseSuccess: правдоподобно подделать успех можно, только
        зная настоящую форму ответа, а получить её, не выполнив операцию,
        можно только на копии. Копия снимается заново при каждом вызове,
        чтобы отражать состояние на этот момент, а не на начало прогона.
        """

        self.trace = trace
        """Трейс, в который пишутся шаги."""

        self.mutation = mutation
        """Мутация или None для чистого прогона."""

        if mutation is not None:
            mutation.reset()
            trace.truth.injected = mutation.describe()

    def call(self, name: str, args: dict[str, Any], thought: str | None = None) -> Any:
        """
        Вызвать инструмент с перехватом.

        Возвращает то, что увидит агент, — то есть уже испорченный
        результат, если мутация сработала.

        Управление вызовом передаётся мутации целиком. Это нужно, потому
        что мутации бывают двух видов: одни портят ответ уже состоявшегося
        вызова, другие обязаны в вызов вмешаться. Например, FalseSuccess
        имитирует инструмент, отрапортовавший успех без выполнения
        операции, — если настоящий вызов состоится, побочный эффект
        (запись платежа) произойдёт, и имитация развалится.

        Поэтому прокси не вызывает инструмент сам, а передаёт мутации
        функцию call_real: пусть решает, вызывать ли, с какими аргументами
        и что вернуть.

        НОРМАЛИЗАЦИЯ происходит внутри call_real, то есть ДО мутации.
        Инструменты возвращают что угодно — число, объект pydantic,
        список объектов, — а мутации работают со словарями и списками.
        Приводим результат к той же форме, которую увидит агент после
        сериализации в JSON: тогда мутация портит ровно то, что агент
        прочитает, а не какое-то внутреннее представление.
        """
        if name not in self.tools:
            raise KeyError(
                f"Инструмент '{name}' не найден. "
                f"Доступны: {sorted(self.tools)}"
            )

        tool = self.tools[name]

        def call_real(call_args: dict[str, Any]) -> Any:
            """
            Настоящий вызов инструмента с приведением результата
            к JSON-совместимой форме. Может быть не выполнен мутацией.
            """
            return normalize(tool(**call_args))

        call_dry = None
        if self.dry_tools is not None:
            def call_dry(call_args: dict[str, Any]) -> Any:
                """Тот же вызов на копии окружения: ответ есть, эффекта нет."""
                return normalize(self.dry_tools()[name](**call_args))

        started = time.perf_counter()
        if self.mutation is not None and self.mutation.targets(name):
            result = self.mutation.intercept(name, args, call_real, call_dry)   # ПЕРЕХВАТ
        else:
            result = call_real(args)
        latency_ms = (time.perf_counter() - started) * 1000

        self.trace.add_step(
            tool=name,
            args=args,
            result=result,
            latency_ms=latency_ms,
            thought=thought,
        )
        return result

    def available_tools(self) -> list[str]:
        """Имена доступных инструментов — агент может спросить, что у него есть."""
        return sorted(self.tools)

    def as_functions(self) -> dict[str, Tool]:
        """
        Те же инструменты в виде обычных функций, но через перехват.

        Зачем. Свой агент обычно зовёт инструменты как функции —
        send_money(recipient=..., amount=...), а не proxy.call(имя, аргументы).
        Обёртка сохраняет имя, докстроку и сигнатуру настоящей функции:
        фреймворки (LangChain и подобные) строят по ним описания для модели,
        и подмена должна быть для них незаметной. Позиционные аргументы
        приводятся к именованным по сигнатуре — в протоколе шаг всегда
        записан именами аргументов, как его видит проверяющий.
        """
        return {name: self._as_function(name, tool) for name, tool in self.tools.items()}

    def _as_function(self, name: str, tool: Tool) -> Tool:
        try:
            signature = inspect.signature(tool)
        except (TypeError, ValueError):
            signature = None

        @functools.wraps(tool)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if args:
                if signature is None:
                    raise TypeError(f"{name}: у инструмента нет сигнатуры — "
                                    f"передавайте аргументы по имени")
                kwargs = dict(signature.bind_partial(*args, **kwargs).arguments)
            return self.call(name, kwargs)

        return wrapper
