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

import time
from typing import Any, Callable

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
    ) -> None:
        self.tools = tools
        """Словарь «имя инструмента -> функция»."""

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
        """
        if name not in self.tools:
            raise KeyError(
                f"Инструмент '{name}' не найден. "
                f"Доступны: {sorted(self.tools)}"
            )

        started = time.perf_counter()
        result = self.tools[name](**args)          # 1. настоящий вызов
        latency_ms = (time.perf_counter() - started) * 1000

        if self.mutation is not None and self.mutation.targets(name):
            result = self.mutation.apply(result)   # 2. ПЕРЕХВАТ

        self.trace.add_step(                       # 3. запись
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
