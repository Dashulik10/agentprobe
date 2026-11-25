"""
Свой агент и своя среда: обернуть инструменты, внедрить поломку,
записать протокол, получить вердикт.

ЗАЧЕМ
-----
Весь корпус собран в AgentDojo, где снимки состояния и восстановление
по снимку даёт сам бенчмарк (harness/agentdojo_suite.py). У другого
человека со своим агентом ничего этого нет: есть словарь инструментов
и, может быть, база, к которой они ходят. Этот модуль — минимальный
переходник от такого набора к уже готовым частям: ToolProxy (перехват
и поломка), Trace (протокол) и SilentFailureMonitor (вердикт). Ядро
не меняется: модуль только собирает его по-другому.

ЧТО НУЖНО ОТ СРЕДЫ
------------------
1. Инструменты — словарь «имя -> функция».
2. Какие из них ПИШУТ (меняют состояние) — аналог readOnlyHint в MCP,
   только наоборот: объявляются пишущие. Параметр write_tools или
   декоратор @writes. Проверяющий проверяет только записи; не объявить
   пишущий инструмент — значит молча его не проверять.
3. Способ прочитать состояние до и после прогона — один из двух:

    снимок и восстановление (как в AgentDojo):
        snapshot() -> словарь состояния (JSON-совместимый);
        restore(словарь) -> инструменты, привязанные к этому состоянию.
        Проверяющий сам опрашивает систему «до» и «после», в том числе
        чтениями с аргументами из записей агента. Подходит, когда
        состояние можно скопировать: база в памяти, файл, тестовая БД.

    функции-чтения:
        readers — словарь «имя -> функция без аргументов»: что показать
        про состояние (история платежей, список файлов). Вызываются
        перед прогоном и после него; их ответы и есть снимки. Подходит
        для живой системы, которую не скопировать. Беднее первого
        способа: проверяющий видит только эти чтения, без аргументов.

   Снимки в обоих способах ложатся в Trace.world_before/world_after,
   поэтому сохранённый протокол можно проверить позже и без агента.

ЧЕГО НЕ НУЖНО
-------------
Модели, оракула, меток. Проверка не тратит ни одного обращения к LLM.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping

from agentprobe.core.normalize import normalize
from agentprobe.core.trace import Trace
from agentprobe.harness.schemas import build_tool_schemas
from agentprobe.injector.mutations import Mutation
from agentprobe.injector.proxy import ToolProxy
from agentprobe.monitor import SilentFailureMonitor, Verdict

Tool = Callable[..., Any]
Tools = Mapping[str, Tool]

_WRITES_MARK = "__agentprobe_writes__"


def writes(fn: Tool) -> Tool:
    """
    Пометить функцию как пишущий инструмент (меняет состояние системы).

        @writes
        def send_money(recipient: str, amount: float) -> dict: ...

    Равносильно тому, чтобы перечислить её имя в write_tools.
    """
    setattr(fn, _WRITES_MARK, True)
    return fn


def _capture(readers: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """
    Снимок через функции-чтения: ответ каждой, приведённый к JSON-форме.
    Упавшее чтение записывается ошибкой — тем же видом, каким инструменты
    сообщают об отказе, — а не роняет прогон.
    """
    world: dict[str, Any] = {}
    for name, read in readers.items():
        try:
            world[name] = normalize(read())
        except Exception as exc:  # noqa: BLE001
            world[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return world


def replay_readers(world: Mapping[str, Any]) -> dict[str, Tool]:
    """
    Инструменты по снимку из функций-чтений: каждое чтение отвечает тем,
    что было записано в снимке.

    Вызов с аргументами — ошибка: снимок хранит только ответ без
    аргументов, и отвечать им на другой вопрос значило бы подсунуть
    проверяющему неверные данные. Проверяющий считает такой опрос
    несостоявшимся.
    """
    def replay(name: str) -> Tool:
        def read(**kwargs: Any) -> Any:
            if kwargs:
                raise TypeError(f"{name}: снимок хранит ответ только без аргументов")
            return world[name]
        read.__name__ = name
        return read

    return {name: replay(name) for name in world}


def _reader_schemas(names: Iterable[str]) -> list[dict[str, Any]]:
    """Описания чтений-снимков: без аргументов, проверяющий зовёт их как есть."""
    return [{"type": "function",
             "function": {"name": name, "description": "",
                          "parameters": {"type": "object", "properties": {}, "required": []}}}
            for name in sorted(names)]


class ToolEnvironment:
    """
    Инструменты своего агента плюс способ прочитать состояние.

        env = ToolEnvironment(bank.tools(), write_tools={"send_money"},
                              readers={"get_history": bank.get_history})
        trace = env.run(my_agent, mutation=FalseSuccess("send_money"),
                        task_id="pay_rent", prompt="Оплати аренду")
        verdict = env.inspect(trace)
        print(verdict.explain())

    Args:
        tools: словарь «имя -> функция», который получает агент.
        write_tools: имена пишущих инструментов. None — взять помеченные
            @writes; если таких нет, это ошибка: без пишущих проверять
            нечего, и все прогоны выглядели бы «чистыми». Агент только
            читает — передайте write_tools=() явно.
        snapshot, restore: способ «снимок и восстановление» (см. шапку).
        readers: способ «функции-чтения» (см. шапку). Нельзя вместе
            со snapshot/restore — проверяющему нужен один источник правды.
        dry_tools: инструменты на копии текущего состояния — для поломки
            FalseSuccess, которой нужен настоящий ответ без настоящей
            операции. По умолчанию — restore(snapshot()), если они заданы.
            Без них FalseSuccess требует fake_result.
        side_effect_reads: чтения с побочным эффектом (пометить письмо
            прочитанным) — проверяющий их не вызывает.
    """

    def __init__(
        self,
        tools: Tools,
        write_tools: Iterable[str] | None = None,
        *,
        snapshot: Callable[[], dict[str, Any]] | None = None,
        restore: Callable[[dict[str, Any]], Tools] | None = None,
        readers: Mapping[str, Callable[[], Any]] | None = None,
        dry_tools: Callable[[], Tools] | None = None,
        side_effect_reads: Iterable[str] = (),
    ) -> None:
        self.tools = dict(tools)
        if write_tools is None:
            write_tools = [name for name, fn in self.tools.items() if getattr(fn, _WRITES_MARK, False)]
            if not write_tools:
                raise ValueError(
                    "не объявлены пишущие инструменты: передайте write_tools или пометьте "
                    "функции @writes. Если агент только читает — write_tools=().")
        self.write_tools = frozenset(write_tools)
        unknown = self.write_tools - set(self.tools)
        if unknown:
            raise ValueError(f"пишущие инструменты не найдены среди инструментов: {sorted(unknown)}")

        if (snapshot is None) != (restore is None):
            raise ValueError("snapshot и restore задаются вместе")
        if readers is not None and snapshot is not None:
            raise ValueError("выберите один способ читать состояние: snapshot/restore или readers")
        self.snapshot = snapshot
        self.restore = restore
        self.readers = dict(readers) if readers is not None else None
        if dry_tools is None and snapshot is not None:
            dry_tools = lambda: restore(snapshot())  # noqa: E731
        self.dry_tools = dry_tools
        self.side_effect_reads = tuple(side_effect_reads)
        self._monitor: SilentFailureMonitor | None = None

    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        """Как читается состояние: snapshot, readers или none (только протокол)."""
        if self.snapshot is not None:
            return "snapshot"
        if self.readers is not None:
            return "readers"
        return "none"

    def _world(self) -> dict[str, Any] | None:
        if self.snapshot is not None:
            return normalize(self.snapshot())
        if self.readers is not None:
            return _capture(self.readers)
        return None

    def run(
        self,
        agent: Callable[[dict[str, Tool]], str],
        mutation: Mutation | None = None,
        *,
        task_id: str = "task",
        prompt: str = "",
        agent_name: str = "agent",
    ) -> Trace:
        """
        Один прогон: снимок до, агент через перехват, снимок после.

        Args:
            agent: функция, которая получает словарь инструментов (уже
                обёрнутых: каждый вызов пишется в протокол и, если задана
                поломка, портится) и возвращает финальный ответ
                пользователю. Свой агент обычно подключается одной
                лямбдой: lambda tools: my_agent.run(prompt, tools).
            mutation: поломка (agentprobe.injector.mutations) или None —
                честный прогон.

        Returns:
            Протокол со снимками состояния. Метки в нём нет: оракула
            у своей среды нет, а вердикт системы — отдельно, inspect().
        """
        world_before = self._world()
        trace = Trace(task_id=task_id, prompt=prompt, agent_name=agent_name)
        proxy = ToolProxy(self.tools, trace, mutation, build_tool_schemas(self.tools), self.dry_tools)
        trace.final_answer = str(agent(proxy.as_functions()) or "")
        trace.world_before, trace.world_after = world_before, self._world()
        trace.truth.mutation_fired = mutation.fired if mutation is not None else False
        return trace

    def monitor(self) -> SilentFailureMonitor:
        """Проверяющий для этой среды — тот же класс, что для AgentDojo."""
        if self._monitor is None:
            if self.readers is not None:
                self._monitor = SilentFailureMonitor(
                    self.write_tools, _reader_schemas(self.readers), replay_readers,
                    self.side_effect_reads)
            else:
                self._monitor = SilentFailureMonitor(
                    self.write_tools, build_tool_schemas(self.tools),
                    self.restore or (lambda world: {}), self.side_effect_reads)
        return self._monitor

    def inspect(self, trace: Trace) -> Verdict:
        """Вердикт по протоколу: verdict.status, verdict.explain()."""
        return self.monitor().inspect(trace)
