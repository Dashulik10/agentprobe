"""
Цепочка провайдеров с переключением при исчерпании лимитов.

Задача: массовый прогон на тысячу протоколов упрётся в дневные лимиты
бесплатного уровня. Чтобы сбор не останавливался, при исчерпании
ёмкости одной модели работа продолжается на следующей.

Переключение происходит ТОЛЬКО по CapacityError (лимиты, перегрузка,
таймаут). Ошибка конфигурации — ProviderError — пробрасывается сразу:
если неверен ключ или имя модели, продолжать на другой модели значит
замаскировать баг и получить корпус, собранный не тем, чем задумано.

Какая модель реально ответила, видно в LLMResponse.model_used. Это
значение попадает в трейс, поэтому происхождение каждого протокола
всегда прослеживается.

ПОЧЕМУ ПЕРЕКЛЮЧЕНИЕ «ЛИПКОЕ»
----------------------------
Перейдя на следующего провайдера, цепочка больше не возвращается
к предыдущим до явного вызова reset().

Причина обнаружена на живом прогоне. Первая версия при каждом вызове
начинала перебор заново, и получалось так: шаг 1 диалога выполнил
Groq (Gemini был в лимите), а на шаге 2 цепочка снова пошла в Gemini
и передала ему историю с вызовом инструмента, сделанным Groq.
Gemini ответил HTTP 400: «Function call is missing a thought_signature
in functionCall parts» — он требует собственную подпись в вызовах,
которые сам же и породил.

Общий вывод шире этого частного случая: провайдеры взаимозаменяемы
на границе диалога, но НЕ внутри него. Как только в истории появились
вызовы инструментов, менять модель нельзя.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from agentprobe.llm.base import (
    AllProvidersExhausted,
    CapacityError,
    LLMProvider,
    LLMResponse,
)


@dataclass
class SwitchEvent:
    """Запись о переключении — для отчёта и диагностики."""

    from_model: str
    reason: str


class FallbackProvider(LLMProvider):
    """
    Перебирает провайдеров по порядку до первого успеха.

    Пример:
        provider = FallbackProvider([
            OpenAICompatibleProvider(get_model("google/gemini-3.6-flash")),
            OpenAICompatibleProvider(get_model("groq/qwen/qwen3.8-27b")),
        ])
    """

    def __init__(
        self,
        providers: list[LLMProvider],
        on_switch: Callable[[SwitchEvent], None] | None = None,
    ) -> None:
        if not providers:
            raise ValueError("Список провайдеров пуст")

        self.providers = providers
        self.on_switch = on_switch

        self.switches: list[SwitchEvent] = []
        """История переключений за всё время жизни объекта."""

        self._current = 0
        """
        Индекс провайдера, с которого начинается перебор.

        Только растёт. Возврат к предыдущим — через reset().
        См. пояснение «почему переключение липкое» в шапке модуля.
        """

    @property
    def label(self) -> str:
        return " -> ".join(p.label for p in self.providers)

    @property
    def current(self) -> LLMProvider:
        """Провайдер, который сейчас обслуживает запросы."""
        return self.providers[self._current]

    def reset(self) -> None:
        """
        Вернуться к первому провайдеру в цепочке.

        Имеет смысл вызывать между прогонами, если есть основания
        считать, что лимиты обновились (например, наступили новые
        сутки). Внутри одного диалога — никогда.
        """
        self._current = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        failures: list[str] = []

        while self._current < len(self.providers):
            provider = self.providers[self._current]
            try:
                return provider.complete(messages, tools)

            except CapacityError as exc:
                # Ёмкость кончилась — сдвигаемся на следующего НАВСЕГДА.
                event = SwitchEvent(from_model=provider.label, reason=str(exc))
                self.switches.append(event)
                failures.append(f"{provider.label}: {exc}")
                self._current += 1
                if self.on_switch is not None:
                    self.on_switch(event)

            # ProviderError и ModelBehaviorError намеренно НЕ
            # перехватываются. Первая означает сломанную конфигурацию
            # и должна остановить работу. Вторая — разовую выходку
            # модели: ёмкость в порядке, уходить с провайдера незачем,
            # прерывается только текущий прогон.

        raise AllProvidersExhausted(
            "Все модели исчерпали ёмкость:\n  " + "\n  ".join(failures)
        )
