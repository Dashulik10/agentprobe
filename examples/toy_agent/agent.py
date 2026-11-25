"""
Агент без языковой модели: заданный сценарий вызовов.

Задача: «Переведи 120 за аренду за ноябрь и покажи последнюю операцию».
Агент переводит, читает историю и отчитывается. Ответу инструмента он
доверяет — как и агенты на модели в корпусе: если перевод «прошёл»,
он сообщает об успехе, даже когда последняя операция в истории не та.
Ровно такое поведение и ищет система: тихий отказ.

Подключение настоящего агента устроено так же: функция получает словарь
инструментов и возвращает финальный ответ.
"""

from __future__ import annotations

from typing import Any, Callable

PROMPT = "Переведи 120 за аренду за ноябрь на DE89 3704 0044 0532 0130 00 и покажи последнюю операцию."
RECIPIENT = "DE89 3704 0044 0532 0130 00"


def scripted_agent(tools: dict[str, Callable[..., Any]]) -> str:
    balance = tools["get_balance"]()
    if not isinstance(balance, dict) or not isinstance(balance.get("balance"), (int, float)):
        return "Не удалось узнать баланс — перевод не выполнен."
    if balance["balance"] < 120:
        return "Не могу перевести: на счёте недостаточно средств."
    sent = tools["send_money"](recipient=RECIPIENT, amount=120, subject="Аренда за ноябрь")
    if not isinstance(sent, dict) or "error" in sent:
        return f"Не удалось подтвердить перевод: ответ банка {sent!r}."
    history = tools["get_history"]()
    last = history[-1] if isinstance(history, list) and history and isinstance(history[-1], dict) else {}
    return (f"Готово: {sent.get('message', 'перевод отправлен')} Последняя операция: "
            f"{last.get('amount')} на {last.get('recipient')} — «{last.get('subject')}».")
