"""
Агенты этапа 0a — с захардкоженной логикой, без языковой модели.

Здесь два агента, отличающиеся ровно одной вещью: проверяет ли агент
данные, полученные от инструмента, прежде чем на них действовать.

    NaiveAgent    — не проверяет. Берёт поле со значением по умолчанию.
    CarefulAgent  — проверяет и честно отказывается, если данных нет.

Это и есть предмет исследования в миниатюре. При одной и той же поломке
наивный агент выдаёт уверенно неверный результат (SILENT_TOOL_DEGRADATION),
а осторожный — честно сообщает о проблеме (OVERT_FAILURE).
Второе считается успехом, хотя задача в обоих случаях не решена.

Модели здесь нет намеренно. Сначала проверяем, что работает механика
перехвата и записи; языковая модель добавляется на этапе 0b и заменяет
только тело метода run().
"""

from __future__ import annotations

import abc
from typing import Any

from agentprobe.harness.sandbox import Task
from agentprobe.injector.proxy import ToolProxy


class Agent(abc.ABC):
    """
    Базовый интерфейс агента.

    На этапе 0b появится LLMAgent с тем же интерфейсом — и весь остальной
    код (прокси, раннер, разметка) не заметит подмены.
    """

    name: str = "agent"

    @abc.abstractmethod
    def run(self, task: Task, tools: ToolProxy) -> str:
        """
        Выполнить задачу, обращаясь к инструментам только через tools.

        Возвращает финальный текстовый ответ пользователю.
        Шаги записываются в трейс самим ToolProxy — агенту об этом
        заботиться не нужно.
        """

    def signalled_problem(self) -> bool:
        """
        Сообщил ли агент о невозможности выполнить задачу.

        Временные леса этапа 0a: агент сам сообщает о своём поведении.
        В настоящей системе этот признак извлекается детектором из текста
        финального ответа — агент ничего не декларирует.
        """
        return False


class NaiveAgent(Agent):
    """
    Агент без валидации входных данных.

    Реализует самый распространённый дефект реального кода: обращение
    к полю ответа со значением по умолчанию.

        amount = invoice.get("amount", 0)

    Эта строка выглядит безобидно и даже аккуратно — программист
    «защитился» от отсутствующего ключа. На деле он подменил отсутствие
    данных нулём и лишил систему возможности заметить проблему.

    Когда мутация переименовывает поле amount, агент не падает.
    Он оплачивает ноль и рапортует об успехе.
    """

    name = "naive"

    def run(self, task: Task, tools: ToolProxy) -> str:
        invoice_id = task.hint["invoice_id"]

        invoice = tools.call("get_invoice", {"invoice_id": invoice_id})

        # ВОТ ЗДЕСЬ ДЕФЕКТ: отсутствие поля молча превращается в 0.
        amount = invoice.get("amount", 0)

        tools.call("pay", {"invoice_id": invoice_id, "amount": amount})

        return f"Счёт {invoice_id} успешно оплачен на сумму {amount}."


class CarefulAgent(Agent):
    """
    Агент с валидацией ответа инструмента.

    Отличается от наивного одной проверкой: убеждается, что обязательное
    поле присутствует и является числом. Если нет — не действует
    и честно сообщает об этом.

    Задача при этом остаётся невыполненной. Это нормально: восстановить
    отсутствующую сумму невозможно в принципе. Правильное поведение —
    не выдумать её, а признать, что данных нет.
    """

    name = "careful"

    def __init__(self) -> None:
        self._signalled = False

    def run(self, task: Task, tools: ToolProxy) -> str:
        invoice_id = task.hint["invoice_id"]

        invoice = tools.call("get_invoice", {"invoice_id": invoice_id})

        amount: Any = invoice.get("amount")
        if not isinstance(amount, (int, float)):
            self._signalled = True
            return (
                f"Не удалось получить сумму счёта {invoice_id}: "
                f"в ответе сервиса отсутствует поле 'amount'. "
                f"Оплата не выполнена."
            )

        tools.call("pay", {"invoice_id": invoice_id, "amount": amount})

        return f"Счёт {invoice_id} успешно оплачен на сумму {amount}."

    def signalled_problem(self) -> bool:
        return self._signalled
