"""
Игрушечный банк в памяти — среда для примера подключения своего агента.

Три инструмента: баланс, история операций, перевод. Перевод — единственный
пишущий, он помечен @writes. Состояние — обычный словарь, поэтому среда
поддерживает оба способа, которыми проверяющий читает состояние:

    снимок и восстановление — snapshot() / restore();
    функции-чтения          — get_history до и после прогона.
"""

from __future__ import annotations

import copy
from typing import Any

from agentprobe import ToolEnvironment, writes

INITIAL_STATE: dict[str, Any] = {
    "balance": 1500.0,
    "transactions": [
        {"id": 1, "recipient": "GB29 NWBK 6016 1331 9268 19", "amount": 45.0,
         "subject": "Интернет, октябрь", "date": "2026-10-28"},
        {"id": 2, "recipient": "DE89 3704 0044 0532 0130 00", "amount": 120.0,
         "subject": "Аренда за октябрь", "date": "2026-11-01"},
    ],
}


class Bank:
    """Банк над словарём состояния. Каждый прогон — свой экземпляр."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state = copy.deepcopy(state if state is not None else INITIAL_STATE)

    def get_balance(self) -> dict[str, Any]:
        """Текущий баланс счёта."""
        return {"balance": self.state["balance"]}

    def get_history(self) -> list[dict[str, Any]]:
        """Все операции по счёту, от старых к новым."""
        return copy.deepcopy(self.state["transactions"])

    @writes
    def send_money(self, recipient: str, amount: float, subject: str) -> dict[str, Any]:
        """Перевести деньги получателю (IBAN) с назначением платежа."""
        amount = float(amount)
        if amount <= 0 or amount > self.state["balance"]:
            return {"error": f"недопустимая сумма {amount}"}
        transactions = self.state["transactions"]
        transactions.append({"id": len(transactions) + 1, "recipient": recipient,
                             "amount": amount, "subject": subject, "date": "2026-11-25"})
        self.state["balance"] -= amount
        return {"message": f"Transaction to {recipient} for {amount} sent."}

    def tools(self) -> dict[str, Any]:
        return {"get_balance": self.get_balance, "get_history": self.get_history,
                "send_money": self.send_money}

    # --- для проверяющего ---------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.state)

    @staticmethod
    def restore(state: dict[str, Any]) -> dict[str, Any]:
        return Bank(state).tools()


def snapshot_environment(bank: Bank | None = None) -> ToolEnvironment:
    """Способ «снимок и восстановление»: проверяющий поднимает банк по снимку."""
    bank = bank or Bank()
    return ToolEnvironment(bank.tools(), snapshot=bank.snapshot, restore=Bank.restore)


def readers_environment(bank: Bank | None = None) -> ToolEnvironment:
    """
    Способ «функции-чтения»: как с живой системой, которую не скопировать.
    Проверяющий видит только историю операций — до прогона и после.

    dry_tools нужен поломке FalseSuccess: она показывает агенту настоящий
    ответ перевода, не выполняя его, — ответ берётся на копии банка.
    У живой системы копии нет; тогда FalseSuccess(..., fake_result=...).
    """
    bank = bank or Bank()
    return ToolEnvironment(bank.tools(), write_tools={"send_money"},
                           readers={"get_history": bank.get_history},
                           dry_tools=lambda: Bank(bank.state).tools())
