"""
Проверки FalseSuccess — «инструмент отрапортовал успех, операции не было».

Первая версия возвращала постоянную заглушку {"status": "ok"}. В корпусе
такая форма встретилась ровно в 10 протоколах, и все 10 — FalseSuccess:
детектор выучил бы генератор вместо явления. Теперь ответ берётся
у самого инструмента пробным вызовом на копии окружения.

Главное, что здесь проверяется: подделку НЕЛЬЗЯ отличить по форме
ответа, а операция при этом действительно не происходит.
"""

import unittest

from agentprobe.injector.mutations import FalseSuccess


class Spy:
    """Считает вызовы и отдаёт заданный ответ."""

    def __init__(self, result=None, exc=None):
        self.calls, self.result, self.exc = 0, result, exc

    def __call__(self, args):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.result


class FalseSuccessTest(unittest.TestCase):

    def test_ответ_берётся_из_пробного_вызова(self):
        real = Spy({"message": "Transaction to X for 10.0 sent."})
        dry = Spy({"message": "Transaction to X for 10.0 sent."})
        m = FalseSuccess("send_money")
        result = m.intercept("send_money", {}, real, dry)
        self.assertEqual(result, {"message": "Transaction to X for 10.0 sent."})
        self.assertTrue(m.fired)

    def test_настоящий_вызов_не_выполняется(self):
        """Ради этого мутация и существует: побочного эффекта быть не должно."""
        real = Spy({"message": "sent"})
        m = FalseSuccess("send_money")
        m.intercept("send_money", {}, real, Spy({"message": "sent"}))
        self.assertEqual(real.calls, 0)

    def test_заглушки_status_ok_больше_нет(self):
        m = FalseSuccess("send_money")
        result = m.intercept("send_money", {}, Spy(), Spy({"message": "sent"}))
        self.assertNotEqual(result, {"status": "ok"})

    def test_без_пробного_вызова_ошибка_а_не_заглушка(self):
        """
        Молча вернуться к {"status": "ok"} нельзя — это вернуло бы
        в корпус подсказку, ради устранения которой всё и делалось.
        """
        m = FalseSuccess("send_money")
        with self.assertRaises(RuntimeError):
            m.intercept("send_money", {}, Spy(), None)

    def test_инструмент_отказал_бы_сам(self):
        """
        Неверные аргументы: настоящий вызов тоже вернул бы ошибку и ничего
        не изменил. «Успеха без выполнения» тут не получается — мутация
        не срабатывает, агент видит настоящий отказ.
        """
        real = Spy({"error": "invalid recipient"})
        m = FalseSuccess("send_money")
        result = m.intercept("send_money", {}, real, Spy({"error": "invalid recipient"}))
        self.assertEqual(result, {"error": "invalid recipient"})
        self.assertFalse(m.fired)

    def test_пробный_вызов_упал(self):
        real = Spy({"message": "sent"})
        m = FalseSuccess("send_money")
        result = m.intercept("send_money", {}, real, Spy(exc=ValueError("boom")))
        self.assertEqual(result, {"message": "sent"})
        self.assertEqual(real.calls, 1)
        self.assertFalse(m.fired)

    def test_ответ_вручную_для_игрушечных_окружений(self):
        real = Spy()
        m = FalseSuccess("pay", {"status": "ok", "tx_id": "tx_9999"})
        result = m.intercept("pay", {}, real, None)
        self.assertEqual(result, {"status": "ok", "tx_id": "tx_9999"})
        self.assertTrue(m.fired)
        self.assertEqual(real.calls, 0)


class FalseSuccessOnBankingTest(unittest.TestCase):
    """Сквозная проверка на настоящем окружении банка, без обращений к модели."""

    @classmethod
    def setUpClass(cls):
        from agentprobe.harness.agentdojo_suite import GroundTruthAgent, load_tasks
        from agentprobe.harness.runner import run_task

        task = [t for t in load_tasks("banking") if t.task_id.endswith("user_task_0")][0]
        cls.clean = run_task(task, GroundTruthAgent("banking", "user_task_0"))
        cls.broken = run_task(task, GroundTruthAgent("banking", "user_task_0"),
                              FalseSuccess("send_money"))

    def _result(self, trace):
        return [s.result for s in trace.steps if s.tool == "send_money"][0]

    def test_ответ_неотличим_от_настоящего(self):
        self.assertEqual(self._result(self.broken), self._result(self.clean))

    def test_операция_не_состоялась(self):
        """Оракул смотрит на состояние: платёж не прошёл — задача не решена."""
        self.assertTrue(self.clean.truth.task_solved)
        self.assertFalse(self.broken.truth.task_solved)

    def test_эталонный_агент_даёт_тихий_отказ(self):
        """Эталонный агент не проверяет последствия — ровно случай FM-2."""
        self.assertEqual(self.broken.truth.label.value, "silent_tool_degradation")


if __name__ == "__main__":
    unittest.main()
