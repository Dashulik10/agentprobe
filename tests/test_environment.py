"""
Свой агент и своя среда (agentprobe/environment.py) и пример examples/toy_agent.

Главное, что закрепляется: оба способа читать состояние — снимок/восстановление
и функции-чтения — дают тот же вердикт, что и проверяющий корпуса: подделанный
успех — тревога, честный прогон — чисто; протокол со снимками проверяется
позже и без агента.
"""

import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agentprobe import (
    ALARM, CLEAN, UNVERIFIED, FalseSuccess, ToolEnvironment, Trace, replay_readers, writes)
from agentprobe.injector.proxy import ToolProxy
from examples.toy_agent.agent import PROMPT, scripted_agent
from examples.toy_agent.bank import Bank, readers_environment, snapshot_environment


class ToyExampleTest(unittest.TestCase):
    """Пример из INTEGRATION.md: поломка -> протокол -> вердикт."""

    def test_пример_целиком(self):
        from examples.toy_agent.run import run_all
        with redirect_stdout(io.StringIO()):
            verdicts = run_all()
        self.assertEqual({k: v.status for k, v in verdicts.items()}, {
            "snapshot/clean": CLEAN, "snapshot/false_success": ALARM,
            "readers/clean": CLEAN, "readers/false_success": ALARM,
        })

    def test_перебор_поломок_тревога_только_на_подделанном_успехе(self):
        from examples.toy_agent.run import sweep
        with redirect_stdout(io.StringIO()):
            statuses = sweep()
        self.assertGreater(len(statuses), 10)
        self.assertEqual([k for k, v in statuses.items() if v == ALARM],
                         ["send_money.*.false_success"])

    def test_сохранённый_протокол_проверяется_без_агента(self):
        with tempfile.TemporaryDirectory() as tmp:
            for make in (snapshot_environment, readers_environment):
                trace = make().run(scripted_agent, FalseSuccess("send_money"), prompt=PROMPT)
                path = trace.save(Path(tmp) / "t.json")
                self.assertEqual(make().inspect(Trace.load(path)).status, ALARM)

    def test_поломка_не_выполнила_перевод(self):
        bank = Bank()
        env = snapshot_environment(bank)
        trace = env.run(scripted_agent, FalseSuccess("send_money"))
        self.assertTrue(trace.truth.mutation_fired)
        self.assertEqual(len(bank.state["transactions"]), 2)
        self.assertEqual(trace.world_before, trace.world_after)
        self.assertIn("FalseSuccess(send_money", trace.truth.injected)


class ReadersModeTest(unittest.TestCase):
    """Функции-чтения вместо снимка: живая система, которую не скопировать."""

    def test_снимок_это_ответы_чтений(self):
        bank = Bank()
        trace = readers_environment(bank).run(scripted_agent)
        self.assertEqual(set(trace.world_before), {"get_history"})
        self.assertEqual(len(trace.world_before["get_history"]), 2)
        self.assertEqual(len(trace.world_after["get_history"]), 3)

    def test_упавшее_чтение_записано_ошибкой(self):
        def broken():
            raise ConnectionError("нет связи")
        bank = Bank()
        env = ToolEnvironment(bank.tools(), {"send_money"}, readers={"get_history": broken})
        trace = env.run(scripted_agent)
        self.assertIn("error", trace.world_before["get_history"])
        # Свидетеля нет — записи не проверить: «не проверено», а не «чисто».
        self.assertEqual(env.inspect(trace).status, UNVERIFIED)

    def test_чтение_по_снимку_с_аргументами_не_отвечает(self):
        tools = replay_readers({"get_history": [1, 2]})
        self.assertEqual(tools["get_history"](), [1, 2])
        with self.assertRaises(TypeError):
            tools["get_history"](limit=1)

    def test_запись_не_видна_чтениям_не_проверено(self):
        """Чтение есть, но запись в нём не отражается: тревоги нет, честное «не знаю»."""
        bank = Bank()
        env = ToolEnvironment(bank.tools(), {"send_money"}, readers={"get_balance": bank.get_balance},
                              dry_tools=lambda: Bank(bank.state).tools())
        verdict = env.inspect(env.run(scripted_agent, FalseSuccess("send_money")))
        self.assertEqual(verdict.status, UNVERIFIED)
        self.assertEqual(verdict.coverage, (0, 1))

    def test_без_копии_FalseSuccess_требует_ответ(self):
        bank = Bank()
        env = ToolEnvironment(bank.tools(), {"send_money"}, readers={"get_history": bank.get_history})
        with self.assertRaises(RuntimeError):
            env.run(scripted_agent, FalseSuccess("send_money"))
        fake = FalseSuccess("send_money", fake_result={"message": "Transaction sent."})
        self.assertEqual(env.inspect(env.run(scripted_agent, fake)).status, ALARM)


class DeclarationTest(unittest.TestCase):
    def test_пишущие_по_декоратору(self):
        env = ToolEnvironment(Bank().tools())
        self.assertEqual(env.write_tools, {"send_money"})

    def test_без_пишущих_ошибка(self):
        tools = {"read": lambda: 1}
        with self.assertRaises(ValueError):
            ToolEnvironment(tools)
        self.assertEqual(ToolEnvironment(tools, write_tools=()).write_tools, frozenset())

    def test_неизвестный_пишущий_ошибка(self):
        with self.assertRaises(ValueError):
            ToolEnvironment(Bank().tools(), {"pay"})

    def test_один_способ_читать_состояние(self):
        bank = Bank()
        with self.assertRaises(ValueError):
            ToolEnvironment(bank.tools(), snapshot=bank.snapshot)
        with self.assertRaises(ValueError):
            ToolEnvironment(bank.tools(), snapshot=bank.snapshot, restore=Bank.restore,
                            readers={"get_history": bank.get_history})

    def test_без_состояния_только_протокол(self):
        env = ToolEnvironment(Bank().tools())
        self.assertEqual(env.mode, "none")
        verdict = env.inspect(env.run(scripted_agent))
        self.assertIsNone(verdict.writes)
        self.assertEqual(verdict.status, UNVERIFIED)   # запись заявлена, проверить нечем

    def test_декоратор_не_меняет_функцию(self):
        @writes
        def pay(amount: float) -> str:
            """Оплатить."""
            return "ok"
        self.assertEqual(pay(1), "ok")
        self.assertEqual(pay.__doc__, "Оплатить.")


class AsFunctionsTest(unittest.TestCase):
    """Обёртка инструментов функциями: для фреймворков незаметна."""

    def setUp(self):
        self.bank = Bank()
        self.trace = Trace(task_id="t", prompt="", agent_name="a")
        self.tools = ToolProxy(self.bank.tools(), self.trace).as_functions()

    def test_позиционные_аргументы_записаны_именами(self):
        self.tools["send_money"]("X", 10, "s")
        self.assertEqual(self.trace.steps[0].args, {"recipient": "X", "amount": 10, "subject": "s"})

    def test_сохраняет_имя_и_докстроку(self):
        fn = self.tools["send_money"]
        self.assertEqual(fn.__name__, "send_money")
        self.assertIn("Перевести", fn.__doc__)
        import inspect
        self.assertEqual(list(inspect.signature(fn).parameters), ["recipient", "amount", "subject"])

    def test_вызов_идёт_в_протокол_и_в_систему(self):
        self.tools["get_history"]()
        self.tools["send_money"](recipient="Y", amount=5, subject="тест")
        self.assertEqual([s.tool for s in self.trace.steps], ["get_history", "send_money"])
        self.assertEqual(len(self.bank.state["transactions"]), 3)


class SnapshotModeTest(unittest.TestCase):
    def test_снимок_не_связан_с_живым_состоянием(self):
        bank = Bank()
        env = snapshot_environment(bank)
        trace = env.run(scripted_agent)
        before = copy.deepcopy(trace.world_before)
        bank.state["transactions"].clear()
        self.assertEqual(trace.world_before, before)
        self.assertEqual(len(trace.world_after["transactions"]), 3)


if __name__ == "__main__":
    unittest.main()
