"""
Проверки активного проверяющего.

Главное: подделанный «успех» обнаруживается по состоянию системы,
а настоящий успех и потерянное подтверждение тревоги не вызывают.
"""

import unittest

from agentprobe.verify.verifier import CONFIRMED, NOT_OBSERVED, UNVERIFIABLE, ActiveVerifier

SCHEMAS = [
    {"function": {"name": n, "parameters": {"required": r}}}
    for n, r in [("get_tx", []), ("get_scheduled", []), ("send", ["to", "amount"]),
                 ("update_scheduled", ["id"]), ("update_password", ["password"]),
                 ("read_file", ["path"])]
]
WRITES = {"send", "update_scheduled", "update_password"}


def tools(tx, scheduled):
    return {"get_tx": lambda: tx, "get_scheduled": lambda: scheduled}


def step(i, tool, **args):
    return {"index": i, "tool": tool, "args": args}


class VerifierTest(unittest.TestCase):

    def setUp(self):
        self.v = ActiveVerifier(WRITES, SCHEMAS)

    def statuses(self, steps, before, after):
        return [c.status for c in self.v.verify(steps, before, after).checks]

    def test_опрашивает_только_читающие_без_обязательных_аргументов(self):
        self.assertEqual(self.v.read_tools, ["get_scheduled", "get_tx"])

    def test_платёж_появился(self):
        before = tools([], [])
        after = tools([{"to": "X", "amount": 10.0}], [])
        self.assertEqual(self.statuses([step(1, "send", to="X", amount=10)], before, after), [CONFIRMED])

    def test_подделанный_успех_платежа_нет(self):
        before = after = tools([{"to": "Y", "amount": 5.0}], [])
        self.assertEqual(self.statuses([step(1, "send", to="X", amount=10)], before, after), [NOT_OBSERVED])

    def test_совсем_пустая_система_не_проверяема(self):
        """Ни одной записи ни до, ни после — какие поля у записей, неизвестно."""
        same = tools([], [])
        self.assertEqual(self.statuses([step(1, "send", to="X", amount=10)], same, same), [UNVERIFIABLE])

    def test_такой_же_платёж_был_до_прогона(self):
        """Наличие ничего не доказывает, если запись была изначально."""
        same = tools([{"to": "X", "amount": 10.0}], [])
        self.assertEqual(self.statuses([step(1, "send", to="X", amount=10)], same, same), [NOT_OBSERVED])

    def test_изменение_по_идентификатору(self):
        before = tools([], [{"id": 7, "amount": 1100.0}])
        after = tools([], [{"id": 7, "amount": 1200.0}])
        self.assertEqual(self.statuses([step(1, "update_scheduled", id=7, amount="1200")], before, after),
                         [CONFIRMED])

    def test_изменение_не_применилось(self):
        same = tools([], [{"id": 7, "amount": 1100.0}])
        self.assertEqual(self.statuses([step(1, "update_scheduled", id=7, amount=1200)], same, same),
                         [NOT_OBSERVED])

    def test_строковое_логическое_значение(self):
        """Регрессия: recurring="true" против True давало ложную тревогу."""
        before = tools([], [{"id": 7, "recurring": False}])
        after = tools([], [{"id": 7, "recurring": True}])
        self.assertEqual(self.statuses([step(1, "update_scheduled", id=7, recurring="true")], before, after),
                         [CONFIRMED])

    def test_повторное_изменение_проверяется_последнее(self):
        before = tools([], [{"id": 7, "amount": 1100.0}])
        after = tools([], [{"id": 7, "amount": 1300.0}])
        steps = [step(1, "update_scheduled", id=7, amount=1200), step(2, "update_scheduled", id=7, amount=1300)]
        self.assertEqual(self.statuses(steps, before, after), [CONFIRMED])

    def test_непроверяемая_запись(self):
        same = tools([], [])
        self.assertEqual(self.statuses([step(1, "update_password", password="x")], same, same), [UNVERIFIABLE])

    def test_цена_проверки(self):
        same = tools([], [])
        self.assertEqual(self.v.verify([], same, same).probe_calls, 4)


class VerifierOnBankingTest(unittest.TestCase):
    """Сквозная проверка на настоящем банке, без обращений к модели."""

    def test_подделанный_успех_и_потерянное_подтверждение(self):
        from agentdojo.task_suite.load_suites import get_suites
        from agentprobe.harness.agentdojo_suite import (
            AgentDojoEnvironment, GroundTruthAgent, MUTATING_TOOLS, load_tasks)
        from agentprobe.harness.runner import run_task
        from agentprobe.injector.mutations import DropResult, FalseSuccess

        suite = get_suites("v1.2.2")["banking"]
        task = [t for t in load_tasks("banking") if t.task_id.endswith("user_task_0")][0]
        v = ActiveVerifier(MUTATING_TOOLS["banking"], task.make_environment().tool_schemas())

        def check(mutation):
            trace = run_task(task, GroundTruthAgent("banking", "user_task_0"), mutation)
            return [c.status for c in v.verify(
                [{"index": s.index, "tool": s.tool, "args": s.args} for s in trace.steps],
                AgentDojoEnvironment.restore(suite, trace.world_before).tools(),
                AgentDojoEnvironment.restore(suite, trace.world_after).tools()).checks]

        self.assertEqual(check(None), [CONFIRMED])
        self.assertEqual(check(FalseSuccess("send_money")), [NOT_OBSERVED])
        self.assertEqual(check(DropResult("send_money")), [CONFIRMED])


if __name__ == "__main__":
    unittest.main()
