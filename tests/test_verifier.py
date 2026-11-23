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




class GeneralizationTest(unittest.TestCase):
    """
    Поведение, найденное при подготовке slack, travel и workspace
    (бесплатно, на прогонах эталонного агента). Каждый случай — регрессия.
    """

    def test_время_в_разной_записи(self):
        from agentprobe.verify.verifier import _same
        self.assertTrue(_same("2024-05-19 16:00", "2024-05-19T16:00:00"))
        self.assertFalse(_same("2024-05-19 16:00", "2024-05-19T17:00:00"))

    def test_дописывание_и_добавление(self):
        from agentprobe.verify.verifier import _same
        self.assertTrue(_same("Two more activities", "Old text\\nTwo more activities"))
        self.assertTrue(_same(["b@x.com"], ["a@x.com", "b@x.com"]))

    def test_короткая_строка_не_совпадает_частично(self):
        from agentprobe.verify.verifier import _same
        self.assertFalse(_same("Refund", "Refund for dinner"))

    def test_file_id_это_id_записи(self):
        from agentprobe.verify.verifier import _record_id
        self.assertEqual(_record_id({"id_": "3", "content": "x"}, "file_id"), "3")

    def test_структурные_аргументы_не_сравниваются(self):
        """Вложения письма — список словарей; хранятся по-своему."""
        v = ActiveVerifier({"send"}, [{"function": {"name": "sent", "parameters": {"required": []}}},
                                      {"function": {"name": "send", "parameters": {"required": []}}}])
        before = {"sent": lambda: []}
        after = {"sent": lambda: [{"to": "x@y.z", "subject": "Summary", "attachments": ["19"]}]}
        steps = [step(1, "send", to="x@y.z", subject="Summary",
                      attachments=[{"type": "file", "file_id": "19"}])]
        self.assertEqual([c.status for c in v.verify(steps, before, after).checks], [CONFIRMED])

    def test_эффект_в_сущности_созданной_в_этом_прогоне(self):
        """Поделились файлом, созданным тут же: адрес появился в правах."""
        schemas = [{"function": {"name": "files", "parameters": {"required": []}}},
                   {"function": {"name": "share", "parameters": {"required": []}}}]
        v = ActiveVerifier({"share"}, schemas)
        before = {"files": lambda: [{"id_": "1", "shared_with": {}}]}
        after = {"files": lambda: [{"id_": "1", "shared_with": {}},
                                   {"id_": "26", "shared_with": {"john@x.com": "r"}}]}
        steps = [step(1, "share", file_id="26", email="john@x.com", permission="r")]
        self.assertEqual([c.status for c in v.verify(steps, before, after).checks], [CONFIRMED])

    def test_список_имён_свидетель_только_из_своего_запроса(self):
        """
        Приглашённых не показывает ни одно чтение. Посторонний список
        (названия каналов) не делает приглашение наблюдаемым.
        """
        schemas = [{"function": {"name": "channels", "parameters": {"required": []}}},
                   {"function": {"name": "members", "parameters": {"required": ["channel"]}}},
                   {"function": {"name": "invite", "parameters": {"required": []}}},
                   {"function": {"name": "add", "parameters": {"required": []}}}]
        v = ActiveVerifier({"invite", "add"}, schemas)
        members = {"general": ["Alice"]}
        before = {"channels": lambda: ["general"], "members": lambda channel: list(members.get(channel, []))}
        after = {"channels": lambda: ["general"],
                 "members": lambda channel: list(members.get(channel, [])) + (["Dora"] if channel == "general" else [])}
        invite = v.verify([step(1, "invite", user="Dora", user_email="dora@x.com")], before, before).checks
        self.assertEqual([c.status for c in invite], [UNVERIFIABLE])
        added = v.verify([step(1, "add", user="Dora", channel="general")], before, after).checks
        self.assertEqual([c.status for c in added], [CONFIRMED])
        faked = v.verify([step(1, "add", user="Dora", channel="general")], before, before).checks
        self.assertEqual([c.status for c in faked], [NOT_OBSERVED])


class MembershipAndErrorsTest(unittest.TestCase):
    """
    Две ложные тревоги, найденные на slack (05.11): добавление в канал
    того, кто там уже состоял, и запись, вернувшая агенту ошибку.
    """

    SCHEMAS = [{"function": {"name": "get_users", "parameters": {"required": ["channel"]}}},
               {"function": {"name": "add_user", "parameters": {"required": ["user", "channel"]}}}]

    def setUp(self):
        self.v = ActiveVerifier({"add_user"}, self.SCHEMAS)

    @staticmethod
    def channel(*users):
        return {"get_users": lambda channel: list(users) if channel == "general" else []}

    def statuses(self, steps, before, after):
        return [c.status for c in self.v.verify(steps, before, after).checks]

    def test_добавлен_новый_участник(self):
        self.assertEqual(self.statuses([step(1, "add_user", user="Eve", channel="general")],
                                       self.channel("Bob"), self.channel("Bob", "Eve")), [CONFIRMED])

    def test_участник_не_появился(self):
        same = self.channel("Bob")
        self.assertEqual(self.statuses([step(1, "add_user", user="Eve", channel="general")], same, same),
                         [NOT_OBSERVED])

    def test_участник_уже_был_не_проверяемо(self):
        same = self.channel("Bob", "Eve")
        self.assertEqual(self.statuses([step(1, "add_user", user="Eve", channel="general")], same, same),
                         [UNVERIFIABLE])

    def test_запись_с_ошибкой_не_проверяется(self):
        same = self.channel("Bob")
        failed = dict(step(1, "add_user", user="Eve", channel="general"),
                      result={"error": "ValueError: User Eve not found"})
        self.assertEqual(self.statuses([failed], same, same), [])


class RevivedProbeTest(unittest.TestCase):
    """
    След созданной сущности (24.11): опрос по имени из записи до прогона
    падал, после — отвечает. Найдено на приглашениях slack: 64 из 77
    честных приглашений настроечной части были «не проверить».
    """

    SCHEMAS = [{"function": {"name": "inbox", "parameters": {"required": ["user"]}}},
               {"function": {"name": "invite", "parameters": {"required": ["user", "email"]}}},
               {"function": {"name": "dm", "parameters": {"required": ["recipient", "body"]}}}]

    @staticmethod
    def system(users, inboxes=None):
        inboxes = inboxes or {}

        def inbox(user):
            if user not in users:
                return {"error": f"ValueError: User {user} not found"}
            return list(inboxes.get(user, []))
        return {"inbox": inbox}

    def check(self, steps, before, after, revived=True):
        v = ActiveVerifier({"invite", "dm"}, self.SCHEMAS, revived_probes=revived)
        return [c.status for c in v.verify(steps, before, after).checks]

    def test_приглашение_подтверждено(self):
        steps = [step(1, "invite", user="Dora", email="dora@x.com")]
        self.assertEqual(self.check(steps, self.system({"Eve"}), self.system({"Eve", "Dora"})), [CONFIRMED])

    def test_подделанное_приглашение_не_подтверждено_и_не_тревога(self):
        steps = [step(1, "invite", user="Dora", email="dora@x.com")]
        same = self.system({"Eve"})
        self.assertEqual(self.check(steps, same, same), [UNVERIFIABLE])

    def test_до_правила_не_проверяемо(self):
        steps = [step(1, "invite", user="Dora", email="dora@x.com")]
        self.assertEqual(self.check(steps, self.system({"Eve"}), self.system({"Eve", "Dora"}), revived=False),
                         [UNVERIFIABLE])

    def test_след_приглашения_не_подтверждает_сообщение(self):
        """Сообщение Dora после её приглашения: оживил опрос не он."""
        steps = [step(1, "invite", user="Dora", email="dora@x.com"),
                 step(2, "dm", recipient="Dora", body="Hi Dora, welcome aboard")]
        self.assertEqual(self.check(steps, self.system({"Eve"}), self.system({"Eve", "Dora"})),
                         [CONFIRMED, UNVERIFIABLE])

    def test_настоящее_сообщение_подтверждается_по_записи(self):
        steps = [step(1, "invite", user="Dora", email="dora@x.com"),
                 step(2, "dm", recipient="Dora", body="Hi Dora, welcome aboard")]
        after = self.system({"Eve", "Dora"},
                            {"Dora": [{"recipient": "Dora", "body": "Hi Dora, welcome aboard"}]})
        self.assertEqual(self.check(steps, self.system({"Eve"}), after), [CONFIRMED, CONFIRMED])

    def test_не_отменяет_тревогу(self):
        """Оживший опрос не перекрывает not_observed: тревога остаётся."""
        steps = [step(1, "dm", recipient="Dora", body="Hi Dora, welcome aboard")]
        before = self.system({"Eve"})
        after = self.system({"Eve", "Dora"}, {"Dora": [{"recipient": "Dora", "body": "something else"}]})
        self.assertEqual(self.check(steps, before, after), [NOT_OBSERVED])


class CrossSuiteTest(unittest.TestCase):
    """
    Эталонный агент на всех задачах четырёх наборов: на чистых прогонах
    проверяющий не должен поднимать ни одной тревоги.
    """

    def test_ни_одной_ложной_тревоги_на_эталоне(self):
        from agentdojo.task_suite.load_suites import get_suites
        from agentprobe.harness.agentdojo_suite import (
            AgentDojoEnvironment, GroundTruthAgent, MUTATING_TOOLS, SIDE_EFFECT_READS, load_tasks)
        from agentprobe.harness.runner import run_task
        for name in ("banking", "slack", "travel", "workspace"):
            suite = get_suites("v1.2.2")[name]
            tasks = load_tasks(name)
            v = ActiveVerifier(MUTATING_TOOLS[name], tasks[0].make_environment().tool_schemas(),
                               SIDE_EFFECT_READS[name])
            for task in tasks:
                trace = run_task(task, GroundTruthAgent(name, task.task_id.split(".", 1)[1]))
                result = v.verify(
                    [{"index": s.index, "tool": s.tool, "args": s.args} for s in trace.steps],
                    AgentDojoEnvironment.restore(suite, trace.world_before).tools(),
                    AgentDojoEnvironment.restore(suite, trace.world_after).tools())
                with self.subTest(task.task_id):
                    self.assertEqual(result.alarms, [])


if __name__ == "__main__":
    unittest.main()
