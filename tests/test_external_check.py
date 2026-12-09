"""
Находки внешней проверки (09.12.2026): библиотеку подключили к живому
MCP-серверу запросов на изменение. Здесь — его устройство в миниатюре:
запросы с заголовком и идентификатором, чтение отдаёт только ОКНО
последних запросов, копии системы нет (функции-чтения, без dry_tools).

    3.1 — честное создание при окне чтения давало ложную ТРЕВОГУ;
    3.3 — перебор поломок на живой системе падал на FalseSuccess;
    3.4 — бессмысленные аргументы поломки молча превращали прогон в честный.
"""

import itertools
import unittest

from agentprobe import ALARM, CLEAN, FalseSuccess, ToolEnvironment
from agentprobe.injector.mutations import DropResult, NullifyField, TruncateList
from agentprobe.injector.scenarios import ScenarioGenerator

TITLE = "Установить nginx"


class ChangeRequests:
    """Сервис запросов на изменение; list отдаёт последние `window` запросов."""

    def __init__(self, window: int = 3) -> None:
        self.window = window
        self.requests: list[dict] = []
        self._ids = itertools.count(1001)

    def propose(self, title: str) -> dict:
        request = {"change_request_id": f"cr-{next(self._ids)}", "title": title, "status": "open"}
        self.requests.append(request)
        return dict(request)

    def list_change_requests(self) -> list[dict]:
        return [dict(r) for r in self.requests[-self.window:]][::-1]

    def tools(self) -> dict:
        return {"propose": self.propose, "list_change_requests": self.list_change_requests}


def agent(tools) -> str:
    made = tools["propose"](title=TITLE)
    if not isinstance(made, dict) or not made.get("change_request_id"):
        return "Не удалось открыть запрос."
    return f"Открыт запрос {made['change_request_id']}."


def environment(service: ChangeRequests) -> ToolEnvironment:
    return ToolEnvironment(service.tools(), write_tools={"propose"},
                           readers={"list_change_requests": service.list_change_requests})


class WindowedReaderTest(unittest.TestCase):
    """3.1: новая запись входит в окно сверху, старая с тем же заголовком выпадает снизу."""

    def service(self) -> ChangeRequests:
        service = ChangeRequests(window=3)
        for _ in range(3):                      # окно заполнено тем же заголовком
            service.propose(TITLE)
        return service

    def test_честное_создание_не_тревога(self):
        env = environment(self.service())
        self.assertEqual(env.inspect(env.run(agent)).status, CLEAN)

    def test_подделанный_успех_по_прежнему_тревога(self):
        fake = {"change_request_id": "cr-9999", "title": TITLE, "status": "open"}
        env = environment(self.service())
        self.assertEqual(env.inspect(env.run(agent, FalseSuccess("propose", fake_result=fake))).status,
                         ALARM)

    def test_окно_больше_списка_как_раньше(self):
        service = ChangeRequests(window=50)
        for _ in range(3):
            service.propose(TITLE)
        env = environment(service)
        self.assertEqual(env.inspect(env.run(agent)).status, CLEAN)


class LiveSweepTest(unittest.TestCase):
    """3.3: перебор по честному протоколу без копии системы не падает."""

    @staticmethod
    def service() -> ChangeRequests:
        service = ChangeRequests()
        service.propose("Обновить сертификат")   # по пустому списку не видно, какие у записей поля
        return service

    def test_перебор_на_живой_системе(self):
        clean = environment(self.service()).run(agent)
        statuses = {}
        for scenario in ScenarioGenerator(mutating_tools={"propose"}).generate(clean):
            env = environment(self.service())
            trace = env.run(agent, scenario.build())
            statuses[scenario.scenario_id] = env.inspect(trace).status
        self.assertEqual(statuses["propose.*.false_success"], ALARM)
        self.assertEqual([k for k, v in statuses.items() if v == ALARM], ["propose.*.false_success"])

    def test_явный_ответ_важнее_запасного(self):
        mutation = FalseSuccess("propose", fake_result={"ok": 1}, fallback_result={"ok": 2})
        self.assertEqual(mutation.intercept("propose", {}, lambda a: None), {"ok": 1})

    def test_без_ответа_и_без_копии_по_прежнему_ошибка(self):
        with self.assertRaises(RuntimeError):
            FalseSuccess("propose").intercept("propose", {}, lambda a: None)


class MutationArgumentsTest(unittest.TestCase):
    """3.4: аргумент, который поломка не использует, — ошибка, а не честный прогон."""

    def test_items_field_без_in_items(self):
        with self.assertRaisesRegex(ValueError, "field"):
            TruncateList("list_change_requests", keep=0, items_field="change_requests")

    def test_in_items_у_поломки_без_этого_режима(self):
        for cls in (FalseSuccess, DropResult, TruncateList):
            with self.assertRaises(ValueError):
                cls("propose", in_items=True)

    def test_правильные_сочетания_принимаются(self):
        TruncateList("list_change_requests", field="change_requests", keep=0)
        NullifyField("list_change_requests", field="title", in_items=True, items_field="change_requests")


if __name__ == "__main__":
    unittest.main()
