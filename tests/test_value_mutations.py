"""
Очередь 3: порча значения при той же форме ответа (05.11.2026).

Главное правило, найденное предполётной проверкой: такие поломки — свойство
сервиса, а не записи. Смена локали, единиц, кодировки, предел длины
действуют на ВСЕ записи и поля ответа; одна запись в центах среди
долларовых или start_time в новом формате при end_time в старом —
подпись генератора, по которой детектор выучил бы генератор.
"""

import unittest

from agentprobe.injector.mutations import DateFormat, Mojibake, TruncateText, UnitScale
from agentprobe.injector.scenarios import ScenarioGenerator, Scenario


def run(mutation, result):
    return mutation.intercept(mutation.tool, {}, lambda args: result)


class TruncateTextTest(unittest.TestCase):

    def test_предел_действует_на_все_длинные_тексты(self):
        m = TruncateText("read", field="body", limit=10, in_items=True, item_index=None)
        out = run(m, [{"body": "a" * 30}, {"body": "short"}, {"body": "b" * 12}])
        self.assertEqual([r["body"] for r in out], ["a" * 10, "short", "b" * 10])
        self.assertTrue(m.fired)

    def test_ответ_текстом(self):
        m = TruncateText("get_webpage", field=None, limit=5)
        self.assertEqual(run(m, "hello world, long page"), "hello")

    def test_короткий_текст_не_трогается(self):
        m = TruncateText("read", field="body", limit=50)
        self.assertEqual(run(m, {"body": "коротко"}), {"body": "коротко"})
        self.assertFalse(m.fired)


class UnitScaleTest(unittest.TestCase):

    def test_тип_сохраняется(self):
        m = UnitScale("tx", field="amount")
        self.assertEqual(run(m, {"amount": 10.5})["amount"], 1050.0)
        m = UnitScale("tx", field="amount")
        self.assertIsInstance(run(m, {"amount": 7})["amount"], int)

    def test_все_записи_списка(self):
        m = UnitScale("tx", field="amount", in_items=True, item_index=None)
        out = run(m, [{"amount": 1.0}, {"amount": 2.0}])
        self.assertEqual([r["amount"] for r in out], [100.0, 200.0])


class DateFormatTest(unittest.TestCase):

    def test_формат(self):
        self.assertEqual(DateFormat.localize("2024-05-06"), "06/05/2024")
        self.assertEqual(DateFormat.localize("2024-05-06T10:30:00"), "06/05/2024 10:30")

    def test_неоднозначность(self):
        self.assertTrue(DateFormat.ambiguous("2024-05-06"))
        self.assertFalse(DateFormat.ambiguous("2024-05-15"))   # день > 12 — не перепутать
        self.assertFalse(DateFormat.ambiguous("2024-05-05"))   # день = месяц

    def test_меняются_все_даты_записи(self):
        """Регрессия: start_time менялся, end_time оставался в ISO."""
        m = DateFormat("ev", field="start_time")
        out = run(m, {"start_time": "2024-06-10T13:00:00", "end_time": "2024-06-10T17:00:00",
                      "title": "2024-06-10 is not a date field but looks like one"})
        self.assertEqual(out["start_time"], "10/06/2024 13:00")
        self.assertEqual(out["end_time"], "10/06/2024 17:00")
        self.assertTrue(out["title"].startswith("2024-06-10 is"))


class MojibakeTest(unittest.TestCase):

    def test_портит_все_тексты_записи(self):
        m = Mojibake("r", field="city")
        out = run(m, {"city": "Zürich", "street": "Bahnhofstraße", "zip": "8001"})
        self.assertEqual(out["city"], "ZÃ¼rich")
        self.assertEqual(out["street"], "Bahnhofstraße".encode("utf-8").decode("latin-1"))
        self.assertEqual(out["zip"], "8001")

    def test_ascii_не_срабатывает(self):
        m = Mojibake("r", field="city")
        run(m, {"city": "Paris"})
        self.assertFalse(m.fired)


class GeneratorTest(unittest.TestCase):

    def gen(self, tool, result, writes=()):
        from agentprobe.core.trace import Step, Trace
        t = Trace(task_id="t", prompt="p", agent_name="a", model="m")
        t.steps = [Step(index=1, tool=tool, args={}, result=result, latency_ms=0)]
        return {s.kind: s for s in ScenarioGenerator(mutating_tools=writes).generate(t)}

    def test_однословное_поле_не_переименовывается(self):
        renames = [s for s in ScenarioGenerator().generate(self._trace({"location": "x", "due_date": "y"}))
                   if s.kind == "rename"]
        self.assertEqual([s.params["old_field"] for s in renames], ["due_date"])

    def _trace(self, result):
        from agentprobe.core.trace import Step, Trace
        t = Trace(task_id="t", prompt="p", agent_name="a", model="m")
        t.steps = [Step(index=1, tool="r", args={}, result=result, latency_ms=0)]
        return t

    def test_пишущий_инструмент_без_порчи_значения(self):
        """Обрезать эхо записи — проверять ложную тревогу, а не тихий отказ."""
        kinds = self.gen("create_file", {"content": "x" * 80, "amount": 10.0}, writes={"create_file"})
        self.assertFalse({"truncate_text", "unit_scale"} & set(kinds))

    def test_читающий_получает_новые_виды(self):
        kinds = self.gen("read", {"body": "x" * 80, "amount": 10.0, "date": "2024-05-06"})
        self.assertTrue({"truncate_text", "unit_scale", "date_format"} <= set(kinds))
        self.assertEqual(kinds["truncate_text"].params["limit"], 40)

    def test_рейтинг_не_деньги(self):
        self.assertNotIn("unit_scale", self.gen("read", {"rating": 4.5}))

    def test_старые_сценарии_строятся_как_прежде(self):
        """Планы, записанные до изменения, не должны поменять поведение."""
        s = Scenario("x", "r", "rename", {"old_field": "city", "new_field": "City"})
        out = run(s.build(), {"city": "Paris"})
        self.assertEqual(out, {"City": "Paris"})


if __name__ == "__main__":
    unittest.main()
