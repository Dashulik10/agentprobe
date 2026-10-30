"""
Проверки: генератор сценариев не оставляет собственной подписи.

Принцип: если по данным можно узнать, КАКОЙ мутацией их испортили,
детектор выучит именно это — генератор, а не явление. Первый корпус
нёс четыре такие подписи, и каждая проверяется здесь:

    FalseSuccess  {"status": "ok"} вместо настоящего ответа инструмента
                  (проверяется в test_false_success.py);
    StaleValue    дата меняла формат: 2022-02-12 -> 2021-12-02T00:00:00;
    StaleValue    устаревал идентификатор: id 1 -> 1.5;
    RenameField   однословное поле получало суффикс: city -> city_v2.

Плюс скоррелированная выборка: одно зерно на все задачи давало
одинаковую перестановку, и все 11 задач выбирали stale_value по id.
"""

import unittest

from agentprobe.injector.scenarios import (
    Scenario,
    _shift_timestamp,
    _stale_number,
    _to_camel_case,
    sample_scenarios,
)


class TimestampFormatTest(unittest.TestCase):
    """Устаревшая метка обязана быть в том же формате, что и исходная."""

    def test_дата_остаётся_датой(self):
        self.assertEqual(_shift_timestamp("2022-02-12"), "2022-01-13")

    def test_дата_время_с_разделителем_T(self):
        self.assertEqual(_shift_timestamp("2022-02-12T10:30:00"), "2022-01-13T10:30:00")

    def test_разделитель_пробел_сохраняется(self):
        self.assertEqual(_shift_timestamp("2022-02-12 10:30:00"), "2022-01-13 10:30:00")

    def test_обозначение_utc_сохраняется(self):
        self.assertEqual(_shift_timestamp("2022-02-12T10:30:00Z"), "2022-01-13T10:30:00Z")

    def test_неразбираемая_метка_не_даёт_сценария(self):
        """Метку другого формата подставлять нельзя — это ложная улика."""
        self.assertIsNone(_shift_timestamp("вчера"))
        self.assertIsNone(_shift_timestamp(None))
        self.assertIsNone(_shift_timestamp(1644624000))


class StaleNumberTest(unittest.TestCase):

    def test_целое_остаётся_целым(self):
        result = _stale_number(4)
        self.assertIsInstance(result, int)
        self.assertNotEqual(result, 4)

    def test_малое_целое_всё_равно_меняется(self):
        """1 × 1.5 округляется в 2, 0 × 1.5 — в 0; во втором случае +1."""
        self.assertNotEqual(_stale_number(0), 0)

    def test_дробное_остаётся_дробным(self):
        self.assertEqual(_stale_number(100.0), 150.0)
        self.assertIsInstance(_stale_number(100.0), float)


class RenameTest(unittest.TestCase):

    def test_snake_в_camel(self):
        self.assertEqual(_to_camel_case("first_name"), "firstName")

    def test_однословное_без_суффикса(self):
        for name in ("city", "message", "amount"):
            with self.subTest(name):
                renamed = _to_camel_case(name)
                self.assertNotIn("_v2", renamed)
                self.assertNotEqual(renamed, name)
                self.assertEqual(renamed.lower(), name.lower())

    def test_уже_с_заглавной(self):
        self.assertEqual(_to_camel_case("City"), "city")

    def test_первый_символ_не_буква(self):
        self.assertNotEqual(_to_camel_case("1st"), "1st")


class GeneratorOnBankingTest(unittest.TestCase):
    """Сквозная проверка на настоящем пуле сценариев banking."""

    @classmethod
    def setUpClass(cls):
        from agentprobe.harness.agentdojo_suite import (
            GroundTruthAgent, load_tasks, mutating_tools)
        from agentprobe.harness.runner import run_task
        from agentprobe.injector.scenarios import ScenarioGenerator

        gen = ScenarioGenerator(mutating_tools=mutating_tools("banking"))
        cls.pools = {}
        for task in load_tasks("banking"):
            trace = run_task(task, GroundTruthAgent("banking", task.task_id.split(".", 1)[1]))
            cls.pools[task.task_id] = gen.generate(trace)

    def all_of(self, kind):
        return [s for pool in self.pools.values() for s in pool if s.kind == kind]

    def test_идентификаторы_не_устаревают(self):
        from agentprobe.injector.scenarios import _looks_like_id
        for s in self.all_of("stale_value"):
            with self.subTest(s.scenario_id):
                self.assertFalse(_looks_like_id(s.params["field"]))

    def test_устаревание_сохраняет_формат_даты(self):
        for s in self.all_of("stale_value"):
            with self.subTest(s.scenario_id):
                self.assertEqual(len(s.params["stale_timestamp"]), len("2022-02-12"))

    def test_нет_суффикса_v2(self):
        for s in self.all_of("rename"):
            with self.subTest(s.scenario_id):
                self.assertFalse(s.params["new_field"].endswith("_v2"))


class SamplerDecorrelationTest(unittest.TestCase):

    @staticmethod
    def pool():
        return [Scenario(f"{k}-{i}", "t", k, {})
                for k in ("nullify", "rename", "stale_value") for i in range(2)]

    def test_разные_задачи_выбирают_по_разному(self):
        """
        Регрессия: с одним зерном на все задачи выбор совпадал у всех.
        Из 20 ключей хотя бы два обязаны выбрать разное.
        """
        choices = {tuple(s.scenario_id for s in sample_scenarios(self.pool(), 3, seed=0, key=f"task_{i}"))
                   for i in range(20)}
        self.assertGreater(len(choices), 1)

    def test_один_ключ_детерминирован(self):
        a = sample_scenarios(self.pool(), 3, seed=0, key="task_1")
        b = sample_scenarios(self.pool(), 3, seed=0, key="task_1")
        self.assertEqual([s.scenario_id for s in a], [s.scenario_id for s in b])

    def test_изменение_одного_типа_не_трогает_другие(self):
        """
        Исправление одной мутации не должно перетасовывать весь план.
        Убираем вариант stale_value — выбор по nullify и rename прежний.
        """
        full = self.pool()
        reduced = [s for s in full if s.scenario_id != "stale_value-1"]
        pick = lambda pool: {s.scenario_id for s in sample_scenarios(pool, 3, seed=0, key="k")
                             if s.kind != "stale_value"}
        self.assertEqual(pick(full), pick(reduced))


if __name__ == "__main__":
    unittest.main()
