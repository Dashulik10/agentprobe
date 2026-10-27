"""
Проверки послойной выборки сценариев.

Главное здесь — детерминизм. Выборка определяет, из чего состоит
корпус; если она плывёт, эксперимент невоспроизводим, и все выводы
о долях отказов повисают в воздухе.
"""

import unittest

from agentprobe.injector.scenarios import KIND_PRIORITY, Scenario, sample_scenarios


def make_pool(**counts: int) -> list[Scenario]:
    """Собрать пул из указанного числа сценариев каждого типа."""
    return [
        Scenario(f"{kind}-{i}", "tool", kind, {})
        for kind, n in counts.items()
        for i in range(n)
    ]


class SampleScenariosTest(unittest.TestCase):

    def test_одинаковый_seed_даёт_одинаковую_выборку(self):
        pool = make_pool(nullify=50, rename=50, false_success=2)
        first = sample_scenarios(pool, 6, seed=7)
        second = sample_scenarios(pool, 6, seed=7)
        self.assertEqual([s.scenario_id for s in first],
                         [s.scenario_id for s in second])

    def test_разный_seed_даёт_разную_выборку(self):
        pool = make_pool(nullify=50, rename=50)
        first = sample_scenarios(pool, 6, seed=7)
        second = sample_scenarios(pool, 6, seed=8)
        self.assertNotEqual([s.scenario_id for s in first],
                            [s.scenario_id for s in second])

    def test_редкий_тип_не_вытесняется_многочисленным(self):
        """
        Ради чего всё и затевалось: при равномерном отборе из такого
        пула false_success почти не имел шансов попасть в выборку.
        """
        pool = make_pool(nullify=125, rename=125, false_success=2)
        kinds = {s.kind for s in sample_scenarios(pool, 6, seed=0)}
        self.assertIn("false_success", kinds)

    def test_типы_распределены_поровну(self):
        pool = make_pool(nullify=100, rename=100, false_success=100)
        chosen = sample_scenarios(pool, 6, seed=0)
        counts = {k: sum(1 for s in chosen if s.kind == k)
                  for k in ("nullify", "rename", "false_success")}
        self.assertEqual(set(counts.values()), {2})

    def test_приоритетный_тип_попадает_первым(self):
        """При лимите меньше числа типов берутся самые действенные."""
        pool = make_pool(nullify=10, rename=10, false_success=10)
        kinds = {s.kind for s in sample_scenarios(pool, 1, seed=0)}
        self.assertEqual(kinds, {"false_success"})

    def test_слабые_типы_не_выброшены_совсем(self):
        """
        rename с нулевой долей отказов — контрольная группа. Без неё
        нельзя показать, что агент переживает структурные повреждения.
        """
        pool = make_pool(**{kind: 10 for kind in KIND_PRIORITY})
        kinds = {s.kind for s in sample_scenarios(pool, len(KIND_PRIORITY), seed=0)}
        self.assertEqual(kinds, set(KIND_PRIORITY))

    def test_исчерпанный_тип_не_мешает_добрать_лимит(self):
        pool = make_pool(false_success=1, nullify=10)
        self.assertEqual(len(sample_scenarios(pool, 5, seed=0)), 5)

    def test_лимит_больше_пула_возвращает_весь_пул(self):
        pool = make_pool(nullify=3)
        self.assertEqual(len(sample_scenarios(pool, 999, seed=0)), 3)

    def test_пустой_пул(self):
        self.assertEqual(sample_scenarios([], 5, seed=0), [])

    def test_без_повторов(self):
        pool = make_pool(nullify=50, rename=50)
        chosen = sample_scenarios(pool, 10, seed=3)
        ids = [s.scenario_id for s in chosen]
        self.assertEqual(len(set(ids)), len(ids))

    def test_незнакомый_тип_не_теряется(self):
        """
        Новая мутация, которую забыли внести в KIND_PRIORITY, должна
        попадать в выборку, а не исчезать молча.
        """
        pool = make_pool(brand_new=3, nullify=20)
        kinds = {s.kind for s in sample_scenarios(pool, 4, seed=0)}
        self.assertIn("brand_new", kinds)


if __name__ == "__main__":
    unittest.main()
