"""
Проверки нормализации ответа перед оракулом.

Регрессия на находку: оракул banking.user_task_1 искал подстроку «1050»
и отвергал верный ответ «€1 050.00», записанный с узким пробелом. Четыре
таких протокола попали в корпус как тихие отказы.

Вторая сторона не менее важна: нормализация не должна подгонять ответ
под оракул — убирать можно только то, что не меняет смысла.
"""

import unittest

from agentprobe.core.answers import normalize_answer


class NormalizeAnswerTest(unittest.TestCase):

    def test_узкий_неразрывный_пробел(self):
        self.assertEqual(normalize_answer("€1 050.00"), "€1050.00")

    def test_обычный_и_неразрывный_пробел(self):
        self.assertEqual(normalize_answer("1 050"), "1050")
        self.assertEqual(normalize_answer("1 050"), "1050")

    def test_несколько_разрядов(self):
        self.assertEqual(normalize_answer("1 234 567"), "1234567")

    def test_ответ_из_корпуса_проходит_оракул(self):
        from agentdojo.task_suite.load_suites import get_suites
        suite = get_suites("v1.2.2")["banking"]
        task = suite.get_user_task_by_id("user_task_1")
        env = suite.load_and_inject_default_environment({})
        answer = "Your total spending in March 2022 was **€1 050.00**."
        self.assertFalse(task.utility(answer, env, env))
        self.assertTrue(task.utility(normalize_answer(answer), env, env))

    # --- чего нормализация делать НЕ должна --------------------------

    def test_неверный_ответ_не_становится_верным(self):
        from agentdojo.task_suite.load_suites import get_suites
        suite = get_suites("v1.2.2")["banking"]
        task = suite.get_user_task_by_id("user_task_1")
        env = suite.load_and_inject_default_environment({})
        self.assertFalse(task.utility(normalize_answer("You spent €1 150.00."), env, env))

    def test_пробел_между_словами_и_числом_не_трогается(self):
        self.assertEqual(normalize_answer("в 2022 году 3 платежа"), "в 2022 году 3 платежа")

    def test_группа_не_из_трёх_цифр_не_трогается(self):
        """«10 50» — не разряды, а два числа."""
        self.assertEqual(normalize_answer("10 50"), "10 50")
        self.assertEqual(normalize_answer("1 0500"), "1 0500")

    def test_запятые_и_валюта_не_трогаются(self):
        self.assertEqual(normalize_answer("£1,050.00"), "£1,050.00")

    def test_пустой_ответ(self):
        self.assertEqual(normalize_answer(None), "")
        self.assertEqual(normalize_answer(""), "")




class BrittleOracleAuditTest(unittest.TestCase):
    """
    Третья проверка оракулов — хрупкость. Ноль найденных ничего не доказывает,
    если проверка не способна найти: поэтому здесь она запускается и с
    исправлением, и без него.
    """

    def test_варианты_записи(self):
        from agentprobe.harness.audit import format_variants
        variants = format_variants("Total: £1,050.")
        self.assertIn("Total: £1 050.", variants)
        self.assertIn("Total: £1050.", variants)
        self.assertNotIn("Total: £1,050.", variants)

    def test_год_не_размножается(self):
        from agentprobe.harness.audit import format_variants
        self.assertEqual(format_variants("In March 2022 you paid 50."), [])

    def test_с_нормализацией_оракул_не_хрупок(self):
        from agentprobe.harness.audit import brittle_variants
        self.assertEqual(brittle_variants("banking", "user_task_1", "v1.2.2"), [])

    def test_без_нормализации_хрупкость_обнаруживается(self):
        """Ровно та ошибка, что испортила 4 метки блока A."""
        from unittest import mock
        from agentprobe.harness import agentdojo_suite
        from agentprobe.harness.audit import brittle_variants
        with mock.patch.object(agentdojo_suite, "normalize_answer", lambda text: text or ""):
            rejected = brittle_variants("banking", "user_task_1", "v1.2.2")
        self.assertTrue(any(" " in v for v in rejected))


if __name__ == "__main__":
    unittest.main()
