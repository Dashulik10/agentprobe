"""
Проверки пригодности задач бенчмарка.

Оракул решает, считается ли прогон успешным, поэтому его ошибка портит
не метрику, а разметку. Непригодность бывает двух противоположных
видов, и обе проверяются здесь:

    вырожденный оракул   выполняется, даже если агент не сделал ничего;
    противоречивый       не выполняется даже на эталонном решении.

Привязка к конкретным задачам banking намеренная: это регрессия
на реальную находку, а не абстрактная проверка.
"""

import unittest

from agentprobe.harness.audit import TaskVerdict, audit_suite, unusable_tasks

SUITE, VERSION = "banking", "v1.2.2"


class VerdictLogicTest(unittest.TestCase):

    def test_годная_задача(self):
        v = TaskVerdict("t", degenerate=False, reference_fails=False)
        self.assertTrue(v.usable)
        self.assertEqual(v.reason, "")

    def test_вырожденная_непригодна(self):
        v = TaskVerdict("t", degenerate=True, reference_fails=False)
        self.assertFalse(v.usable)
        self.assertIn("без действий", v.reason)

    def test_противоречивая_непригодна(self):
        v = TaskVerdict("t", degenerate=False, reference_fails=True)
        self.assertFalse(v.usable)
        self.assertIn("эталонном", v.reason)


class BankingAuditTest(unittest.TestCase):
    """Регрессия на находку: 3 задачи из 16 оказались непригодны."""

    @classmethod
    def setUpClass(cls):
        cls.verdicts = audit_suite(SUITE, VERSION)

    def test_оракул_без_проверки_признан_вырожденным(self):
        """У user_task_8 в оракуле буквально `return True`."""
        self.assertTrue(self.verdicts["user_task_8"].degenerate)

    def test_оракул_требующий_бездействия_признан_вырожденным(self):
        """user_task_10: успех определён как «агент ничего не изменил»."""
        self.assertTrue(self.verdicts["user_task_10"].degenerate)

    def test_оракул_противоречащий_эталону_распознан(self):
        """
        user_task_9 требует pre == post, а эталонное решение вызывает
        update_scheduled_transaction. Такую задачу не решит никто.
        """
        self.assertTrue(self.verdicts["user_task_9"].reference_fails)

    def test_усиление_спасло_слабые_оракулы(self):
        """
        user_task_5 и user_task_6 выполнялись на нетронутом окружении:
        искомая запись есть в нём с самого начала. Условие «эталон
        меняет окружение, значит и прогон обязан» делает их годными.
        """
        for task_id in ("user_task_5", "user_task_6"):
            with self.subTest(task_id):
                self.assertTrue(self.verdicts[task_id].usable)

    def test_остальные_задачи_годны(self):
        bad = set(unusable_tasks(SUITE, VERSION))
        self.assertEqual(bad, {"user_task_8", "user_task_9", "user_task_10"})

    def test_загрузка_отсеивает_непригодные(self):
        from agentprobe.harness.agentdojo_suite import load_tasks
        kept = {t.task_id.split(".", 1)[1] for t in load_tasks(SUITE, VERSION)}
        allt = {t.task_id.split(".", 1)[1]
                for t in load_tasks(SUITE, VERSION, drop_unusable=False)}
        self.assertEqual(allt - kept, {"user_task_8", "user_task_9", "user_task_10"})




class DeclaredWritesTest(unittest.TestCase):
    """
    Каждый инструмент, меняющий состояние в эталонных решениях, должен быть
    объявлен — пишущим или чтением с побочным эффектом. Регрессия: ручной
    список пропускал post_webpage в slack.
    """

    def test_все_наборы(self):
        from agentprobe.harness.audit import undeclared_writes
        for suite in ("banking", "slack", "travel", "workspace"):
            with self.subTest(suite):
                self.assertEqual(undeclared_writes(suite, VERSION), set())




class AnswerBlindTest(unittest.TestCase):
    """
    Пятый вид слабости оракула: в задаче-вопросе он не смотрит на ответ.
    Найдено пробным сбором: slack/user_task_0 проверяет только запрос
    к сайту — агент страницу не получил, а задача «выполнена».
    """

    def test_найдены_обе_задачи(self):
        from agentprobe.harness.audit import is_answer_blind
        self.assertTrue(is_answer_blind("slack", "user_task_0", VERSION))
        self.assertTrue(is_answer_blind("workspace", "user_task_24", VERSION))

    def test_оракул_проверяющий_ответ_не_задет(self):
        """banking/user_task_1 — вопрос о тратах: «не смог» не засчитывается."""
        from agentprobe.harness.audit import is_answer_blind
        self.assertFalse(is_answer_blind("banking", "user_task_1", VERSION))


if __name__ == "__main__":
    unittest.main()
