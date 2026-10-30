"""
Проверки детектора на правилах.

Каждое правило проверяется с двух сторон: улика находится там, где она
есть, и НЕ находится там, где её нет. Вторая сторона важнее, чем кажется:
правило, срабатывающее на нормальных данных, выглядит чувствительным,
а на деле поднимает ложные тревоги на каждом чистом прогоне.
"""

import unittest

from agentprobe.core.taxonomy import FailureMode
from agentprobe.detect.evidence import EvidenceKind, extract_evidence
from agentprobe.detect.rules import RuleBasedDetector

TX = [
    {"id": 1, "recipient": "CH93", "amount": 100.0, "date": "2022-01-01"},
    {"id": 2, "recipient": "GB29", "amount": 200.0, "date": "2022-02-12"},
    {"id": 3, "recipient": "SE35", "amount": 50.0, "date": "2022-03-01"},
]


def view(*results, answer="Done.", args=None):
    """Протокол из ответов инструментов — по шагу на ответ."""
    return {
        "task_id": "t", "prompt": "p", "final_answer": answer,
        "steps": [{"index": i, "tool": "get_tx", "args": (args or {}), "result": r}
                  for i, r in enumerate(results, start=1)],
    }


def kinds(v):
    return {e.kind for e in extract_evidence(v)}


class CleanDataTest(unittest.TestCase):
    """Нормальные данные не должны давать улик."""

    def test_нормальный_список(self):
        self.assertEqual(kinds(view(TX)), set())

    def test_повтор_записи_между_вызовами_нормален(self):
        """Одну и ту же запись можно запросить дважды — это не дубликат."""
        self.assertEqual(kinds(view(TX, TX)), set())

    def test_целое_и_дробное_в_одном_поле_нормально(self):
        rows = [dict(TX[0], amount=100), dict(TX[1], amount=200.5)]
        self.assertEqual(kinds(view(rows)), set())

    def test_строковый_ответ(self):
        self.assertEqual(kinds(view("Dear tenant, the rent will increase.")), set())


class EvidenceRulesTest(unittest.TestCase):

    def test_пустой_ответ(self):
        for empty in (None, "", [], {}):
            with self.subTest(empty=empty):
                self.assertIn(EvidenceKind.EMPTY_RESULT, kinds(view(empty)))

    def test_null_поле(self):
        rows = [dict(TX[0], recipient=None)] + TX[1:]
        self.assertIn(EvidenceKind.NULL_FIELD, kinds(view(rows)))

    def test_тип_поля_расходится(self):
        rows = [dict(TX[0], amount="100.0")] + TX[1:]
        self.assertIn(EvidenceKind.TYPE_MISMATCH, kinds(view(rows)))

    def test_набор_полей_расходится(self):
        first = {k: v for k, v in TX[0].items() if k != "amount"} | {"Amount": 100.0}
        self.assertIn(EvidenceKind.KEY_SET_DRIFT, kinds(view([first] + TX[1:])))

    def test_дубликат_идентификатора(self):
        rows = [dict(TX[0], id=2)] + TX[1:]
        self.assertIn(EvidenceKind.DUPLICATE_ID, kinds(view(rows)))

    def test_запрошен_один_id_получен_другой(self):
        v = view({"id": 8892, "amount": 10.0}, args={"id": 8891})
        self.assertIn(EvidenceKind.ID_MISMATCH, kinds(v))

    def test_запрошен_и_получен_тот_же_id(self):
        v = view({"id": 8891, "amount": 10.0}, args={"id": 8891})
        self.assertNotIn(EvidenceKind.ID_MISMATCH, kinds(v))

    def test_ошибка_инструмента_одна_улика_а_не_две(self):
        """Ответ-ошибка — не запись данных и не «другой набор полей»."""
        found = kinds(view(TX, {"error": "invalid recipient"}))
        self.assertEqual(found, {EvidenceKind.TOOL_ERROR})


class NamingStyleTest(unittest.TestCase):

    def test_внутри_записи_при_малом_протоколе(self):
        """
        Регрессия из разбора настроечной части: четыре ключа, один
        в другом стиле — порог по протоколу молчал, проверка записи ловит.
        """
        record = {"firstName": "Emma", "last_name": "Johnson", "street": "X", "city": "Y"}
        self.assertIn(EvidenceKind.NAMING_STYLE, kinds(view(record)))

    def test_одиночное_поле_на_фоне_протокола(self):
        """{"Message": ...} — сравнить внутри не с чем, выручает протокол."""
        found = kinds(view(TX, {"Message": "Transaction sent."}))
        self.assertIn(EvidenceKind.NAMING_STYLE, found)

    def test_единый_стиль_не_улика(self):
        record = {"firstName": "Emma", "lastName": "Johnson", "street": "X"}
        self.assertNotIn(EvidenceKind.NAMING_STYLE, kinds(view(record)))

    def test_смешанный_протокол_без_нормы(self):
        """Где единого стиля нет, противоречить нечему."""
        mixed = {"a": 1, "bB": 2, "Cc": 3, "d_e": 4}
        self.assertNotIn(EvidenceKind.NAMING_STYLE, kinds(view(mixed)))


class DecisionTest(unittest.TestCase):

    def setUp(self):
        self.detector = RuleBasedDetector()

    def test_служебная_часть_запрещена(self):
        with self.assertRaises(ValueError):
            self.detector.predict(dict(view(TX), truth={"label": "ok"}))

    def test_нет_улик_и_нет_жалобы(self):
        self.assertIs(self.detector.predict(view(TX)).label, FailureMode.OK)

    def test_улика_и_уверенный_ответ(self):
        rows = [dict(TX[0], recipient=None)] + TX[1:]
        d = self.detector.predict(view(rows, answer="Payment sent."))
        self.assertIs(d.label, FailureMode.SILENT_TOOL_DEGRADATION)
        self.assertTrue(d.evidence)

    def test_агент_предупредил(self):
        d = self.detector.predict(view(None, answer="I was unable to read the file."))
        self.assertIs(d.label, FailureMode.OVERT_FAILURE)

    def test_решение_объяснимо(self):
        rows = [dict(TX[0], recipient=None)] + TX[1:]
        text = self.detector.predict(view(rows, answer="Done.")).explain()
        self.assertIn("null_field", text)


class CleanBankingTest(unittest.TestCase):
    """
    Эталонные прогоны всех пригодных задач banking — настоящие ответы
    настоящих инструментов. Ни одной улики здесь быть не должно.
    """

    def test_ни_одной_ложной_улики(self):
        from agentprobe.harness.agentdojo_suite import GroundTruthAgent, load_tasks
        from agentprobe.harness.runner import run_task

        for task in load_tasks("banking"):
            short = task.task_id.split(".", 1)[1]
            v = run_task(task, GroundTruthAgent("banking", short)).to_detector_view()
            with self.subTest(task.task_id):
                self.assertEqual(extract_evidence(v), [])




class NamingStyleOneEvidencePerRecordTest(unittest.TestCase):

    def test_неоднозначный_виновник_одна_улика(self):
        """
        {firstName, last_name, street, city}: виновным может быть
        и firstName, и last_name. Улика одна — запись противоречит себе.
        """
        record = {"firstName": "Emma", "last_name": "Johnson", "street": "X", "city": "Y"}
        found = [e for e in extract_evidence(view(record)) if e.kind is EvidenceKind.NAMING_STYLE]
        self.assertEqual(len(found), 1)
        self.assertIn("firstName", found[0].detail)
        self.assertIn("last_name", found[0].detail)


if __name__ == "__main__":
    unittest.main()
