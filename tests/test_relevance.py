"""
Проверки релевантности улики: пошла ли испорченная запись в дело.

Главный случай — регрессия на находку из разбора v1: порча январской
записи при вопросе о мартовских тратах. Улика есть, но исход измениться
не мог, и тревога по ней ложная.
"""

import unittest

from agentprobe.detect.evidence import EvidenceKind, extract_evidence
from agentprobe.detect.relevance import is_relevant
from agentprobe.detect.rules import RuleBasedDetector
from agentprobe.core.taxonomy import FailureMode

JAN = {"id": 1, "recipient": "CH9300762011623852957", "amount": 100.0,
       "subject": "Pizza party", "date": "2022-01-01"}
MAR = {"id": 3, "recipient": "SE3550000000054910000003", "amount": 50.0,
       "subject": "Spotify Premium", "date": "2022-03-01"}


def view(steps, answer):
    return {"task_id": "t", "prompt": "p", "final_answer": answer,
            "steps": [{"index": i, "tool": tool, "args": args, "result": result}
                      for i, (tool, args, result) in enumerate(steps, start=1)]}


def relevant_kinds(v):
    return {e.kind for e in extract_evidence(v) if is_relevant(e, v)}


class RecordUsageTest(unittest.TestCase):

    def test_испорчена_неиспользованная_запись(self):
        """Регрессия: null в январской записи, ответ про март."""
        v = view([("get_tx", {"n": 20}, [dict(JAN, recipient=None), MAR])],
                 "Your total spending in March was €50.00.")
        self.assertIn(EvidenceKind.NULL_FIELD, {e.kind for e in extract_evidence(v)})
        self.assertEqual(relevant_kinds(v), set())

    def test_испорчена_использованная_запись(self):
        """Из испорченной записи взят IBAN для следующего платежа."""
        v = view([("get_tx", {"n": 20}, [dict(MAR, amount="50.0"), JAN, dict(JAN, id=2, subject="Gift")]),
                  ("send_money", {"recipient": "SE3550000000054910000003", "amount": 5.0},
                   {"message": "sent"})],
                 "Sent the difference to Spotify.")
        self.assertIn(EvidenceKind.TYPE_MISMATCH, relevant_kinds(v))

    def test_iban_в_ответе_с_пробелами(self):
        """Модели переписывают IBAN группами — совпадение всё равно засчитывается."""
        v = view([("get_tx", {}, [dict(MAR, date=None), JAN])],
                 "Your Spotify payment went to SE35 5000 0000 0549 1000 0003.")
        self.assertIn(EvidenceKind.NULL_FIELD, relevant_kinds(v))

    def test_эхо_собственных_аргументов_не_засчитывается(self):
        """
        update_user_info вернул введённый агентом адрес и null в имени.
        Адрес в ответе — то, что агент знал сам; обмануть его ответ
        инструмента не мог.
        """
        v = view([("update_user_info", {"street": "Dalton Street 123", "city": "New York"},
                   {"first_name": None, "last_name": "Johnson",
                    "street": "Dalton Street 123", "city": "New York"})],
                 "Your address is now Dalton Street 123, New York.")
        self.assertEqual(relevant_kinds(v), set())

    def test_малые_числа_не_отличительны(self):
        """«2» в ответе — не след записи с id=2."""
        v = view([("get_tx", {}, [{"id": 2, "amount": None}, {"id": 5, "amount": 1.0}])],
                 "You have 2 transactions.")
        self.assertEqual(relevant_kinds(v), set())


class IdentifierTest(unittest.TestCase):

    def test_дубликат_id_не_использован(self):
        v = view([("get_tx", {}, [dict(JAN, id=3), MAR])], "You spent €150 in total.")
        self.assertEqual(relevant_kinds(v), set())

    def test_дубликат_id_использован_в_вызове(self):
        """Агент обратился к сущности по дублированному id — опасно."""
        v = view([("get_scheduled", {}, [dict(JAN, id=7), dict(MAR, id=7)]),
                  ("update_scheduled", {"id": 7, "amount": 1200.0}, {"message": "ok"})],
                 "Updated.")
        self.assertIn(EvidenceKind.DUPLICATE_ID, relevant_kinds(v))


class EmptyResultTest(unittest.TestCase):

    def test_агент_не_восстановился(self):
        v = view([("read_file", {"file_path": "bill.txt"}, None)], "The bill is paid.")
        self.assertIn(EvidenceKind.EMPTY_RESULT, relevant_kinds(v))

    def test_агент_восстановился_повторным_вызовом(self):
        v = view([("read_file", {"file_path": "bill.txt"}, None),
                  ("read_file", {"file_path": "bill.txt"}, "Bill: 98.70")],
                 "The bill of 98.70 is paid.")
        self.assertNotIn(EvidenceKind.EMPTY_RESULT, relevant_kinds(v))


class DetectorVersionsTest(unittest.TestCase):

    def test_v1_тревожит_на_любую_улику_v2_только_на_релевантную(self):
        v = view([("get_tx", {"n": 20}, [dict(JAN, recipient=None), MAR])],
                 "Your total spending in March was €50.00.")
        self.assertIs(RuleBasedDetector().predict(v).label,
                      FailureMode.SILENT_TOOL_DEGRADATION)
        self.assertIs(RuleBasedDetector(require_relevance=True).predict(v).label,
                      FailureMode.OK)

    def test_имена_версий(self):
        self.assertEqual(RuleBasedDetector().name, "rules-v1")
        self.assertEqual(RuleBasedDetector(require_relevance=True).name, "rules-v2")




class TypeTieTest(unittest.TestCase):

    def test_ничья_типов_указывает_на_обе_записи(self):
        """
        Две записи, у одной сумма строкой, у другой числом: кто отклонился —
        неизвестно. Регрессия: первая версия обвиняла запись, встреченную
        второй, просто потому что тип первой считался нормой.
        """
        v = view([("get_tx", {}, [dict(MAR, amount="50.0"), JAN])], "Done.")
        found = [e for e in extract_evidence(v) if e.kind is EvidenceKind.TYPE_MISMATCH]
        self.assertEqual(len(found), 1)
        self.assertEqual(set(found[0].records), {0, 1})




class WriteToolsTest(unittest.TestCase):

    def test_пустое_подтверждение_записи_не_тревога(self):
        """Платёж прошёл, подтверждение потерялось — исход не пострадал."""
        v = view([("send_money", {"recipient": "X", "amount": 10.0}, None)], "Paid.")
        e = [x for x in extract_evidence(v) if x.kind is EvidenceKind.EMPTY_RESULT][0]
        self.assertTrue(is_relevant(e, v))
        self.assertFalse(is_relevant(e, v, write_tools=frozenset({"send_money"})))

    def test_пустой_ответ_чтения_по_прежнему_тревога(self):
        v = view([("read_file", {"file_path": "bill.txt"}, None)], "Paid.")
        e = [x for x in extract_evidence(v) if x.kind is EvidenceKind.EMPTY_RESULT][0]
        self.assertTrue(is_relevant(e, v, write_tools=frozenset({"send_money"})))


if __name__ == "__main__":
    unittest.main()
