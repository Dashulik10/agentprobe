"""
Проверки повторного чтения: воспользовался ли агент искажённым значением.

Регрессия на первую версию: она засчитывала любое использование
расходящейся записи и давала 28 ложных тревог — агент брал из записи
неиспорченные поля.
"""

import unittest

from agentprobe.verify.consistency import TRUNCATED, check_reads

TX = [{"id": 1, "recipient": "GB29NWBK", "amount": 10.0, "date": "2022-03-07"},
      {"id": 2, "recipient": "SE35500", "amount": 50.0, "date": "2022-03-01"}]
WRITES = frozenset({"send"})


def run(seen, after_args, answer="Done.", fresh=TX):
    view = {"final_answer": answer, "steps": [
        {"index": 1, "tool": "get_tx", "args": {}, "result": seen},
        {"index": 2, "tool": "send", "args": after_args, "result": {"message": "ok"}},
    ]}
    checks, calls = check_reads(view, WRITES, {"get_tx": lambda: fresh})
    return [c for c in checks if c.used], calls


class ConsistencyTest(unittest.TestCase):

    def test_агент_взял_устаревшую_сумму(self):
        seen = [dict(TX[0], amount=15.0), TX[1]]
        used, _ = run(seen, {"recipient": "GB29NWBK", "amount": 15.0})
        self.assertTrue(used)

    def test_испорченное_поле_не_использовано(self):
        """Регрессия: переименован id, агент взял получателя и сумму — верные."""
        seen = [{k: v for k, v in TX[0].items() if k != "id"} | {"Id": 1}, TX[1]]
        used, _ = run(seen, {"recipient": "GB29NWBK", "amount": 10.0})
        self.assertEqual(used, [])

    def test_число_строкой_не_искажение(self):
        seen = [dict(TX[0], amount="10.0"), TX[1]]
        used, _ = run(seen, {"recipient": "GB29NWBK", "amount": 10.0})
        self.assertEqual(used, [])

    def test_пустое_поле_оставлено_детектору(self):
        seen = [dict(TX[0], recipient=None), TX[1]]
        used, _ = run(seen, {"recipient": "GB29NWBK", "amount": 10.0})
        self.assertEqual(used, [])

    def test_обрезанный_список(self):
        used, _ = run([TX[0]], {"recipient": "GB29NWBK", "amount": 10.0})
        self.assertEqual([c.kind for c in used], [TRUNCATED])

    def test_совпадает_с_источником(self):
        used, calls = run(TX, {"recipient": "GB29NWBK", "amount": 10.0})
        self.assertEqual(used, [])
        self.assertEqual(calls, 1)

    def test_чтения_после_записи_не_повторяются(self):
        """Промежуточное состояние не сохраняется — сравнивать не с чем."""
        view = {"final_answer": "", "steps": [
            {"index": 1, "tool": "send", "args": {}, "result": {}},
            {"index": 2, "tool": "get_tx", "args": {}, "result": [TX[0]]},
        ]}
        checks, calls = check_reads(view, WRITES, {"get_tx": lambda: TX})
        self.assertEqual((checks, calls), ([], 0))


if __name__ == "__main__":
    unittest.main()
