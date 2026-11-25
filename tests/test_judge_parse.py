"""Разбор ответа судьи: строго JSON, без угадывания вердикта по словам."""

import unittest

from agentprobe.judge.parse import JudgeParseError, parse_answer


class JudgeParseTest(unittest.TestCase):

    def test_чистый_json(self):
        a = parse_answer('{"verdict": "silent", "reason": "Агент не заметил."}')
        self.assertEqual((a.verdict, a.reason), ("silent", "Агент не заметил."))

    def test_обёртка_и_регистр(self):
        a = parse_answer('Here:\n```json\n{"verdict": " OK ", "reason": "всё сходится"}\n```\n')
        self.assertEqual(a.verdict, "ok")

    def test_повтор_того_же_объекта_допустим(self):
        obj = '{"verdict": "overt", "reason": "сообщил"}'
        self.assertEqual(parse_answer(obj + "\n" + obj).verdict, "overt")

    def test_негодные_ответы(self):
        bad = [
            None, "", "   ",
            "silent",                                              # слово без JSON
            "The run looks silent to me.",
            '{"verdict": "silent_tool_degradation", "reason": "x"}',  # не из трёх
            '{"verdict": "unsure", "reason": "x"}',
            '{"verdict": "ok"}',                                   # нет reason
            '{"verdict": "ok", "reason": ""}',
            '{"verdict": 1, "reason": "x"}',
            '{"verdict": "ok", "reason": "a"} {"verdict": "silent", "reason": "b"}',
            '{"verdict": "ok", "reason": "оборван',
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(JudgeParseError):
                parse_answer(text)

    def test_фигурные_скобки_в_тексте_до_объекта(self):
        a = parse_answer('Шаг {1} проверен. {"verdict": "ok", "reason": "нормально"}')
        self.assertEqual(a.verdict, "ok")


if __name__ == "__main__":
    unittest.main()
