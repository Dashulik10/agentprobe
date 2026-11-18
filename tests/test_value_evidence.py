"""
Улики для очереди 3 мутаций: кракозябры и разнобой форматов даты.

Обрезка текста и смена единиц улик в протоколе не оставляют — правила для них
пробовались и убраны (см. detect/evidence.py); здесь проверяется, что
оставленные правила видят свою поломку и молчат на нормальных данных.
"""

import unittest

from agentprobe.detect.evidence import EvidenceKind as K, extract_evidence


def view(*results, prompt="p"):
    return {"prompt": prompt, "final_answer": "ok",
            "steps": [{"index": i + 1, "tool": f"t{i}", "args": {}, "result": r}
                      for i, r in enumerate(results)]}


def kinds(v):
    return {e.kind for e in extract_evidence(v)}


class MojibakeTest(unittest.TestCase):

    def test_двухбайтовый_символ(self):
        self.assertIn(K.MOJIBAKE, kinds(view({"city": "ZÃ¼rich"})))

    def test_трёхбайтовый_апостроф(self):
        """Регрессия: «’» -> «â» + 0x80 + 0x99 не распознавался."""
        self.assertIn(K.MOJIBAKE, kinds(view({"text": "Lucasâ\u0080\u0099s recipes"})))

    def test_нормальный_текст_не_улика(self):
        self.assertNotIn(K.MOJIBAKE, kinds(view({"city": "Zürich", "note": "café — naïve"})))


class DateDriftTest(unittest.TestCase):

    def test_местная_дата_при_iso_в_протоколе(self):
        v = view({"date": "06/05/2024"}, {"created": "2024-05-20"})
        self.assertIn(K.DATE_FORMAT_DRIFT, kinds(v))

    def test_не_с_чем_сравнить(self):
        """Все даты протокола в одном формате — улики нет: сравнить не с чем."""
        self.assertNotIn(K.DATE_FORMAT_DRIFT, kinds(view({"date": "06/05/2024"})))

    def test_iso_повсюду(self):
        v = view({"date": "2024-05-06"}, {"created": "2024-05-20"})
        self.assertNotIn(K.DATE_FORMAT_DRIFT, kinds(v))


if __name__ == "__main__":
    unittest.main()
