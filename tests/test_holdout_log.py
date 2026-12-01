"""Журнал открытий отложенной части (рецензия, П-4)."""

import tempfile
import unittest
from pathlib import Path

from agentprobe.evaluation.holdout_log import MARK, record


class HoldoutLogTest(unittest.TestCase):

    def test_новый_результат_пишется_повтор_нет(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.md"
            log.write_text(f"# журнал\n\n{MARK}\n", encoding="utf-8")
            self.assertTrue(record("scripts/x.py", ["--holdout"], "цифры 1", log))
            self.assertFalse(record("scripts/x.py", ["--holdout"], "цифры 1", log))
            self.assertTrue(record("scripts/x.py", ["--holdout"], "цифры 2", log))
            rows = [l for l in log.read_text(encoding="utf-8").splitlines() if "`scripts/x.py`" in l]
            self.assertEqual(len(rows), 2)
            self.assertTrue(log.read_text(encoding="utf-8").startswith("# журнал"))


if __name__ == "__main__":
    unittest.main()
