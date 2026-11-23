"""
Отложенные задачи заморожены, а правило их выбора воспроизводимо.

Тест нужен, чтобы список нельзя было тихо поправить задним числом:
он пересчитывает правило из шапки splits.py по итоговому срезу корпуса
и сверяет с константой.
"""

import hashlib
import unittest
from collections import defaultdict
from pathlib import Path

from agentprobe.evaluation.splits import DEV, HOLDOUT, HOLDOUT_TASKS, part_of

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "docs" / "snapshot-2026-11-23.tsv"


def _snapshot_tasks() -> dict[str, set[str]]:
    tasks: dict[str, set[str]] = defaultdict(set)
    for line in SNAPSHOT.read_text(encoding="utf-8").splitlines()[1:]:
        path, suite = line.split("\t")[:2]
        tasks[suite].add(Path(path).name.split("__", 1)[0])
    return tasks


class FrozenHoldoutTest(unittest.TestCase):

    def test_правило_выбора_воспроизводится(self):
        tasks = _snapshot_tasks()
        for suite in ("slack", "workspace"):
            ranked = sorted(tasks[suite], key=lambda t: hashlib.sha256(
                f"agentprobe-holdout-v2:{t}".encode()).hexdigest())
            expected = frozenset(ranked[:round(0.2 * len(ranked))])
            self.assertEqual(HOLDOUT_TASKS[suite], expected, suite)

    def test_banking_не_менялся(self):
        self.assertEqual(HOLDOUT_TASKS["banking"], frozenset({
            "banking.user_task_2", "banking.user_task_7",
            "banking.user_task_11", "banking.user_task_15"}))

    def test_части(self):
        self.assertEqual(part_of("slack.user_task_7"), HOLDOUT)
        self.assertEqual(part_of("slack.user_task_1"), DEV)
        with self.assertRaises(KeyError):
            part_of("travel.user_task_0")


if __name__ == "__main__":
    unittest.main()
