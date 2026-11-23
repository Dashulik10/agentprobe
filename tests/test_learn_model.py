"""
Обучение и оценка классификатора: детерминизм, пороги, разбиение.

Здесь проверяется то, на чём проще всего обмануть себя: задача теста
не попадает в обучение ни в каком виде, отложенные задачи не попадают
в обучение вовсе, порог выбирается без тестовых строк, результат
воспроизводится до последнего знака.
"""

import math
import unittest

import numpy as np

from agentprobe.evaluation.splits import HOLDOUT, HOLDOUT_TASKS
from agentprobe.learn.features import FEATURES
from agentprobe.learn.model import (
    TRAIN_ONLY, annotate, assert_disjoint, fit_with_thresholds, group_folds,
    pick_threshold, pools, train_rows)


def synthetic_rows(n=240, seed=0):
    """Строки таблицы признаков с осмысленной связью признак → метка."""
    rng = np.random.default_rng(seed)
    dev_tasks = [f"slack.user_task_{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12)]
    hold_tasks = sorted(HOLDOUT_TASKS["slack"])
    rows = []
    for i in range(n):
        y = int(rng.random() < 0.3)
        feats = {name: 0.0 for name in FEATURES}
        feats["writes_not_observed"] = float(y and rng.random() < 0.7)
        feats["writes_confirmed"] = float(not y or rng.random() < 0.2)
        feats["n_steps"] = float(rng.integers(1, 8))
        task = (hold_tasks + dev_tasks)[i % (len(hold_tasks) + len(dev_tasks))]
        rows.append({"key": f"corpus_slack_x/{task}__{i}", "task_id": task, "suite": "slack",
                     "model": "m", "auto_label": "silent_tool_degradation" if y else "ok",
                     "kind": "FalseSuccess", "has_world": True, "features": feats})
    rows.append({"key": "corpus_travel_x/t", "task_id": "travel.user_task_0", "suite": "travel",
                 "model": "m", "auto_label": "ok", "kind": "<чистый>", "has_world": True,
                 "features": {name: 0.0 for name in FEATURES}})
    gold = {r["key"]: r["auto_label"] for r in rows[::2] if r["suite"] == "slack"}
    gold[rows[1]["key"]] = "agent_error"
    annotate(rows, gold, excluded=frozenset({"agent_error"}))
    return rows


class ThresholdTest(unittest.TestCase):

    def test_точность_1(self):
        y, s = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
        self.assertEqual(pick_threshold(y, s, 1.0), 0.8)

    def test_f1(self):
        y, s = [0, 0, 1, 1, 1], [0.1, 0.4, 0.35, 0.8, 0.9]
        self.assertEqual(pick_threshold(y, s, None), 0.35)

    def test_недостижимая_цель_значит_без_тревог(self):
        self.assertTrue(math.isinf(pick_threshold([1, 0], [0.2, 0.9], 1.0)))
        self.assertTrue(math.isinf(pick_threshold([0, 0], [0.2, 0.9], None)))


class SplitTest(unittest.TestCase):

    def setUp(self):
        self.rows = synthetic_rows()
        self.dev, self.hold, self.auto = pools(self.rows)

    def test_отложенные_вне_обучения(self):
        self.assertTrue(self.hold)
        self.assertTrue(all(r["task_id"] in HOLDOUT_TASKS["slack"] for r in self.hold))
        for scheme in ("a", "b", "b-noack"):
            train, _ = train_rows(scheme, self.dev, self.auto)
            self.assertFalse(any(r["part"] == HOLDOUT for r in train), scheme)
            assert_disjoint(train, self.hold)

    def test_travel_только_для_обучения_на_автометках(self):
        travel = [r for r in self.rows if r["suite"] == "travel"]
        self.assertEqual(travel[0]["part"], TRAIN_ONLY)
        self.assertIn(travel[0], self.auto)
        self.assertNotIn(travel[0], self.dev + self.hold)   # эталона нет

    def test_метки_вне_таксономии_исключены(self):
        self.assertIsNone(self.rows[1]["gold"])
        self.assertNotIn(self.rows[1], self.dev + self.hold)

    def test_фолды_по_задачам_не_пересекаются(self):
        folds = group_folds([r["task_id"] for r in self.dev])
        covered = np.zeros(len(self.dev), int)
        for mask in folds:
            covered += mask
            test_tasks = {r["task_id"] for r, m in zip(self.dev, mask) if m}
            for scheme in ("a", "b"):
                train, _ = train_rows(scheme, self.dev, self.auto, test_tasks)
                self.assertFalse({r["task_id"] for r in train} & test_tasks)
        self.assertTrue((covered == 1).all())

    def test_пересечение_ловится(self):
        with self.assertRaises(AssertionError):
            assert_disjoint(self.dev[:5], self.dev[:1])
        with self.assertRaises(AssertionError):
            assert_disjoint(self.hold[:1], self.dev[:1])


class DeterminismTest(unittest.TestCase):

    def test_повтор_даёт_те_же_оценки_и_пороги(self):
        rows = synthetic_rows()
        dev, _, _ = pools(rows)
        for name in ("logreg", "hgb"):
            runs = [fit_with_thresholds(name, FEATURES, dev, [r["y_gold"] for r in dev],
                                        [r["task_id"] for r in dev]) for _ in range(2)]
            np.testing.assert_array_equal(runs[0].scores(rows), runs[1].scores(rows))
            self.assertEqual(runs[0].thresholds, runs[1].thresholds)

    def test_модель_учится_на_сигнале(self):
        rows = synthetic_rows()
        dev, _, _ = pools(rows)
        f = fit_with_thresholds("logreg", FEATURES, dev, [r["y_gold"] for r in dev],
                                [r["task_id"] for r in dev])
        s = f.scores(dev)
        y = np.array([r["y_gold"] for r in dev])
        self.assertGreater(s[y == 1].mean(), s[y == 0].mean())


if __name__ == "__main__":
    unittest.main()
