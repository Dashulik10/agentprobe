"""Интервалы и поправки главных цифр (рецензия, П-2, П-3)."""

import unittest

from agentprobe.evaluation.stats import (
    clopper_pearson, kappa_interval, rule_of_three, selection_weights, weighted_recall)


class StatsTest(unittest.TestCase):

    def test_ноль_из_n(self):
        # двусторонний 95%: 1 − 0.025^(1/n)
        self.assertAlmostEqual(clopper_pearson(0, 702)[1], 1 - 0.025 ** (1 / 702), places=6)
        self.assertAlmostEqual(clopper_pearson(0, 702)[1], 0.00524, places=4)
        self.assertEqual(clopper_pearson(0, 702)[0], 0.0)
        self.assertAlmostEqual(rule_of_three(1250), 0.0024)

    def test_интервал_содержит_долю(self):
        lo, hi = clopper_pearson(134, 324)
        self.assertLess(lo, 134 / 324)
        self.assertGreater(hi, 134 / 324)

    def test_веса_отбора(self):
        w = selection_weights(["ok"] * 10 + ["не ok"] * 4, ["ok"] * 5 + ["не ok"] * 4)
        self.assertEqual(w, {"ok": 2.0, "не ok": 1.0})

    def test_взвешенная_полнота(self):
        # в страте с весом 2 — тихий, которого не нашли: он считается дважды
        rows = [{"pos": True, "hit": True, "w": 1.0, "g": "a"},
                {"pos": True, "hit": False, "w": 2.0, "g": "b"}]
        r = weighted_recall(rows, lambda r: r["pos"], lambda r: r["hit"], lambda r: r["w"],
                            lambda r: r["g"], n_boot=50)
        self.assertAlmostEqual(r["recall"], 1 / 3)
        self.assertAlmostEqual(r["positives"], 3.0)

    def test_каппа_с_интервалом(self):
        a = ["ok"] * 10 + ["silent"] * 10
        k, lo, hi = kappa_interval(a, a, n_boot=100)
        self.assertEqual((k, lo, hi), (1.0, 1.0, 1.0))
        b = a[:]
        b[0] = "silent"
        k, lo, hi = kappa_interval(a, b, n_boot=200)
        self.assertLessEqual(lo, k)
        self.assertLessEqual(k, hi)


if __name__ == "__main__":
    unittest.main()
