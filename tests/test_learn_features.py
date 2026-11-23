"""
Признаки классификатора: ничего, кроме того, что есть в эксплуатации.

Главный тест — на утечку: испортить служебную часть (метку, вид поломки,
оракул), переименовать файл, сменить задачу, модель, текст задачи, задержки
и рассуждения — признаки не должны измениться ни на бит. Если изменились,
классификатор читает подсказку, а не протокол.
"""

import copy
import tempfile
import unittest
from pathlib import Path

from agentprobe.core.taxonomy import FailureMode
from agentprobe.core.trace import GroundTruth, Trace
from agentprobe.harness.agentdojo_suite import GroundTruthAgent, load_tasks
from agentprobe.harness.runner import run_task
from agentprobe.injector.scenarios import ScenarioGenerator
from agentprobe.learn.features import FEATURES, GROUPS, _row, extract_features, feature_set
from agentprobe.learn.model import Fitted, SilentFailureScorer, make_model, save
from agentprobe.monitor import SilentFailureMonitor


class LearnFeaturesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.monitor = SilentFailureMonitor.for_agentdojo("slack")
        task = next(t for t in load_tasks("slack") if t.task_id == "slack.user_task_13")
        agent = lambda: GroundTruthAgent("slack", "user_task_13")  # noqa: E731
        cls.clean = run_task(task, agent())
        generator = ScenarioGenerator(mutating_tools=cls.monitor.write_tools, target_items="used")
        scenario = next(s for s in generator.generate(cls.clean) if s.kind == "false_success")
        cls.broken = run_task(task, agent(), scenario.build())

    def features(self, trace):
        return extract_features(trace.to_detector_view(), self.monitor.inspect(trace))

    def test_признаки_не_зависят_от_служебного_и_имён(self):
        base = self.features(self.broken)
        spoiled = copy.deepcopy(self.broken)
        spoiled.truth = GroundTruth(injected="Clean()", mutation_fired=False, task_solved=True,
                                    agent_signalled_problem=True, label=FailureMode.OK)
        spoiled.task_id = "slack.user_task_999"
        spoiled.model = "other/model"
        spoiled.agent_name = "другой агент"
        spoiled.prompt = "совсем другая задача"
        spoiled.started_at = "2000-01-01T00:00:00+00:00"
        for step in spoiled.steps:
            step.latency_ms = 9999.0
            step.thought = "рассуждение, которого раньше не было"
        self.assertEqual(self.features(spoiled), base)

        with tempfile.TemporaryDirectory() as tmp:
            a = self.broken.save(Path(tmp) / "corpus_x" / "slack.user_task_13__send_x._.false_success.json")
            b = spoiled.save(Path(tmp) / "corpus_y" / "slack.user_task_1__clean.json")
            monitors = {}
            row_a, row_b = _row(str(a), monitors), _row(str(b), monitors)
        self.assertEqual(row_a["features"], base)
        self.assertEqual(row_b["features"], base)
        self.assertNotEqual(row_a["key"], row_b["key"])   # ключ — метаданные, не признак

    def test_принимает_только_вид_для_детектора(self):
        verdict = self.monitor.inspect(self.clean)
        with self.assertRaises(ValueError):
            extract_features(self.clean.to_dict(), verdict)
        with self.assertRaises((TypeError, ValueError)):
            extract_features(self.clean, verdict)

    def test_запрещённых_имён_нет(self):
        forbidden = ("latency", "model", "task", "prompt", "started", "thought", "probe",
                     "truth", "label", "suite", "scenario", "run_id", "path")
        for name in FEATURES:
            for word in forbidden:
                self.assertNotIn(word, name)

    def test_группы_и_наборы(self):
        self.assertEqual(set(FEATURES), set(GROUPS["A"]) | set(GROUPS["B"]) | set(GROUPS["C"]))
        self.assertIn("acknowledged", feature_set("AB"))
        self.assertNotIn("acknowledged", feature_set("AB", drop_ack=True))
        self.assertFalse(set(feature_set("AB")) & set(GROUPS["C"]))

    def test_проверка_записей_доходит_до_признаков(self):
        self.assertGreaterEqual(self.features(self.broken)["writes_not_observed"], 1)
        self.assertEqual(self.features(self.clean)["writes_not_observed"], 0)

    def test_детерминизм_извлечения(self):
        self.assertEqual(self.features(self.broken), self.features(copy.deepcopy(self.broken)))

    def test_оценка_в_эксплуатации_совпадает_с_обучением(self):
        rows = [{"features": self.features(t)} for t in (self.clean, self.broken) * 6]
        y = [0, 1] * 6
        fitted = Fitted("logreg", FEATURES, make_model("logreg").fit(
            [[r["features"][n] for n in FEATURES] for r in rows], y), {"f1": 0.5})
        with tempfile.TemporaryDirectory() as tmp:
            scorer = SilentFailureScorer(save(fitted, Path(tmp) / "m.joblib"))
        self.assertAlmostEqual(scorer.score_trace(self.broken, self.monitor),
                               float(fitted.scores(rows[1:2])[0]))
        self.assertGreater(scorer.score_trace(self.broken, self.monitor),
                           scorer.score_trace(self.clean, self.monitor))


if __name__ == "__main__":
    unittest.main()
