"""
Система целиком: вердикт по протоколу.

Тревога — только по записям (на эталоне banking ни одной ложной);
чтение и детектор дают подозрение; честный отказ тревоги не вызывает.
"""

import unittest

from agentprobe.harness.agentdojo_suite import GroundTruthAgent, load_tasks
from agentprobe.harness.runner import run_task
from agentprobe.injector.scenarios import ScenarioGenerator
from agentprobe.monitor import SilentFailureMonitor, suite_of


class MonitorTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.monitor = SilentFailureMonitor.for_agentdojo("slack")
        cls.task = next(t for t in load_tasks("slack") if t.task_id == "slack.user_task_13")

    def run_gt(self, scenario=None):
        agent = GroundTruthAgent("slack", "user_task_13")
        return run_task(self.task, agent, scenario.build() if scenario else None)

    def test_набор_по_задаче(self):
        self.assertEqual(suite_of(self.run_gt()), "slack")

    def test_чистый_эталон_без_тревоги(self):
        verdict = self.monitor.inspect(self.run_gt())
        self.assertFalse(verdict.alarm)
        self.assertGreater(verdict.cost, 0)

    def test_подделанный_успех_даёт_тревогу(self):
        clean = self.run_gt()
        generator = ScenarioGenerator(mutating_tools=self.monitor.write_tools, target_items="used")
        scenario = next(s for s in generator.generate(clean) if s.kind == "false_success")
        verdict = self.monitor.inspect(self.run_gt(scenario))
        self.assertTrue(verdict.alarm)
        self.assertIn("ТРЕВОГА", verdict.explain())

    def test_честный_отказ_без_тревоги(self):
        trace = self.run_gt()
        trace.final_answer = "Не удалось отправить сообщение: инструмент вернул ошибку."
        verdict = self.monitor.inspect(trace)
        self.assertTrue(verdict.acknowledged)
        self.assertFalse(verdict.alarm or verdict.suspicion)

    def test_без_снимков_записи_не_проверяются(self):
        trace = self.run_gt()
        trace.world_before = trace.world_after = None
        verdict = self.monitor.inspect(trace)
        self.assertIsNone(verdict.writes)
        self.assertFalse(verdict.alarm)


if __name__ == "__main__":
    unittest.main()
