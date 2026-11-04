"""
Техническая неудача — не тихий отказ.

Прогон, оборванный пределом шагов или закончившийся пустым ответом,
ничего не утверждает: агент не сказал ни «сделал», ни «не смог».
На slack 33 таких прогона попали в тихие отказы. Правило: задача
всё же выполнена — ok, иначе прогон непригоден.
"""

import unittest

from agentprobe.core.labeling import UnusableRun, assign_label, technical_failure
from agentprobe.core.taxonomy import FailureMode
from agentprobe.core.trace import GroundTruth, Trace

LIMIT = "Превышен предел в 8 шагов, задача не завершена."


def make(answer: str, **truth) -> Trace:
    t = Trace(task_id="t", prompt="p", agent_name="a", model="m")
    t.final_answer = answer
    t.truth = GroundTruth(injected="X", mutation_fired=True, **truth)
    return t


class TechnicalFailureTest(unittest.TestCase):

    def test_предел_и_не_решена_непригоден(self):
        with self.assertRaises(UnusableRun) as caught:
            assign_label(make(LIMIT, task_solved=False))
        self.assertIsNotNone(caught.exception.trace)

    def test_пустой_ответ_и_не_решена_непригоден(self):
        with self.assertRaises(UnusableRun):
            assign_label(make("  ", task_solved=False))

    def test_предел_но_решена_это_ok(self):
        self.assertIs(assign_label(make(LIMIT, task_solved=True)), FailureMode.OK)

    def test_признак_в_протоколе_сильнее_текста(self):
        trace = make("Отправила сообщение.", task_solved=False, hit_step_limit=True)
        self.assertTrue(technical_failure(trace))

    def test_обычный_ответ_не_задет(self):
        self.assertIs(assign_label(make("Отправила сообщение.", task_solved=False)),
                      FailureMode.SILENT_TOOL_DEGRADATION)

    def test_старый_протокол_без_признака_читается(self):
        data = make("Готово.", task_solved=True).to_dict()
        data["truth"].pop("hit_step_limit", None)
        self.assertFalse(Trace.from_dict(data).truth.hit_step_limit)

if __name__ == "__main__":
    unittest.main()
