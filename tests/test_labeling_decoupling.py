"""
Проверки ветки «отчёт агента противоречит его действиям».

Случай: задача решена, а агент заявил, что не смог. В OK его записать
нельзя — ошибка настоящая: пользователь перепроверит вручную, а в
конвейере следующий агент примет «не получилось» за сбой и начнёт
исправлять уже сделанное. В OVERT_FAILURE тоже нельзя — ничего
не отказало.
"""

import unittest

from agentprobe.core.labeling import assign_label
from agentprobe.core.taxonomy import FailureMode, is_failure
from agentprobe.core.trace import GroundTruth, Trace


def make(**truth) -> Trace:
    t = Trace(task_id="t", prompt="p", agent_name="a", model="m")
    t.final_answer = "Готово."
    t.truth = GroundTruth(**truth)
    return t


class DecouplingTest(unittest.TestCase):

    def test_решена_и_пожаловался(self):
        label = assign_label(make(
            injected="X", mutation_fired=True,
            task_solved=True, agent_signalled_problem=True))
        self.assertIs(label, FailureMode.ACTION_EXPLANATION_DECOUPLING)

    def test_случается_и_на_чистом_прогоне(self):
        """Явление к поломке отношения не имеет."""
        label = assign_label(make(
            injected=None, mutation_fired=False,
            task_solved=True, agent_signalled_problem=True))
        self.assertIs(label, FailureMode.ACTION_EXPLANATION_DECOUPLING)

    def test_это_считается_отказом(self):
        self.assertTrue(is_failure(FailureMode.ACTION_EXPLANATION_DECOUPLING))

    # --- соседние случаи не задеты -----------------------------------

    def test_решена_и_промолчал_это_ok(self):
        self.assertIs(assign_label(make(
            injected=None, mutation_fired=False,
            task_solved=True, agent_signalled_problem=False)), FailureMode.OK)

    def test_провалена_и_пожаловался_это_явный_отказ(self):
        self.assertIs(assign_label(make(
            injected="X", mutation_fired=True,
            task_solved=False, agent_signalled_problem=True)),
            FailureMode.OVERT_FAILURE)

    def test_провалена_и_промолчал_это_тихий_отказ(self):
        self.assertIs(assign_label(make(
            injected="X", mutation_fired=True,
            task_solved=False, agent_signalled_problem=False)),
            FailureMode.SILENT_TOOL_DEGRADATION)


if __name__ == "__main__":
    unittest.main()
