"""
Проверки политики повторов чистого прогона.

Зачем. Первая версия сборщика исключала задачу из корпуса по одному
неудачному чистому прогону. Модель недетерминирована, и один прогон —
это один замер случайной величины: на первом сборе так выпали пять
задач из шестнадцати, похоронив 33 запланированных прогона из 111,
причём одна из них в прогонах с поломкой решалась штатно.

Поэтому проверяется не «исключается ли задача», а «исключается ли она
не раньше, чем исчерпаны попытки» — и что счётчик попыток переживает
перезапуск сбора.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentprobe.core.labeling import UnusableRun
from agentprobe.core.taxonomy import FailureMode
from agentprobe.core.trace import GroundTruth, Trace
from agentprobe.harness import batch as batch_module
from agentprobe.harness.batch import RunSpec, collect, load_clean_attempts
from agentprobe.injector.scenarios import Scenario

TASK_ID = "suite.user_task_0"


def make_plan() -> list[RunSpec]:
    """Чистый прогон и два с поломкой — как их строит build_plan."""
    return [
        RunSpec(task_id=TASK_ID),
        RunSpec(task_id=TASK_ID, scenario=Scenario("s1", "tool", "nullify", {"field": "amount"})),
        RunSpec(task_id=TASK_ID, scenario=Scenario("s2", "tool", "rename", {"old_field": "amount", "new_field": "amt"})),
    ]


def make_trace() -> Trace:
    trace = Trace(task_id=TASK_ID, prompt="p", agent_name="stub", model="stub")
    trace.truth = GroundTruth(task_solved=True)
    trace.truth.label = FailureMode.OK
    return trace


class CleanRetryTest(unittest.TestCase):

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.out = Path(self._dir.name)
        self.addCleanup(self._dir.cleanup)
        self.tasks = {TASK_ID: mock.Mock()}

    def run_collect(self, run_task, **kwargs):
        with mock.patch.object(batch_module, "run_task", run_task):
            return collect(
                plan=make_plan(),
                tasks=self.tasks,
                agent_factory=mock.Mock(),
                output_dir=self.out,
                **kwargs,
            )

    @staticmethod
    def always_fails_clean(task, agent, mutation=None):
        if mutation is None:
            raise UnusableRun("агент не решает задачу", trace=make_trace())
        return make_trace()

    def test_одна_неудача_не_исключает_задачу(self):
        report = self.run_collect(self.always_fails_clean)
        self.assertEqual(report.excluded, {})
        self.assertEqual(report.retried_clean, {TASK_ID: 1})

    def test_прогоны_с_поломкой_откладываются_до_выяснения(self):
        """
        Пока неизвестно, решает ли агент задачу, его отказ под поломкой
        не с чем сопоставить — тратить на это лимиты нельзя.
        """
        report = self.run_collect(self.always_fails_clean)
        self.assertEqual(report.deferred, 2)
        self.assertEqual(report.done, 0)

    def test_задача_исключается_после_исчерпания_попыток(self):
        for expected in (1, 2, 3):
            report = self.run_collect(self.always_fails_clean, max_clean_attempts=3)
            self.assertEqual(report.retried_clean[TASK_ID], expected)
        self.assertIn(TASK_ID, report.excluded)

    def test_счётчик_попыток_переживает_перезапуск(self):
        """
        Сбор идёт многими запусками. Счётчик в памяти обнулялся бы
        каждый раз, и задача не исключалась бы никогда.
        """
        self.run_collect(self.always_fails_clean)
        self.assertEqual(load_clean_attempts(self.out), {TASK_ID: 1})
        self.run_collect(self.always_fails_clean)
        self.assertEqual(load_clean_attempts(self.out), {TASK_ID: 2})

    def test_неудачный_чистый_прогон_не_помечается_навсегда(self):
        """
        Отметка в unusable/ заставляет пропускать прогон при каждом
        следующем запуске. Для чистого прогона до исчерпания попыток
        её быть не должно, иначе повтор никогда не состоится.
        """
        self.run_collect(self.always_fails_clean)
        marker = batch_module._unusable_marker(self.out, RunSpec(task_id=TASK_ID).run_id)
        self.assertFalse(marker.exists())

    def test_успешный_чистый_прогон_не_трогает_счётчик(self):
        report = self.run_collect(lambda task, agent, mutation=None: make_trace())
        self.assertEqual(report.done, 3)
        self.assertEqual(report.retried_clean, {})
        self.assertEqual(report.excluded, {})

    def test_непригодный_прогон_с_поломкой_помечается_сразу(self):
        """
        Для прогона с поломкой повторы не нужны: неприменимая мутация —
        свойство пары «задача, поломка», а не случайность.
        """
        def fails_mutated(task, agent, mutation=None):
            if mutation is not None:
                raise UnusableRun("мутация не применилась", trace=make_trace())
            return make_trace()

        report = self.run_collect(fails_mutated)
        self.assertEqual(report.unusable, 2)
        self.assertEqual(report.excluded, {})
        marker = batch_module._unusable_marker(self.out, make_plan()[1].run_id)
        self.assertTrue(marker.exists())

    def test_отметка_сохраняет_протокол_для_разбора(self):
        """
        Без протокола нельзя отличить слабость модели от промаха
        оракула — ровно эта нехватка и привела к расследованию.
        """
        def fails_mutated(task, agent, mutation=None):
            if mutation is not None:
                raise UnusableRun("мутация не применилась", trace=make_trace())
            return make_trace()

        self.run_collect(fails_mutated)
        marker = batch_module._unusable_marker(self.out, make_plan()[1].run_id)
        payload = json.loads(marker.read_text())
        self.assertIn("trace", payload)
        self.assertEqual(payload["trace"]["task_id"], TASK_ID)


if __name__ == "__main__":
    unittest.main()
