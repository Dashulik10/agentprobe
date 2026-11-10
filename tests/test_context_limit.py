"""
Запрос больше допустимого — техническая неудача прогона, а не поломка сбора.

Найдено на workspace (05.11): Groq ответил 413 «Request too large … Limit 8000,
Requested 8026», сбор счёл это ошибкой конфигурации и остановил весь блок.
"""

import os
import unittest

import httpx

from agentprobe.core.labeling import UnusableRun, assign_label
from agentprobe.core.taxonomy import FailureMode
from agentprobe.core.trace import GroundTruth, Trace
from agentprobe.harness.llm_agent import CONTEXT_LIMIT_ANSWER, LLMAgent
from agentprobe.llm.base import CapacityError, ContextTooLarge, ModelSpec
from agentprobe.llm.openai_compat import OpenAICompatibleProvider

GROQ_413 = ("Request too large for model `openai/gpt-oss-120b` in organization `org_x` "
            "service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested 8026, "
            "please reduce your message size and try again.")


def response(message, status):
    return httpx.Response(status_code=status, json={"error": {"message": message}},
                          request=httpx.Request("POST", "https://example.invalid/chat/completions"))


class ClassificationTest(unittest.TestCase):

    def setUp(self):
        os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
        self.provider = OpenAICompatibleProvider(ModelSpec(provider="groq", model_id="stub"),
                                                 client=httpx.Client())
        self.addCleanup(self.provider.close)

    def test_413_не_ожидание_и_не_конфигурация(self):
        r = response(GROQ_413, 413)
        self.assertIsNone(self.provider._should_wait(r, attempt=0))
        with self.assertRaises(ContextTooLarge):
            self.provider._raise_for_status(r)

    def test_превышение_контекста_с_кодом_400(self):
        with self.assertRaises(ContextTooLarge):
            self.provider._raise_for_status(response(
                "This model's maximum context length is 131072 tokens.", 400))

    def test_нераспознанный_ответ_модели_не_останавливает_сбор(self):
        """Groq, 10.11.2026: блок gpt остановился на этой ошибке."""
        from agentprobe.llm.base import ModelBehaviorError
        with self.assertRaises(ModelBehaviorError):
            self.provider._raise_for_status(response(
                "Parsing failed. The model generated output that could not be parsed. "
                "Please adjust your prompt. See 'failed_generation' for more details.", 400))

    def test_обычный_лимит_скорости_не_задет(self):
        with self.assertRaises(CapacityError):
            self.provider._raise_for_status(response("Service temporarily overloaded", 503))


class AgentTest(unittest.TestCase):

    class TooLarge:
        def complete(self, messages, tools=None):
            raise ContextTooLarge("413")

    class Proxy:
        schemas = []

    class Task:
        prompt = "p"

    def test_агент_заканчивает_прогон_с_признаком(self):
        agent = LLMAgent(self.TooLarge())
        answer = agent.run(self.Task(), self.Proxy())
        self.assertEqual(answer, CONTEXT_LIMIT_ANSWER)
        self.assertTrue(agent.hit_context_limit)
        self.assertFalse(agent.hit_step_limit)


class LabelingTest(unittest.TestCase):

    def make(self, solved):
        t = Trace(task_id="t", prompt="p", agent_name="a", model="m")
        t.final_answer = CONTEXT_LIMIT_ANSWER
        t.truth = GroundTruth(injected="X", mutation_fired=True, task_solved=solved,
                              hit_context_limit=True)
        return t

    def test_не_решена_непригоден(self):
        with self.assertRaises(UnusableRun) as caught:
            assign_label(self.make(False))
        self.assertIn("предел размера запроса", str(caught.exception))

    def test_решена_ok(self):
        self.assertIs(assign_label(self.make(True)), FailureMode.OK)


if __name__ == "__main__":
    unittest.main()
