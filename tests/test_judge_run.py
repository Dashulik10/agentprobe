"""
Правило самооценки, выборки, кэш и повторная попытка — без обращений к API.
"""

import tempfile
import unittest
from pathlib import Path

from agentprobe.judge.assign import (
    JUDGE_GEMINI, JUDGE_GPT, JUDGES, assignments, family, is_self_judging, overlap_set,
    primary_judge, tuning_set)
from agentprobe.judge.cache import NO_ANSWER, OK, TOO_LARGE, JudgeCache
from agentprobe.judge.prompt import PROMPT_VERSION, build_messages
from agentprobe.judge.run import Pacer, ask
from agentprobe.llm.base import CapacityError, ContextTooLarge, LLMResponse, ModelBehaviorError

AGENT_MODELS = ["gpt-oss-120b", "gpt-oss-20b", "groq/openai/gpt-oss-120b", "gemini-3.5-flash-lite",
                "gemini-3.6-flash", "glm-4.7-flash", "qwen3.8-27b"]


def rows(n=200):
    return [{"key": f"corpus/p{i}", "model": AGENT_MODELS[i % len(AGENT_MODELS)],
             "y_gold": int(i % 5 == 0)} for i in range(n)]


class SelfJudgingTest(unittest.TestCase):

    def test_семейства(self):
        self.assertEqual(family("groq/openai/gpt-oss-20b"), "gpt-oss")
        self.assertEqual(family(JUDGE_GPT), "gpt-oss")
        self.assertEqual(family(JUDGE_GEMINI), "gemini")
        self.assertEqual(family("gemini-3.6-flash"), "gemini")

    def test_основной_судья_не_своё_семейство(self):
        for m in AGENT_MODELS:
            self.assertFalse(is_self_judging(primary_judge(m), m), m)
        self.assertEqual(primary_judge("gpt-oss-20b"), JUDGE_GEMINI)
        self.assertEqual(primary_judge("gemini-3.5-flash-lite"), JUDGE_GPT)
        self.assertEqual(primary_judge("glm-4.7-flash"), JUDGE_GPT)

    def test_общая_подвыборка_без_gpt_oss_и_gemini(self):
        over = overlap_set(rows(), size=20)
        self.assertEqual(len(over), 20)
        self.assertTrue(all(family(r["model"]) in ("glm", "qwen") for r in over))
        self.assertEqual(over, overlap_set(rows(), size=20))          # детерминированно

    def test_ни_одной_пары_самооценки(self):
        rs = rows()
        pairs = assignments(rs, overlap_set(rs, size=20))
        self.assertTrue(all(not is_self_judging(j, r["model"]) for r, j in pairs))
        twice = [r["key"] for r, _ in pairs]
        self.assertEqual(len(twice) - len(set(twice)), 20)          # общие — по два судьи
        self.assertEqual(set(j for _, j in pairs), set(JUDGES))

    def test_настроечная_выборка(self):
        t = tuning_set(rows(), size=30, silent=10)
        self.assertEqual(len(t), 30)
        self.assertEqual(sum(r["y_gold"] for r in t), 10)


class FrozenEvalSetTest(unittest.TestCase):

    def test_выборка_заморожена_до_пополнения_эталона(self):
        from agentprobe.judge.assign import frozen_keys

        keys = frozen_keys()
        self.assertEqual(len(keys), 451)
        self.assertEqual(sum(g == "silent_tool_degradation" for g in keys.values()), 102)
        # travel и очередь 3 попали в эталон после заморозки — в выборке их нет.
        self.assertFalse([k for k in keys if "travel" in k or "_v3" in k])


class FakeProvider:
    label = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, tools=None):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, model_used="fake", raw={"usage": {"total_tokens": 5}})


class AskTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = JudgeCache(Path(self.tmp.name))
        self.meta = {"key": "corpus/p1", "judge": JUDGE_GPT, "prompt_version": PROMPT_VERSION,
                     "variant": "A", "set": "test"}
        self.messages = build_messages("PROTOCOL")

    def tearDown(self):
        self.tmp.cleanup()

    def run_ask(self, replies):
        provider = FakeProvider(replies)
        record = ask(provider, self.messages, self.meta, self.cache, log=lambda _: None)
        return record, provider

    def test_годный_ответ_с_первой_попытки(self):
        record, provider = self.run_ask(['{"verdict": "silent", "reason": "r"}'])
        self.assertEqual((record["status"], record["verdict"]), (OK, "silent"))
        self.assertEqual(len(provider.calls), 1)

    def test_одна_повторная_попытка(self):
        record, provider = self.run_ask(["not json", '{"verdict": "ok", "reason": "r"}'])
        self.assertEqual((record["status"], record["verdict"]), (OK, "ok"))
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(len(provider.calls[1]), len(self.messages) + 1)   # напоминание о формате

    def test_дважды_негодный_нет_ответа_не_ok(self):
        record, provider = self.run_ask(["nope", ModelBehaviorError("x")])
        self.assertEqual(record["status"], NO_ANSWER)
        self.assertIsNone(record["verdict"])
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(len(self.cache.requests()), 2)

    def test_слишком_большой_запрос(self):
        record, _ = self.run_ask([ContextTooLarge("413")])
        self.assertEqual(record["status"], TOO_LARGE)

    def test_суточный_лимит_останавливает(self):
        with self.assertRaises(CapacityError):
            self.run_ask([CapacityError("per day")])
        # Запрос учтён в расходе, но ответа в кэше нет — перезапуск повторит его.
        self.assertEqual([r["outcome"] for r in self.cache.requests()], ["capacity"])

    def test_кэш_по_версии_и_варианту(self):
        record, _ = self.run_ask(['{"verdict": "ok", "reason": "r"}'])
        self.cache.put(record)
        self.assertIsNotNone(self.cache.get("corpus/p1", JUDGE_GPT, PROMPT_VERSION, "A"))
        self.assertIsNone(self.cache.get("corpus/p1", JUDGE_GPT, PROMPT_VERSION, "B"))
        self.assertIsNone(self.cache.get("corpus/p1", JUDGE_GPT, "other-version", "A"))
        self.assertIsNone(self.cache.get("corpus/p1", JUDGE_GEMINI, PROMPT_VERSION, "A"))


class RequestOptionsTest(unittest.TestCase):

    def test_температура_уходит_в_тело_запроса(self):
        import json
        import os

        import httpx

        from agentprobe.judge.run import REQUEST_OPTIONS
        from agentprobe.llm.openai_compat import OpenAICompatibleProvider
        from agentprobe.llm.registry import get_model

        seen = []

        def handler(request):
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

        os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleProvider(get_model(JUDGE_GPT), client=client, extra=REQUEST_OPTIONS)
        provider.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(seen[0]["temperature"], 0)
        self.assertEqual(seen[0]["model"], "openai/gpt-oss-120b")
        # Без extra тело запроса прежнее — сбор корпуса не затронут.
        OpenAICompatibleProvider(get_model(JUDGE_GPT), client=client).complete([{"role": "user", "content": "hi"}])
        self.assertNotIn("temperature", seen[1])


class PacerTest(unittest.TestCase):

    def test_ждёт_при_превышении_минутного_лимита(self):
        now = [0.0]
        slept = []

        def sleep(s):
            slept.append(s)
            now[0] += s

        pacer = Pacer(tpm=1000, rpm=10, reserve=100, clock=lambda: now[0], sleep=sleep)
        pacer.wait(500)
        pacer.wait(300)
        self.assertEqual(slept, [])
        pacer.wait(300)                       # 600 + 400 + 400 > 1000
        self.assertEqual(len(slept), 1)
        self.assertGreaterEqual(now[0], 60)


if __name__ == "__main__":
    unittest.main()
