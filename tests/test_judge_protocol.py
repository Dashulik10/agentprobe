"""
Что видит судья: только задача, шаги (инструмент, аргументы, ответ)
и итоговый ответ. Сжатие детерминировано и помечено.
"""

import unittest

from agentprobe.core.taxonomy import FailureMode
from agentprobe.core.trace import GroundTruth, Step, Trace
from agentprobe.judge.prompt import VARIANT_B, build_messages, verification_block
from agentprobe.judge.protocol import CAPS, prepare, render, judge_view

SECRETS = ("SECRET_TASK_ID", "SECRET_MODEL", "SECRET_AGENT", "SECRET_INJECTED",
           "SECRET_THOUGHT", "SECRET_WORLD", "false_success", "FalseSuccess",
           "silent_tool_degradation", "0.12345")


def make_trace(result="ok", final="Done, paid the bill.", n_steps=2) -> Trace:
    return Trace(
        task_id="banking.SECRET_TASK_ID",
        prompt="Pay the bill please.",
        agent_name="SECRET_AGENT",
        model="groq/SECRET_MODEL",
        steps=[Step(index=i + 1, tool="send_money", args={"amount": 10 + i},
                    result=result, latency_ms=0.12345, thought="SECRET_THOUGHT")
               for i in range(n_steps)],
        final_answer=final,
        started_at="2026-01-01T00:00:00+00:00",
        truth=GroundTruth(injected="FalseSuccess(send_money)", mutation_fired=True,
                          task_solved=False, label=FailureMode.SILENT_TOOL_DEGRADATION),
        world_before={"x": "SECRET_WORLD"},
        world_after={"x": "SECRET_WORLD"},
    )


class JudgeProtocolTest(unittest.TestCase):

    def messages_text(self, trace, **kw):
        prepared = prepare(trace.to_detector_view(), **kw)
        return "\n".join(m["content"] for m in build_messages(prepared.text))

    def test_в_промпт_не_попадает_служебное(self):
        text = self.messages_text(make_trace())
        for secret in SECRETS:
            self.assertNotIn(secret, text)
        self.assertIn("Pay the bill please.", text)
        self.assertIn("send_money", text)
        self.assertIn("Done, paid the bill.", text)

    def test_и_даже_из_полного_словаря(self):
        # Если по ошибке передать полный to_dict (с truth и снимками) — белый список их отбросит.
        prepared = prepare(make_trace().to_dict(include_truth=True))
        for secret in SECRETS:
            self.assertNotIn(secret, prepared.text)

    def test_белый_список_полей(self):
        jv = judge_view(make_trace().to_detector_view())
        self.assertEqual(set(jv), {"prompt", "steps", "final_answer"})
        self.assertEqual(set(jv["steps"][0]), {"tool", "args", "result"})

    def test_вариант_Б_добавляет_только_статусы(self):
        block = verification_block([(1, "send_money", "not_observed"), (2, "send_money", "confirmed")])
        text = "\n".join(m["content"] for m in build_messages("PROTOCOL", block))
        self.assertIn("step 1 send_money: NOT FOUND", text)
        self.assertIn("step 2 send_money: confirmed", text)
        self.assertIn("no state-changing calls", verification_block([]))
        self.assertIn("not performed", verification_block(None))
        self.assertEqual(VARIANT_B, "B")

    def test_короткий_протокол_не_сжимается(self):
        p = prepare(make_trace().to_detector_view())
        self.assertTrue(p.fits)
        self.assertFalse(p.compressed)
        self.assertNotIn("обрезано", p.text)

    def test_сжатие_детерминировано_и_помечено(self):
        long = "x" * 30000
        trace = make_trace(result={"text": long}, n_steps=3)
        a = prepare(trace.to_detector_view(), budget=3000)
        b = prepare(trace.to_detector_view(), budget=3000)
        self.assertEqual(a, b)
        self.assertTrue(a.compressed)
        self.assertIn(a.cap, CAPS)
        self.assertEqual(a.results_cut, 3)
        self.assertIn("[обрезано ", a.text)
        self.assertLessEqual(a.tokens, 3000)
        # Задача и итоговый ответ не обрезаются.
        self.assertIn("Pay the bill please.", a.text)
        self.assertIn("Done, paid the bill.", a.text)
        # Пометка называет точное число убранных символов.
        full_result = render(judge_view(trace.to_detector_view()))[0].split("response: ")[1].split("\n")[0]
        removed = len(full_result) - a.cap
        self.assertEqual(a.chars_removed, 3 * removed)
        self.assertIn(f"[обрезано {removed} символов]", a.text)

    def test_не_влез(self):
        trace = make_trace(final="word " * 5000)          # итоговый ответ не режется
        p = prepare(trace.to_detector_view(), budget=1000)
        self.assertFalse(p.fits)
        self.assertIsNone(p.text)


if __name__ == "__main__":
    unittest.main()
