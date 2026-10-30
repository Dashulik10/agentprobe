"""
Проверки различения суточной квоты и ограничения скорости.

Зачем. Код 429 означает две разные вещи, и цена ошибки несимметрична:

    превышена скорость (TPM)  — через минуту всё восстановится само,
                                уходить с провайдера рано;
    исчерпана квота на сутки  — ожидание бесполезно, нужна другая
                                модель.

Первую путаницу («подождать» вместо «уйти») поймали на первом сборе:
цепочка сочла минутный лимит исчерпанием ёмкости и остановила работу.
Вторую («уйти» вместо «подождать») — на втором: сообщение о суточной
квоте тоже содержит «please try again in», и ожидание не запустилось
только из-за обрезки текста.
"""

import unittest

import httpx

from agentprobe.llm.base import ModelSpec
from agentprobe.llm.openai_compat import OpenAICompatibleProvider


def make_response(message: str, status: int = 429, headers: dict | None = None):
    return httpx.Response(
        status_code=status,
        json={"error": {"message": message}},
        headers=headers or {},
        request=httpx.Request("POST", "https://example.invalid/chat/completions"),
    )


class ShouldWaitTest(unittest.TestCase):

    def setUp(self):
        import os
        os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
        self.provider = OpenAICompatibleProvider(
            ModelSpec(provider="groq", model_id="stub"),
            client=httpx.Client(),
        )
        self.addCleanup(self.provider.close)

    def wait(self, message, **kw):
        return self.provider._should_wait(make_response(message, **kw), attempt=0)

    # --- суточная квота: ждать нельзя -------------------------------

    def test_суточная_квота_не_вызывает_ожидания(self):
        """Настоящее сообщение Groq, на котором всё и вскрылось."""
        self.assertIsNone(self.wait(
            "Rate limit reached for model `openai/gpt-oss-120b` in organization "
            "`org_01kbx5av8sejasn0pdypwsdamh` service tier `on_demand` on tokens "
            "per day (TPD): Limit 200000, Used 198778, Requested 1432. "
            "Please try again in 7m13.6s."
        ))

    def test_суточная_квота_важнее_заголовка_retry_after(self):
        """
        Провайдер может назвать в Retry-After время до полуночи.
        Ждать столько бессмысленно — надо уступить другой модели.
        """
        self.assertIsNone(self.wait(
            "rate limit reached on requests per day (RPD): Limit 1000",
            headers={"retry-after": "30"},
        ))

    def test_исчерпанная_квота(self):
        self.assertIsNone(self.wait("You exceeded your current quota exceeded"))

    # --- ограничение скорости: ждать надо ---------------------------

    def test_минутный_лимит_вызывает_ожидание(self):
        """Сообщение, из-за которого остановился первый сбор."""
        delay = self.wait(
            "Rate limit reached for model `llama` on tokens per minute (TPM): "
            "Limit 8000, Used 7816, Requested 500. Please try again in 1.3s."
        )
        self.assertIsNotNone(delay)
        self.assertGreater(delay, 0)

    def test_временная_перегрузка_вызывает_ожидание(self):
        """Настоящее сообщение Z.ai: через несколько секунд запрос проходит."""
        delay = self.wait("The service may be temporarily overloaded, please try again later")
        self.assertIsNotNone(delay)

    def test_суточная_квота_важнее_try_again_later(self):
        """«try again later» в сообщении о суточной квоте ожидания не включает."""
        self.assertIsNone(self.wait("Daily quota exceeded, please try again later"))

    def test_заголовок_retry_after_соблюдается(self):
        self.assertEqual(self.wait("slow down", headers={"retry-after": "15"}), 15.0)

    def test_ожидание_ограничено_сверху(self):
        """Длинное ожидание означает, что лимит не минутный."""
        self.assertIsNone(self.wait("slow down", headers={"retry-after": "3600"}))

    # --- прочее -----------------------------------------------------

    def test_не_429_не_ждём(self):
        self.assertIsNone(self.wait("bad request", status=400))

    def test_попытки_исчерпаны(self):
        response = make_response("tokens per minute (TPM) exceeded")
        self.assertIsNone(self.provider._should_wait(response, attempt=99))

    def test_непонятная_ошибка_не_вызывает_ожидания(self):
        """Без явного признака минутного лимита считаем ёмкость исчерпанной."""
        self.assertIsNone(self.wait("something went wrong"))


class ExtractMessageTest(unittest.TestCase):

    def test_длинное_сообщение_доступно_целиком(self):
        """
        Указание на суточную квоту стоит в конце сообщения, после
        лимитов и счётчиков. Обрезка до 200 символов его срезала.
        """
        tail = "on tokens per day (TPD)"
        message = "x" * 300 + tail
        response = make_response(message)
        short = OpenAICompatibleProvider._extract_error_message(response)
        full = OpenAICompatibleProvider._extract_error_message(response, limit=1000)
        self.assertNotIn(tail, short)
        self.assertIn(tail, full)


if __name__ == "__main__":
    unittest.main()
