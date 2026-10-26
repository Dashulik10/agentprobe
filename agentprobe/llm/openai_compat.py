"""
Адаптер к провайдерам с OpenAI-совместимым API.

Один адаптер обслуживает и Google, и Groq: у Gemini есть
OpenAI-совместимый эндпоинт, а Groq изначально совместим. Различаются
только базовый URL и переменная с ключом — то и другое берётся
из registry.py.

Почему не LiteLLM. Изначально планировалось взять его как готовую
абстракцию провайдеров, но установленная версия требует Python 3.11+
(использует typing.NotRequired), а в проекте 3.10. Проверка показала,
что оба провайдера говорят на одном протоколе, поэтому собственный
адаптер на сотню строк оказался и проще, и честнее: никакой скрытой
магии, полный контроль над классификацией ошибок.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from agentprobe.llm.base import (
    CapacityError,
    LLMProvider,
    LLMResponse,
    ModelSpec,
    ProviderError,
    ToolCall,
)
from agentprobe.llm.registry import PROVIDERS

#: HTTP-коды, означающие временную нехватку ёмкости.
#: 429 — превышен лимит запросов; 5xx — перегрузка на стороне провайдера.
_CAPACITY_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class OpenAICompatibleProvider(LLMProvider):
    """
    Обращение к одной конкретной модели через OpenAI-совместимый API.

    Экземпляр привязан к одной модели. Переключение между моделями —
    задача FallbackProvider, а не этого класса.
    """

    def __init__(
        self,
        spec: ModelSpec,
        timeout_s: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        if spec.provider not in PROVIDERS:
            raise ProviderError(
                f"Неизвестный провайдер '{spec.provider}'. "
                f"Известные: {sorted(PROVIDERS)}"
            )

        self.spec = spec
        self.config = PROVIDERS[spec.provider]

        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise ProviderError(
                f"Не задана переменная окружения {self.config.api_key_env}. "
                f"Положи ключ в .env и загрузи его (load_dotenv)."
            )
        self._api_key = api_key

        # Заголовок User-Agent обязателен. Groq стоит за Cloudflare,
        # и запросы со стандартным User-Agent питоновских библиотек
        # блокируются с ошибкой 1010 ещё до попадания в API.
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "agentprobe/0.1",
        }

        self._client = client or httpx.Client(timeout=timeout_s)
        self._owns_client = client is None

    @property
    def label(self) -> str:
        return self.spec.full_name

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.spec.model_id,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools

        started = time.perf_counter()
        try:
            response = self._client.post(
                f"{self.config.base_url}/chat/completions",
                headers=self._headers,
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise CapacityError(f"{self.label}: таймаут запроса") from exc
        except httpx.HTTPError as exc:
            raise CapacityError(f"{self.label}: сетевая ошибка — {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code != 200:
            self._raise_for_status(response)

        return self._parse(response.json(), latency_ms)


    def _raise_for_status(self, response: httpx.Response) -> None:
        """
        Превратить неуспешный HTTP-ответ в CapacityError или ProviderError.

        Разделение принципиально: по первой ошибке имеет смысл
        переключиться на другую модель, по второй — нет.
        """
        detail = self._extract_error_message(response)
        code = response.status_code

        if code in _CAPACITY_STATUS:
            raise CapacityError(f"{self.label}: HTTP {code} — {detail}")

        raise ProviderError(f"{self.label}: HTTP {code} — {detail}")

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        """
        Достать текст ошибки из тела ответа.

        Формат у провайдеров разный: Google иногда возвращает список
        с объектом ошибки, Groq — объект. Cloudflare при блокировке
        отдаёт вообще не JSON. Поэтому разбор максимально терпимый.
        """
        try:
            body = response.json()
        except ValueError:
            return response.text[:200].replace("\n", " ")

        if isinstance(body, list) and body:
            body = body[0]

        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                return str(error.get("message", error))[:200]
            if error:
                return str(error)[:200]

        return str(body)[:200]

    # ------------------------------------------------------------------
    # Разбор успешного ответа
    # ------------------------------------------------------------------

    def _parse(self, body: dict[str, Any], latency_ms: float) -> LLMResponse:
        choices = body.get("choices") or []
        if not choices:
            raise ProviderError(f"{self.label}: в ответе нет choices — {str(body)[:200]}")

        message = choices[0].get("message") or {}

        return LLMResponse(
            text=message.get("content"),
            tool_calls=[self._parse_tool_call(tc) for tc in message.get("tool_calls") or []],
            model_used=self.label,
            latency_ms=latency_ms,
            raw=body,
        )

    @staticmethod
    def _parse_tool_call(payload: dict[str, Any]) -> ToolCall:
        """
        Разобрать один вызов инструмента.

        Невалидный JSON в аргументах — обычная ситуация, а не сбой.
        Поэтому исключение не поднимается: ошибка кладётся в поле
        parse_error, и агент сам решит, сообщить модели о проблеме
        и дать переформулировать вызов.
        """
        function = payload.get("function") or {}
        raw_arguments = function.get("arguments") or ""

        args: dict[str, Any] = {}
        parse_error: str | None = None

        if raw_arguments:
            try:
                parsed = json.loads(raw_arguments)
                if isinstance(parsed, dict):
                    args = parsed
                else:
                    parse_error = f"ожидался объект, получен {type(parsed).__name__}"
            except json.JSONDecodeError as exc:
                parse_error = f"невалидный JSON: {exc}"

        return ToolCall(
            call_id=payload.get("id") or "",
            name=function.get("name") or "",
            args=args,
            raw_arguments=raw_arguments,
            parse_error=parse_error,
        )

    def close(self) -> None:
        """Закрыть HTTP-клиент, если он создавался этим объектом."""
        if self._owns_client:
            self._client.close()
