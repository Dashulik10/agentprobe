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
from typing import Any, Callable

import httpx

from agentprobe.llm.base import (
    CapacityError,
    ContextTooLarge,
    ModelBehaviorError,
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

#: Признаки запроса, который больше допустимого за раз (см. ContextTooLarge).
_TOO_LARGE_MARKERS = (
    "request too large",
    "context_length_exceeded",
    "maximum context length",
    "reduce your message size",
)

#: Признаки того, что провайдер отверг ОТВЕТ МОДЕЛИ, а не наш запрос.
#: Конфигурация при этом исправна, и повторять прогон имеет смысл.
_MODEL_BEHAVIOR_MARKERS = (
    "tool call validation failed",
    "not in request.tools",
    "invalid tool call",
    "failed to parse",
    "malformed function call",
    # Groq, 10.11.2026: «Parsing failed. The model generated output that could
    # not be parsed» — тот же случай другими словами; останавливал блок gpt.
    "could not be parsed",
    "failed_generation",
)

#: Признаки исчерпания СУТОЧНОЙ квоты. Проверяются ПЕРВЫМИ: такие
#: сообщения тоже содержат «please try again in», и без отдельной
#: проверки ожидание запустилось бы на лимите, который ожиданием
#: не снимается.
#:
#: Нужда выяснилась на втором сборе корпуса. Groq ответил «Rate limit
#: reached ... on tokens per day (TPD): Limit 200000», и ожидание
#: не запустилось только потому, что хвост сообщения не поместился
#: в обрезку до 200 символов. Полагаться на такое нельзя.
_DAILY_LIMIT_MARKERS = (
    "per day",
    "tpd",
    "rpd",
    "daily",
    "quota exceeded",
)

#: Признаки ограничения СКОРОСТИ, а не исчерпания суточной квоты.
#: Первое снимается ожиданием, второе — нет.
_RATE_LIMIT_MARKERS = (
    "per minute",
    "tokens per minute",
    "requests per minute",
    "tpm",
    "rpm",
    "rate limit reached",
    "please try again in",
    # Временная перегрузка на стороне провайдера. Z.ai отвечает так
    # на бесплатном уровне: «The service may be temporarily overloaded,
    # please try again later» — и через несколько секунд тот же запрос
    # проходит. Наблюдалось 31.10.2026 на первом же рабочем прогоне.
    "temporarily overloaded",
    "try again later",
)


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
        max_retries: int = 3,
        max_wait_s: float = 65.0,
        on_wait: Callable[[str, float, int], None] | None = None,
        extra: dict[str, Any] | None = None,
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

        self.max_retries = max_retries
        """
        Сколько раз переждать ограничение скорости, прежде чем
        признать ёмкость исчерпанной и уступить место другой модели.
        """

        self.max_wait_s = max_wait_s
        """
        Предельное ожидание за одну попытку. Чуть больше минуты:
        минутные окна за это время восстанавливаются целиком, а ждать
        дольше означало бы, что ограничение не минутное и ожиданием
        его не обойти.
        """

        self.on_wait = on_wait
        """Вызывается перед ожиданием: (модель, секунды, номер попытки)."""

        self.extra = dict(extra or {})
        """
        Дополнительные поля тела запроса, например {"temperature": 0}
        у LLM-судьи (agentprobe/judge/). Сбор корпуса их не задаёт.
        """

    @property
    def label(self) -> str:
        return self.spec.full_name

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """
        Отправить диалог модели.

        Временные ограничения скорости обрабатываются ожиданием, а не
        переключением на другую модель — см. _should_wait().
        """
        payload: dict[str, Any] = {
            **self.extra,
            "model": self.spec.model_id,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools

        for attempt in range(self.max_retries + 1):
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

            if response.status_code == 200:
                return self._parse(response.json(), latency_ms)

            wait_seconds = self._should_wait(response, attempt)
            if wait_seconds is None:
                self._raise_for_status(response)

            if self.on_wait is not None:
                self.on_wait(self.label, wait_seconds, attempt + 1)
            time.sleep(wait_seconds)

        # Попытки исчерпаны: ограничение оказалось не минутным.
        raise CapacityError(
            f"{self.label}: ограничение скорости не снялось за "
            f"{self.max_retries} попыток ожидания"
        )

    def _should_wait(self, response: httpx.Response, attempt: int) -> float | None:
        """
        Сколько секунд ждать перед повтором. None — ждать бессмысленно.

        ЗАЧЕМ ЭТО РАЗЛИЧЕНИЕ. Код 429 означает две совершенно разные
        вещи, и путать их дорого:

            исчерпана СУТОЧНАЯ квота  — ждать бесполезно, нужна
                                        другая модель;
            превышена скорость (TPM)  — через минуту всё восстановится
                                        само.

        Обнаружено при первом пакетном сборе: Groq вернул «Rate limit
        reached ... tokens per minute (TPM): Limit 8000, Used 7816»,
        цепочка сочла это исчерпанием ёмкости, ушла с провайдера
        насовсем и остановила сбор. Достаточно было подождать минуту.

        Различаем по заголовку Retry-After и по тексту сообщения.
        Если провайдер явно назвал время ожидания и оно разумное —
        ждём. Иначе считаем квоту исчерпанной.
        """
        if response.status_code != 429 or attempt >= self.max_retries:
            return None

        # Сообщение берём целиком, без обрезки: указание на суточную
        # квоту стоит в конце, после лимитов и счётчиков, и в короткий
        # отрывок не попадает.
        message = self._extract_error_message(response, limit=1000).lower()

        # Суточную квоту ожиданием не обойти. Проверяется до всего
        # остального, в том числе до заголовка Retry-After: провайдер
        # может назвать в нём время до полуночи, а ждать столько
        # бессмысленно — надо уступить место другой модели.
        if any(marker in message for marker in _DAILY_LIMIT_MARKERS):
            return None

        # Стандартный способ: провайдер сам сообщает, сколько ждать.
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                seconds = float(retry_after)
                if 0 < seconds <= self.max_wait_s:
                    return seconds
            except ValueError:
                pass

        # Запасной способ: распознать формулировку в тексте ошибки.
        # Ждём только при явном указании на ограничение в минуту.
        if any(marker in message for marker in _RATE_LIMIT_MARKERS):
            # Рост задержки: 20, 40, 60 секунд. Минутные окна
            # восстанавливаются целиком, дольше ждать незачем.
            return min(20.0 * (attempt + 1), self.max_wait_s)

        return None


    def _raise_for_status(self, response: httpx.Response) -> None:
        """
        Превратить неуспешный HTTP-ответ в CapacityError или ProviderError.

        Разделение принципиально: по первой ошибке имеет смысл
        переключиться на другую модель, по второй — нет.
        """
        detail = self._extract_error_message(response)
        code = response.status_code

        lowered = detail.lower()
        if code == 413 or any(marker in lowered for marker in _TOO_LARGE_MARKERS):
            raise ContextTooLarge(f"{self.label}: HTTP {code} — {detail}")

        if code in _CAPACITY_STATUS:
            raise CapacityError(f"{self.label}: HTTP {code} — {detail}")

        # Код 400 означает две разные вещи, и путать их нельзя:
        # негодный запрос с нашей стороны (конфигурация сломана,
        # надо падать) либо негодный ответ модели, который провайдер
        # отверг при проверке (конфигурация в порядке, прогон просто
        # не удался). Различаем по тексту сообщения.
        if any(marker in lowered for marker in _MODEL_BEHAVIOR_MARKERS):
            raise ModelBehaviorError(f"{self.label}: HTTP {code} — {detail}")

        raise ProviderError(f"{self.label}: HTTP {code} — {detail}")

    @staticmethod
    def _extract_error_message(response: httpx.Response, limit: int = 200) -> str:
        """
        Достать текст ошибки из тела ответа.

        Формат у провайдеров разный: Google иногда возвращает список
        с объектом ошибки, Groq — объект. Cloudflare при блокировке
        отдаёт вообще не JSON. Поэтому разбор максимально терпимый.
        """
        try:
            body = response.json()
        except ValueError:
            return response.text[:limit].replace("\n", " ")

        if isinstance(body, list) and body:
            body = body[0]

        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                return str(error.get("message", error))[:limit]
            if error:
                return str(error)[:limit]

        return str(body)[:limit]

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
