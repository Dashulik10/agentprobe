"""
Один запрос к судье: одна повторная попытка при негодном ответе.

Ошибки провайдера обрабатывает слой llm/ — здесь только их смысл для судьи:

    ContextTooLarge     — запрос больше лимита (413): «не влезло», в кэш;
    ModelBehaviorError  — провайдер отверг ответ модели: как негодный ответ;
    CapacityError       — лимит не снялся ожиданием (обычно суточный):
                          прогон останавливается, в кэш ничего не пишется,
                          перезапуск продолжит с этого места;
    ProviderError       — ошибка конфигурации: падаем громко.
"""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable

from agentprobe.judge.cache import NO_ANSWER, OK, TOO_LARGE, JudgeCache, input_sha
from agentprobe.judge.parse import JudgeParseError, parse_answer
from agentprobe.judge.protocol import count_tokens
from agentprobe.judge.prompt import retry_messages
from agentprobe.llm.base import CapacityError, ContextTooLarge, LLMProvider, ModelBehaviorError

#: Параметры запроса судьи. temperature 0 — ответ воспроизводим, насколько
#: это позволяет провайдер.
REQUEST_OPTIONS = {"temperature": 0}

#: Темп запросов по бесплатным лимитам: токенов и запросов в минуту
#: и запас на ответ (у gpt-oss он включает рассуждения).
PACING = {
    "groq/openai/gpt-oss-120b": {"tpm": 7500, "rpm": 25, "reserve": 1500},
    "google/gemini-3.5-flash-lite": {"tpm": 200_000, "rpm": 12, "reserve": 500},
}


class Pacer:
    """Не даёт превысить минутные лимиты: ждёт, а не ловит 429."""

    def __init__(self, tpm: int, rpm: int, reserve: int, clock=time.monotonic, sleep=time.sleep) -> None:
        self.tpm, self.rpm, self.reserve = tpm, rpm, reserve
        self.clock, self.sleep = clock, sleep
        self.sent: deque[tuple[float, int]] = deque()

    def wait(self, tokens: int) -> None:
        need = min(tokens + self.reserve, self.tpm)
        while True:
            now = self.clock()
            while self.sent and now - self.sent[0][0] >= 60:
                self.sent.popleft()
            used = sum(t for _, t in self.sent)
            if used + need <= self.tpm and len(self.sent) < self.rpm:
                self.sent.append((now, need))
                return
            self.sleep(max(0.5, 60 - (now - self.sent[0][0])))


#: Признаки суточного лимита: ожиданием не снимается — прогон останавливается.
DAILY_MARKERS = ("per day", "tpd", "rpd", "daily", "quota")


def is_daily_limit(exc: Exception) -> bool:
    return any(m in str(exc).lower() for m in DAILY_MARKERS)


def message_tokens(messages: list[dict[str, str]]) -> int:
    return sum(count_tokens(m["content"]) for m in messages)


def ask(provider: LLMProvider, messages: list[dict[str, str]], meta: dict[str, Any],
        cache: JudgeCache, pacer: Pacer | None = None,
        log: Callable[[str], None] = print) -> dict[str, Any]:
    """
    Спросить судью и вернуть запись для кэша (в кэш её пишет вызывающий).

    meta — key, judge, prompt_version, variant, set и сведения о сжатии.
    """
    record: dict[str, Any] = {**meta, "input_sha": input_sha(messages), "attempts": [],
                              "verdict": None, "reason": None}
    attempt_messages = messages
    for attempt in (1, 2):
        if pacer is not None:
            pacer.wait(message_tokens(attempt_messages))
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "judge": meta["judge"], "key": meta["key"], "variant": meta["variant"],
                 "prompt_version": meta["prompt_version"], "set": meta.get("set"), "attempt": attempt}
        try:
            response = provider.complete(attempt_messages)
        except CapacityError:
            cache.log_request({**entry, "outcome": "capacity"})
            raise
        except ContextTooLarge as exc:
            cache.log_request({**entry, "outcome": "too_large"})
            record.update(status=TOO_LARGE, error=str(exc)[:300])
            return record
        except ModelBehaviorError as exc:
            cache.log_request({**entry, "outcome": "model_behavior"})
            record["attempts"].append({"text": None, "error": str(exc)[:300]})
            log(f"  {meta['key']}: провайдер отверг ответ модели, попытка {attempt}")
            attempt_messages = retry_messages(messages)
            continue
        usage = (response.raw or {}).get("usage") or {}
        text = response.text
        try:
            answer = parse_answer(text)
        except JudgeParseError as exc:
            cache.log_request({**entry, "outcome": "unparsed", "usage": usage})
            record["attempts"].append({"text": text, "error": str(exc), "usage": usage})
            log(f"  {meta['key']}: ответ не разобран ({exc}), попытка {attempt}")
            attempt_messages = retry_messages(messages)
            continue
        cache.log_request({**entry, "outcome": "ok", "usage": usage})
        record["attempts"].append({"text": text, "usage": usage,
                                   "latency_ms": round(response.latency_ms)})
        record.update(status=OK, verdict=answer.verdict, reason=answer.reason,
                      model_used=response.model_used)
        return record
    record["status"] = NO_ANSWER
    return record
