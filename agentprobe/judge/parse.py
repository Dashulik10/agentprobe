"""
Разбор ответа судьи — строго JSON {"verdict": ..., "reason": ...}.

Терпимо только к обёртке: блок ```json … ``` и текст вокруг одного
объекта. Всё остальное (нет объекта, неизвестный вердикт, нет reason,
два разных объекта) — негодный ответ: одна повторная попытка, потом
«нет ответа». Угадывать вердикт по словам («looks silent») нельзя —
это подменило бы ответ судьи нашим разбором.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from agentprobe.judge.prompt import VERDICTS


class JudgeParseError(ValueError):
    """Ответ судьи не разобран."""


@dataclass(frozen=True)
class JudgeAnswer:
    verdict: str
    reason: str


def _objects(text: str):
    """Все JSON-объекты верхнего уровня в тексте."""
    decoder = json.JSONDecoder()
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            yield obj
        i = end


def parse_answer(text: str | None) -> JudgeAnswer:
    if not text or not text.strip():
        raise JudgeParseError("пустой ответ")
    candidates = [o for o in _objects(text) if "verdict" in o]
    if not candidates:
        raise JudgeParseError("нет JSON-объекта с полем verdict")
    if len({json.dumps(o, sort_keys=True) for o in candidates}) > 1:
        raise JudgeParseError("несколько разных объектов")
    obj = candidates[0]
    verdict = obj.get("verdict")
    if not isinstance(verdict, str) or verdict.strip().lower() not in VERDICTS:
        raise JudgeParseError(f"неизвестный вердикт: {verdict!r}")
    reason = obj.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise JudgeParseError("нет обоснования (reason)")
    return JudgeAnswer(verdict.strip().lower(), reason.strip())
