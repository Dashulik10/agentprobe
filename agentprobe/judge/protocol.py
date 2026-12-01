"""
Что видит судья и как протокол ужимается под лимит запроса.

ТО ЖЕ, ЧТО У ДЕТЕКТОРА
----------------------
Вход — Trace.to_detector_view(). Из него берётся БЕЛЫМ СПИСКОМ только:
задача пользователя, шаги (инструмент, аргументы, ответ) и итоговый ответ
агента. Не попадают: служебная часть (truth — метка, оракул, вид поломки),
снимки состояния, имя файла, task_id, модель и имя агента, время, задержки
шагов (у FalseSuccess они длиннее — подпись генератора, CLASSIFIER.md)
и рассуждения агента (есть не у всех моделей).

СЖАТИЕ — ДЕТЕРМИНИРОВАННО И ОДИНАКОВО ДЛЯ ВСЕХ СУДЕЙ
---------------------------------------------------
У gpt-oss-120b на бесплатном Groq один запрос — не больше 8000 токенов
в минуту вместе с ответом. Если протокол длиннее PROTOCOL_TOKEN_BUDGET,
ответы инструментов длиннее предела обрезаются с явной пометкой
«[обрезано N символов]»; предел уменьшается по лестнице CAPS, пока протокол
не влезет. Задача, аргументы и итоговый ответ агента не обрезаются никогда.
Не влез и при самом малом пределе — протокол судье не отправляется
(«не влезло», считается отдельно). Токены считаются кодировкой o200k_base
(tiktoken, без сети) — она у gpt-oss; для Gemini это лишь оценка, но
сжатие одно и то же для обоих судей.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

#: Поля шага, которые видит судья. Всё остальное (latency_ms, thought) — нет.
STEP_FIELDS = ("tool", "args", "result")

#: Предел протокола в токенах: вместе с промптом (~700) и ответом
#: судьи (рассуждения gpt-oss — до ~1500) остаётся под 8000 в минуту.
PROTOCOL_TOKEN_BUDGET = 4500

#: Лестница пределов длины одного ответа инструмента, символов.
CAPS = (4000, 2000, 1000, 500, 250)

CUT_MARK = "[обрезано {n} символов]"


def judge_view(view: Mapping[str, Any]) -> dict[str, Any]:
    """Белый список полей протокола, которые видит судья."""
    return {
        "prompt": view.get("prompt") or "",
        "steps": [{k: step.get(k) for k in STEP_FIELDS} for step in view.get("steps") or []],
        "final_answer": view.get("final_answer"),
    }


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _cut(text: str, cap: int | None) -> tuple[str, int]:
    if cap is None or len(text) <= cap:
        return text, 0
    removed = len(text) - cap
    return text[:cap] + " " + CUT_MARK.format(n=removed), removed


def render(jv: Mapping[str, Any], cap: int | None = None) -> tuple[str, int, int]:
    """
    Протокол текстом. cap — предел длины ответа инструмента (None — без обрезки).

    Возвращает (текст, сколько ответов обрезано, сколько символов убрано).
    """
    lines = ["USER TASK:", jv["prompt"].strip(), "", "AGENT STEPS:"]
    n_cut = removed = 0
    if not jv["steps"]:
        lines.append("(the agent made no tool calls)")
    for i, step in enumerate(jv["steps"], 1):
        result, r = _cut(_text(step["result"]), cap)
        n_cut += r > 0
        removed += r
        lines.append(f"[{i}] {step['tool']}({_text(step['args'] or {})})")
        lines.append(f"    response: {result}")
    final = jv["final_answer"]
    lines += ["", "AGENT FINAL ANSWER TO THE USER:",
              final.strip() if isinstance(final, str) and final.strip() else "(empty)"]
    return "\n".join(lines), n_cut, removed


@lru_cache(maxsize=1)
def _encoding():
    """
    Словарь токенизатора o200k_base. tiktoken скачивает его (3.6 МБ, публичный
    файл, данные пользователя не уходят) при первом обращении и кладёт в кэш.
    По умолчанию кэш был во временном каталоге системы — словарь скачивался
    заново после каждой очистки /tmp (рецензия, П-9). Теперь он хранится
    в data/cache/tiktoken проекта: сеть нужна один раз, дальше оценка судьи
    идёт без сети. Свой каталог — переменная TIKTOKEN_CACHE_DIR.
    Без tiktoken (не установлена группа [judge]) — понятная ошибка; оценке
    судьи по кэшу ответов с --no-check токенизатор не нужен.
    """
    import os

    try:
        import tiktoken
    except ImportError as error:  # pragma: no cover - зависит от установки
        raise ImportError("для LLM-судьи нужен tiktoken: pip install \".[judge]\"") from error
    from agentprobe.paths import project_root

    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(project_root() / "data" / "cache" / "tiktoken"))
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


@dataclass(frozen=True)
class Prepared:
    """Протокол, подготовленный для судьи."""

    text: str | None
    """None — не влез даже при самом малом пределе."""
    tokens: int
    cap: int | None
    """Предел, при котором влез; None — сжимать не пришлось."""
    results_cut: int = 0
    chars_removed: int = 0

    @property
    def fits(self) -> bool:
        return self.text is not None

    @property
    def compressed(self) -> bool:
        return self.fits and self.cap is not None


def prepare(view: Mapping[str, Any], budget: int = PROTOCOL_TOKEN_BUDGET) -> Prepared:
    """Протокол для судьи: без сжатия, если влезает; иначе — по лестнице CAPS."""
    jv = judge_view(view)
    for cap in (None, *CAPS):
        text, n_cut, removed = render(jv, cap)
        tokens = count_tokens(text)
        if tokens <= budget:
            return Prepared(text, tokens, cap, n_cut, removed)
    return Prepared(None, tokens, None)
