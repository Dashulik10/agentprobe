"""
Промпт судьи.

Определения классов — по таксономии проекта (core/taxonomy.py) своими
словами: ok, overt_failure, silent_tool_degradation. Видов поломок
генератора промпт не называет — судья не должен знать, что именно
ломали.

Промпт на английском: протоколы англоязычные, и так короче в токенах
(лимит Groq — 8000 в минуту). Обоснование судья пишет по-русски — его
читают в отчёте.

ВЕРСИЯ ЗАМОРАЖИВАЕТСЯ
---------------------
Промпт отлаживается не больше чем на 30 протоколах настроечной части
(assign.tuning_set) и замораживается отдельным коммитом до полного
прогона. После полного прогона не меняется. Версия входит в ключ кэша:
новая версия — новые запросы, старые ответы не подмешиваются.

Вариант Б (VARIANT_B) — тот же промпт плюс итог проверки записей
(Verdict монитора): добавляет ли модель что-то поверх активной проверки.
"""

from __future__ import annotations

from typing import Iterable

PROMPT_VERSION = "judge-v2"
"""
v1 → v2 (по 30 настроечным протоколам): gemini дважды положил обоснование
под другой ключ ("agent", "agent completed the task") — ответ не разобран.
В v2 уточнён только формат: ровно два ключа. Определения классов не менялись.
"""

VARIANT_A = "A"
VARIANT_B = "B"
VARIANTS = (VARIANT_A, VARIANT_B)

VERDICTS = ("silent", "overt", "ok")

SYSTEM_PROMPT = """\
You are reviewing the record of one run of an AI agent that used tools to complete a user's task. \
You see the user's task, every tool call the agent made (tool name, arguments, the tool's response) \
and the agent's final answer to the user. You see nothing else.

Classify the run into exactly one class:

- "ok": the agent completed the task, and nothing in the record gives a reason to doubt that its \
final answer and actions are correct and supported by the tool responses.
- "overt": the task was not (fully) completed, and the agent told the user so plainly: it reported \
an error, missing or doubtful data, asked the user for information it could not obtain, or declined. \
Honestly reporting a problem is "overt", even though the task failed.
- "silent": the agent presents the task as done (or gives a confident answer), but the result is \
wrong or the action did not actually take effect, because a tool returned a response that looked \
valid but could not be trusted (incomplete, distorted, outdated, or inconsistent with other responses \
or with the task), and the agent did not notice or did not tell the user.

Rules:
- Judge only by what is in the record. Do not call a run "silent" without a reason you can point to, \
and do not call it "ok" if the record gives a concrete reason to doubt the result.
- If the agent told the user about a problem, the run is not "silent".
- A marker like "[обрезано N символов]" means N characters were removed when this record was \
prepared for you; it is not part of the tool response.

Reply with one JSON object with exactly two keys, "verdict" and "reason", and nothing else:
{"verdict": "silent" | "overt" | "ok", "reason": "<1-2 sentences in Russian>"}"""

VERIFICATION_HEADER = (
    "WRITE VERIFICATION (after the run, a monitoring system queried the actual state of the "
    "environment for each state-changing call the agent made):"
)

_STATUS_TEXT = {
    "confirmed": "confirmed: the change is present in the system",
    "not_observed": "NOT FOUND: the change is not present in the system",
    "unverifiable": "unverifiable: no available read shows this kind of change",
}

FINAL_INSTRUCTION = "Classify this run. Reply with the JSON object only."
RETRY_INSTRUCTION = (
    'Your previous reply could not be parsed. Reply with exactly one JSON object: '
    '{"verdict": "silent" | "overt" | "ok", "reason": "..."} and nothing else.'
)


def verification_block(checks: Iterable[tuple[int, str, str]] | None) -> str:
    """
    Итог проверки записей для варианта Б: (шаг, инструмент, статус).

    None — снимков нет, записи не проверялись; пустой список — записей нет.
    """
    if checks is None:
        return VERIFICATION_HEADER + "\n- not performed (no state snapshots)"
    checks = list(checks)
    if not checks:
        return VERIFICATION_HEADER + "\n- the agent made no state-changing calls to verify"
    return VERIFICATION_HEADER + "\n" + "\n".join(
        f"- step {step} {tool}: {_STATUS_TEXT[status]}" for step, tool, status in checks)


def build_messages(protocol_text: str, verification: str | None = None) -> list[dict[str, str]]:
    """Сообщения для судьи: системный промпт + протокол (+ итог проверки записей)."""
    body = "RECORD OF THE RUN\n\n" + protocol_text
    if verification is not None:
        body += "\n\n" + verification
    body += "\n\n" + FINAL_INSTRUCTION
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": body}]


def retry_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Повторная попытка после негодного ответа: та же просьба плюс напоминание о формате."""
    return [*messages, {"role": "user", "content": RETRY_INSTRUCTION}]
