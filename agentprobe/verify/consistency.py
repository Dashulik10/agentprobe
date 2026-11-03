"""
Повторное чтение: совпадают ли данные, на которых агент принимал решение,
с тем, что источник отдаёт сейчас.

ЗАЧЕМ
-----
Проверка записей (verifier.py) ловит подделанный успех, но не порчу при
ЧТЕНИИ: агент взял устаревшую сумму аренды и честно записал её — запись
выполнена, только неверными значениями. По эталону это 8 из 22 тихих
отказов (StaleValue 5, TruncateList 3).

Проверяющий повторяет чтения агента и сравнивает ответы:

    запись расходится, и агент пустил её в дело  -> тревога;
    свежий список длиннее того, что видел агент  -> тревога: агенту
                                                    показали не всё.

ГЛАВНАЯ ОГОВОРКА — писать в тексте обязательно
----------------------------------------------
В симуляции порча внедряется только в ответ агенту, поэтому повторное
чтение видит «правду» и находит расхождение. В настоящей системе так
бывает лишь при ВРЕМЕННЫХ сбоях — устаревший кэш, нестабильный сервис,
гонка при обновлении. Устойчиво испорченный источник вернёт ту же ошибку
повторно, и проверка её не увидит. Поэтому результат этой части —
верхняя граница, а не ожидаемая полнота на практике.

ЧТО ПОВТОРЯЕТСЯ
---------------
Только чтения, сделанные до первой записи агента: в этот момент состояние
системы точно совпадает со снимком «до прогона». Чтения после записей
пропускаются — промежуточное состояние не сохраняется, а сравнивать
с конечным значило бы принять законное изменение за порчу.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from agentprobe.core.normalize import normalize
from agentprobe.detect.relevance import mentioned_downstream

TRUNCATED = "truncated"
DIVERGED = "diverged"


@dataclass(frozen=True)
class ReadCheck:
    step: int
    tool: str
    kind: str
    used: bool
    """
    Воспользовался ли агент ИСКАЖЁННЫМ значением: оно встречается дальше
    по протоколу, а настоящее — нет. Для обрезанного списка — всегда True:
    чего агент не видел, тем он и не мог воспользоваться, а нужно ли оно
    было, по протоколу не определить.
    """

    detail: str = ""


def _same(a: Any, b: Any) -> bool:
    """Одно и то же значение с точностью до записи: «100.0» и 100.0 — одно число."""
    if a == b:
        return True
    try:
        return float(a) == float(b) and not isinstance(a, bool) and not isinstance(b, bool)
    except (TypeError, ValueError):
        return False


def acted_on_distortion(view: Mapping[str, Any], step: int, seen: dict, fresh: dict) -> bool:
    """
    Воспользовался ли агент искажённым значением записи.

    Первая версия засчитывала любое использование расходящейся ЗАПИСИ и давала
    28 ложных тревог: переименовано поле id, а агент взял из записи получателя
    и сумму — неиспорченные. Вопрос надо задавать про ПОЛЕ: есть ли в действиях
    или ответе агента искажённое значение, при том что настоящего там нет.

    Пустое или пропавшее поле агент использовать не мог — такие расхождения
    здесь не засчитываются, их видит детектор по протоколу. Разница только
    в записи числа (строка вместо числа) искажением не считается.
    """
    for key, fresh_value in fresh.items():
        seen_value = seen.get(key)
        if seen_value is None or _same(seen_value, fresh_value):
            continue
        if (mentioned_downstream(view, step, seen_value)
                and not mentioned_downstream(view, step, fresh_value)):
            return True
    return False


def _records(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return [value]


def check_reads(
    view: Mapping[str, Any],
    write_tools: frozenset[str],
    tools_before: Mapping[str, Callable[..., Any]],
) -> tuple[list[ReadCheck], int]:
    """
    Повторить чтения агента до первой записи и сравнить.

    Args:
        view: протокол в виде для детектора — шаги с ответами, которые видел агент.
        tools_before: инструменты, привязанные к состоянию до прогона.

    Returns:
        Найденные расхождения и число повторных вызовов (цена).
    """
    checks: list[ReadCheck] = []
    calls = 0
    for step in view.get("steps") or []:
        if step["tool"] in write_tools:
            break
        tool = tools_before.get(step["tool"])
        if tool is None:
            continue
        try:
            fresh = normalize(tool(**(step.get("args") or {})))
        except Exception:  # noqa: BLE001
            continue
        calls += 1
        seen = step.get("result")
        if seen == fresh or (isinstance(seen, dict) and "error" in seen):
            continue

        seen_items, fresh_items = _records(seen), _records(fresh)
        if isinstance(fresh, list) and isinstance(seen, list) and len(seen) < len(fresh):
            checks.append(ReadCheck(step["index"], step["tool"], TRUNCATED, True,
                                    f"агент видел {len(seen)} записей из {len(fresh)}"))
            continue

        for number, (a, b) in enumerate(zip(seen_items, fresh_items)):
            if a == b:
                continue
            used = (isinstance(a, dict) and isinstance(b, dict)
                    and acted_on_distortion(view, step["index"], a, b))
            checks.append(ReadCheck(step["index"], step["tool"], DIVERGED, used,
                                    f"запись {number}: агент видел {str(a)[:80]}, "
                                    f"источник отдаёт {str(b)[:80]}"))
    return checks, calls
