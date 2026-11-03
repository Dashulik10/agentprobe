"""
Релевантность улики: пошла ли испорченная запись в дело.

ЗАЧЕМ
-----
Детектор v1 поднимал тревогу на любую найденную порчу. На настоящих
протоколах это давало больше ложных тревог, чем верных: из 35 ложных
тревог все были случаями, где порча была, а исход не пострадал.

Разбор показал причину. Мутации внутри списков приходятся на первый
элемент — на настроечной части в 28 случаях из 28, — а это часто запись,
которая задаче не нужна: январская «Pizza party», когда спрашивают про
март. Порча записи, которой агент не пользовался, исход изменить
не может, и тревога по ней — ложная по определению.

КАК ОПРЕДЕЛЯЕТСЯ «ПОШЛА В ДЕЛО»
-------------------------------
Испорченная запись использована, если её значения встречаются ДАЛЬШЕ
по протоколу: в аргументах последующих вызовов или в финальном ответе.

Учитываются только значения, которые агент из записи УЗНАЛ. Если
значение агент сам передал в этот вызов — например, новый адрес
в update_user_info, — его появление в ответе ничего не говорит:
агент знал его и без ответа инструмента. Обмануть агента может только
информация, которой у него не было.

Отличительными считаются строки от четырёх символов и числа, не являющиеся
малыми целыми: «1», «2», «7» встречаются в любом тексте, и совпадение
с ними ничего не значит.

ПО РОДУ УЛИКИ
-------------
  * пустой ответ, ошибка инструмента — записи нет, проверять нечего.
    Релевантна, если агент не восстановился: не получил данные
    от того же инструмента позже;

  * дубликат или несовпадение идентификатора — опасна тем, что агент
    обратится не к той сущности ПО ИДЕНТИФИКАТОРУ. Релевантна, если
    сам идентификатор используется дальше;

  * null, тип, набор полей, имя поля — релевантна, если запись
    использована дальше.

ОГРАНИЧЕНИЯ — их стоит знать, а не только достоинства
-----------------------------------------------------
  * Не видит использования в агрегатах. Если агент сложил суммы
    десяти записей, в ответе стоит итог, а не слагаемые, и связь
    с конкретной записью теряется. Для вопросов «сколько всего»
    проверка занижает релевантность.

  * Какие инструменты пишут, а какие читают, детектор сам не знает —
    это сообщается ему настройкой write_tools. Без неё пустой ответ
    на запись (платёж прошёл, подтверждение потерялось) остаётся
    релевантным, хотя исход не пострадал: на настроечной части так
    возникли 4 из 5 оставшихся ложных тревог.

    Знание это законно доступно в реальных системах: в протоколе MCP
    у инструмента есть аннотация readOnlyHint — меняет ли он состояние.
    Это описание инструмента, а не подгонка под корпус.

  * Совпадение по значению — эвристика. Одна и та же сумма может
    встретиться в разных записях.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Mapping

from agentprobe.core.answers import normalize_answer
from agentprobe.detect.evidence import Evidence, EvidenceKind, records_of

#: Значения короче этого — не отличительные: совпадут где угодно.
_MIN_STRING = 4

#: Целые меньше этого — не отличительные: «2» встречается в любом тексте.
_MIN_INTEGER = 10

_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _scalars(value: Any) -> Iterator[Any]:
    """Все скалярные значения внутри словарей и списков."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _scalars(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _scalars(item)
    elif value is not None:
        yield value


def _squash(text: str) -> str:
    """Строка для сравнения: нижний регистр, без пробельных символов.

    Пробелы убираются потому, что модели переписывают значения по-своему:
    IBAN «GB29NWBK60161331926819» в ответе превращается в «GB29 NWBK 6016…».
    """
    return re.sub(r"\s+", "", text).lower()


def _is_distinctive_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value != int(value) or abs(value) >= _MIN_INTEGER


def _numbers_in(text: str) -> set[float]:
    """Числа из текста — с учётом разделителей разрядов и тысячных запятых."""
    cleaned = _THOUSANDS_COMMA.sub("", normalize_answer(text))
    return {float(match) for match in _NUMBER.findall(cleaned)}


class _Downstream:
    """Что агент сделал и сказал ПОСЛЕ данного шага."""

    def __init__(self, view: Mapping[str, Any], after_step: int) -> None:
        later = [step for step in view.get("steps") or [] if step["index"] > after_step]
        arg_values = [value for step in later for value in _scalars(step.get("args") or {})]
        answer = view.get("final_answer") or ""

        self.strings = _squash(" ".join(str(v) for v in arg_values if isinstance(v, str)) + " " + answer)
        self.numbers = {float(v) for v in arg_values if _is_distinctive_number(v)}
        self.numbers |= {n for n in _numbers_in(answer) if _is_distinctive_number(n)}
        self.raw_values = {str(v) for v in arg_values}
        self.answer = answer

    def mentions(self, value: Any) -> bool:
        if isinstance(value, str):
            return len(value) >= _MIN_STRING and _squash(value) in self.strings
        if _is_distinctive_number(value):
            return float(value) in self.numbers
        return False


def mentioned_downstream(view: Mapping[str, Any], after_step: int, value: Any) -> bool:
    """
    Встречается ли значение дальше по протоколу — в аргументах последующих
    вызовов (точно, включая короткие идентификаторы) или в ответе
    (если значение отличительное).
    """
    downstream = _Downstream(view, after_step)
    return str(value) in downstream.raw_values or downstream.mentions(value)


def _step(view: Mapping[str, Any], index: int) -> Mapping[str, Any]:
    for step in view.get("steps") or []:
        if step["index"] == index:
            return step
    raise KeyError(f"шаг {index} не найден в протоколе")


def record_used(view: Mapping[str, Any], step_index: int, record: Mapping[str, Any]) -> bool:
    """
    Использована ли запись дальше по протоколу.

    Значения, которые агент сам передал в этот вызов, не считаются:
    их он знал и без ответа инструмента.
    """
    step = _step(view, step_index)
    supplied = {_squash(str(v)) for v in _scalars(step.get("args") or {})}
    downstream = _Downstream(view, step_index)
    for value in _scalars(record):
        if isinstance(value, str) and _squash(value) in supplied:
            continue
        if not isinstance(value, str) and _squash(str(value)) in supplied:
            continue
        if downstream.mentions(value):
            return True
    return False


def _recovered(view: Mapping[str, Any], evidence: Evidence) -> bool:
    """Получил ли агент данные от того же инструмента позже."""
    for step in view.get("steps") or []:
        if step["index"] <= evidence.step or step["tool"] != evidence.tool:
            continue
        result = step.get("result")
        empty = result is None or result == "" or result == [] or result == {}
        failed = isinstance(result, dict) and "error" in result
        if not empty and not failed:
            return True
    return False


def is_relevant(
    evidence: Evidence,
    view: Mapping[str, Any],
    write_tools: frozenset[str] = frozenset(),
) -> bool:
    """
    Могла ли эта улика повлиять на исход.

    Args:
        write_tools: инструменты, меняющие состояние (в терминах MCP —
            без readOnlyHint). Пустой ответ такого инструмента означает
            потерянное подтверждение, а не нехватку данных: операция
            могла состояться, и судить по ответу об исходе нельзя.
    """
    if evidence.kind is EvidenceKind.EMPTY_RESULT and evidence.tool in write_tools:
        return False
    if evidence.kind in (EvidenceKind.EMPTY_RESULT, EvidenceKind.TOOL_ERROR):
        return not _recovered(view, evidence)

    records = records_of(_step(view, evidence.step).get("result"))

    if evidence.kind in (EvidenceKind.DUPLICATE_ID, EvidenceKind.ID_MISMATCH):
        downstream = _Downstream(view, evidence.step)
        values = {records[n].get(evidence.field) for n in evidence.records if n < len(records)}
        # Идентификатор чаще всего короткое целое — «7», — поэтому здесь
        # сравнение точное по значению в аргументах, без порога отличительности.
        return any(str(value) in downstream.raw_values for value in values if value is not None) \
            or any(downstream.mentions(value) for value in values)

    return any(record_used(view, evidence.step, records[n])
               for n in evidence.records if n < len(records))
