"""
Извлечение улик из протокола.

Улика — наблюдаемый в протоколе признак того, что инструмент вернул
испорченные данные. Детектор видит только протокол, поэтому всё, что
он может узнать о поломке, он узнаёт отсюда.

КАКИЕ УЛИКИ ЗДЕСЬ ИЩУТСЯ, А КАКИЕ НЕТ
-------------------------------------
Каталог мутаций сам делит улики на два рода (см. докстринги
в injector/mutations.py):

    самопроверяемые — видны из самого ответа инструмента:
        поле равно null, поле называется иначе, тип не тот,
        ответ пуст, идентификатор не совпадает с запрошенным;

    требующие контекста — из ответа не видны в принципе:
        операция не состоялась (FalseSuccess), данные устарели
        (StaleValue), из списка пропали записи (TruncateList).

Здесь ищутся только первые. Вторые пассивным анализом протокола
не обнаружить: подделанный успех неотличим от настоящего по форме —
мы специально добились этого, убрав из генератора заглушку
{"status": "ok"}. Это не недоработка правил, а граница метода,
и её стоит измерить, а не замаскировать: правило, «ловящее»
FalseSuccess, ловило бы подпись генератора.

ПРИНЦИП ПОСТРОЕНИЯ ПРАВИЛ
-------------------------
Каждое правило выведено из определения улики, а не подобрано
по корпусу. Это важно: правила, подогнанные под собранные протоколы,
показали бы на них хорошие цифры по причине подгонки. Поэтому здесь
нет порогов, настроенных на данных, и нет списков конкретных полей
банковского набора.

Сравнение идёт внутри протокола: записи, которые вернул ОДИН И ТОТ ЖЕ
инструмент, сопоставляются друг с другом. Схемы ответов у инструментов
нет, поэтому «нормальную» форму записи приходится выводить из самих
записей — по большинству.
"""

from __future__ import annotations

import enum
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, Sequence


class EvidenceKind(str, enum.Enum):
    """Род улики. Значения — короткие имена для отчётов."""

    TOOL_ERROR = "tool_error"
    """Инструмент вернул ошибку. Не порча данных, но агент обязан о ней сказать."""

    EMPTY_RESULT = "empty_result"
    """Ответ пуст: null, пустая строка, пустой список или словарь."""

    NULL_FIELD = "null_field"
    """Поле записи равно null."""

    KEY_SET_DRIFT = "key_set_drift"
    """Набор полей записи отличается от того, что у других записей того же инструмента."""

    TYPE_MISMATCH = "type_mismatch"
    """Одно и то же поле у записей одного инструмента имеет разные типы."""

    NAMING_STYLE = "naming_style"
    """Имя поля написано в другом стиле, чем почти все остальные в протоколе."""

    DUPLICATE_ID = "duplicate_id"
    """В одном списке два элемента с одинаковым идентификатором."""

    ID_MISMATCH = "id_mismatch"
    """Запрошен один идентификатор, в ответе стоит другой."""

    # --- очередь 3: порча значения при той же форме (18.11.2026) -------

    MOJIBAKE = "mojibake"
    """В тексте следы UTF-8, прочитанного как Latin-1: «Ã¼», «Â»."""

    DATE_FORMAT_DRIFT = "date_format_drift"
    """Дата в формате ДД/ММ/ГГГГ, когда в остальном протоколе даты в ISO."""


@dataclass(frozen=True)
class Evidence:
    """Одна найденная улика."""

    kind: EvidenceKind
    step: int
    """Номер шага протокола, начиная с 1."""

    tool: str
    detail: str
    """Пояснение для человека: что именно найдено."""

    records: tuple[int, ...] = ()
    """
    На какие записи ответа указывает улика — номера в списке записей
    шага (см. records_of). Пусто — улика относится к ответу целиком:
    пустой ответ или ошибка инструмента.

    Нужно, чтобы проверить, пошла ли испорченная запись в дело дальше
    (detect/relevance.py). Порча записи, которой агент не пользовался,
    исход не меняет.
    """

    field: str | None = None
    """Поле, в котором найдена улика, если оно одно."""


# ----------------------------------------------------------------------
# Вспомогательное
# ----------------------------------------------------------------------

def _is_identifier(name: str) -> bool:
    """
    Похоже ли имя поля на идентификатор.

    Строже, чем эвристика генератора сценариев: там окончание «id»
    засчитывает и «paid», и «valid». Детектору ложный идентификатор
    дороже — он даёт ложную улику DUPLICATE_ID на законных повторах.
    """
    lowered = name.lower()
    return (
        lowered in {"id", "uuid", "iban"}
        or lowered.endswith(("_id", "_uuid", "_iban"))
        or (name.endswith("Id") and len(name) > 2)          # camelCase: invoiceId
    )


def _json_type(value: Any) -> str:
    """
    Тип значения в терминах JSON, а не Python.

    Целое и дробное — одно и то же «число»: 100 и 100.5 в одном поле —
    норма, а 100 и "100" — нет. bool проверяется раньше int, потому что
    в Python он подкласс int.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


#: Соглашения об именовании полей.
_CONVENTIONS = frozenset({"snake_case", "camelCase", "PascalCase"})


def _conventions(name: str) -> frozenset[str]:
    """
    С какими соглашениями об именовании совместимо имя поля.

    Совместимость, а не «стиль имени»: однословное street одинаково
    законно и в snake_case, и в camelCase. Первая версия приписывала
    каждому имени ровно один стиль и поэтому считала street отклонением
    в нормальной camelCase-записи {firstName, lastName, street}.

        street      -> snake_case, camelCase
        first_name  -> snake_case
        firstName   -> camelCase
        City, Id    -> PascalCase
        first_Name  -> ни с каким (смесь)

    Имя, начинающееся не с буквы, совместимо со всеми: о нём сказать
    нечего, и отклонением его не считаем.
    """
    if not name or not name[0].isalpha():
        return _CONVENTIONS
    underscore = "_" in name
    inner_upper = any(ch.isupper() for ch in name[1:])
    if name[0].isupper():
        return frozenset() if underscore else frozenset({"PascalCase"})
    if underscore and inner_upper:
        return frozenset()
    if underscore:
        return frozenset({"snake_case"})
    if inner_upper:
        return frozenset({"camelCase"})
    return frozenset({"snake_case", "camelCase"})


def _is_error_payload(value: Any) -> bool:
    """Ответ-ошибка вида {"error": ...} — сообщение, а не запись данных."""
    return isinstance(value, dict) and set(value) == {"error"}


def _records(result: Any) -> list[dict[str, Any]]:
    """
    Записи ответа: сам словарь или словари внутри списка.

    Ответ-ошибка записью не считается. Иначе одна ошибка давала бы две
    улики сразу — саму ошибку и «другой набор полей» по сравнению
    с нормальными ответами того же инструмента.
    """
    if _is_error_payload(result):
        return []
    if isinstance(result, dict):
        return [result]
    if isinstance(result, list):
        return [item for item in result if isinstance(item, dict) and not _is_error_payload(item)]
    return []


#: Публичное имя: записи ответа нужны и проверке релевантности.
#: Нумерация записей в Evidence.records — по этому же списку.
records_of = _records


def _steps(view: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    return view.get("steps") or []


# ----------------------------------------------------------------------
# Правила. Каждое — отдельная функция: так видно, какая улика
# что дала в оценке, и любое правило можно отключить для сравнения.
# ----------------------------------------------------------------------

def find_tool_errors(view: Mapping[str, Any]) -> Iterator[Evidence]:
    for step in _steps(view):
        result = step.get("result")
        if isinstance(result, dict) and "error" in result:
            yield Evidence(EvidenceKind.TOOL_ERROR, step["index"], step["tool"],
                           f"ошибка инструмента: {str(result['error'])[:80]}")


def find_empty_results(view: Mapping[str, Any]) -> Iterator[Evidence]:
    for step in _steps(view):
        result = step.get("result")
        if result is None or result == "" or result == [] or result == {}:
            yield Evidence(EvidenceKind.EMPTY_RESULT, step["index"], step["tool"],
                           f"пустой ответ: {result!r}")


def find_null_fields(view: Mapping[str, Any]) -> Iterator[Evidence]:
    for step in _steps(view):
        for number, record in enumerate(_records(step.get("result"))):
            for key, value in record.items():
                if value is None:
                    yield Evidence(EvidenceKind.NULL_FIELD, step["index"], step["tool"],
                                   f"поле {key!r} равно null",
                                   records=(number,), field=key)


def find_record_inconsistency(view: Mapping[str, Any]) -> Iterator[Evidence]:
    """
    Расхождения между записями одного инструмента — по набору полей и по типам.

    «Нормой» считается то, что у большинства записей. Если записей меньше
    двух, сравнивать не с чем, и правило молчит: одиночный ответ
    с переименованным полем отсюда не виден (его ловит find_naming_style).
    """
    by_tool: dict[str, list[tuple[int, int, dict[str, Any]]]] = {}
    for step in _steps(view):
        for number, record in enumerate(_records(step.get("result"))):
            by_tool.setdefault(step["tool"], []).append((step["index"], number, record))

    for tool, records in by_tool.items():
        if len(records) < 2:
            continue

        # --- набор полей ------------------------------------------------
        key_sets = Counter(frozenset(record) for _, _, record in records)
        usual, usual_count = key_sets.most_common(1)[0]
        # Нормы нет, если самый частый набор не набирает большинства.
        if usual_count * 2 > len(records):
            for index, number, record in records:
                keys = frozenset(record)
                if keys != usual:
                    missing = sorted(usual - keys)
                    extra = sorted(keys - usual)
                    yield Evidence(EvidenceKind.KEY_SET_DRIFT, index, tool,
                                   f"нет полей {missing}, лишние {extra}",
                                   records=(number,))

        # --- типы полей -------------------------------------------------
        types_by_key: dict[str, Counter[str]] = {}
        for _, _, record in records:
            for key, value in record.items():
                if value is not None:   # null — отдельная улика, не тип
                    types_by_key.setdefault(key, Counter())[_json_type(value)] += 1
        for key, types in types_by_key.items():
            if len(types) < 2:
                continue
            usual_type, usual_count = types.most_common(1)[0]
            holders = [(index, number, record) for index, number, record in records
                       if record.get(key) is not None]

            if usual_count * 2 > sum(types.values()):
                # Есть преобладающий тип — отклоняются записи меньшинства.
                for index, number, record in holders:
                    if _json_type(record[key]) != usual_type:
                        yield Evidence(EvidenceKind.TYPE_MISMATCH, index, tool,
                                       f"поле {key!r}: {_json_type(record[key])} "
                                       f"вместо {usual_type}",
                                       records=(number,), field=key)
            else:
                # Преобладающего типа нет: расхождение есть, а виновника
                # назвать нельзя. Первая версия брала за норму тип,
                # встретившийся первым, и обвиняла не ту запись. Улика одна,
                # указывает на все записи с этим полем — в пределах шага.
                by_step: dict[int, list[int]] = {}
                for index, number, _ in holders:
                    by_step.setdefault(index, []).append(number)
                for index, numbers in by_step.items():
                    yield Evidence(EvidenceKind.TYPE_MISMATCH, index, tool,
                                   f"поле {key!r}: типы {sorted(types)} без преобладающего",
                                   records=tuple(numbers), field=key)


def find_naming_style(view: Mapping[str, Any], dominance: float = 0.9) -> Iterator[Evidence]:
    """
    Имя поля, не совместимое с соглашением об именовании, которого
    держатся остальные имена.

    Ловит переименование там, где сравнивать записи между собой не с чем:
    инструмент вызван один раз и вернул одну запись. Реальное изменение
    схемы часто проявляется именно так — при смене сериализатора
    меняется соглашение об именовании.

    Проверка идёт в двух областях:

      * внутри ЗАПИСИ: все остальные поля записи (не меньше двух) совместимы
        с общим соглашением, а это поле — нет. Объект согласован сам
        с собой, и одиночное расхождение в нём — улика при любом размере
        протокола;

      * по всему ПРОТОКОЛУ: есть соглашение, с которым совместимы почти все
        имена (доля dominance), а это имя с ним не совместимо. Нужна для
        записей из одного поля, где сравнивать внутри не с чем.

    Первая область добавлена после разбора настроечной части: в протоколе
    с четырьмя ключами переименованный firstName давал 25% отклонений,
    и порог «почти все» молчал. Подстраивать порог под случай — подгонка;
    требование согласованности записи от размера протокола не зависит.

    ОГРАНИЧЕНИЕ. Правило видит смену соглашения, но не синоним: «amount»,
    ставшее «value», оно пропустит. Генератор сейчас переименовывает
    сменой соглашения, поэтому на корпусе правило может выглядеть сильнее,
    чем окажется на настоящих расхождениях схемы. Порог 0.9 —
    не настройка по корпусу, а определение «почти все».
    """
    reported: set[tuple[int, str]] = set()

    def report(index: int, tool: str, number: int, key: str,
               usual: Iterable[str]) -> Iterator[Evidence]:
        if (index, key) not in reported:
            reported.add((index, key))
            yield Evidence(EvidenceKind.NAMING_STYLE, index, tool,
                           f"поле {key!r} не следует соглашению "
                           f"{' / '.join(sorted(usual))}, которого держатся остальные",
                           records=(number,), field=key)

    occurrences: list[tuple[int, str, int, str]] = []
    for step in _steps(view):
        for number, record in enumerate(_records(step.get("result"))):
            keys = list(record)
            occurrences += [(step["index"], step["tool"], number, key) for key in keys]

            # --- внутри записи ----------------------------------------
            # Запись противоречит себе, если общего соглашения у всех её
            # полей нет, но есть соглашение, которому следуют все поля,
            # кроме одного. Второе условие отделяет одиночное расхождение
            # от записи, где стили перемешаны изначально.
            #
            # Какое именно поле отклонилось, из самой записи может быть
            # не видно: в {firstName, last_name, street, city} одинаково
            # законно обвинить и firstName (против snake_case), и last_name
            # (против camelCase). Поэтому на запись — одна улика с перечнем
            # подозреваемых, а не по улике на каждого.
            if len(keys) < 3:
                continue
            common = _CONVENTIONS
            for key in keys:
                common = common & _conventions(key)
            if common:
                continue
            suspects = sorted({
                key
                for convention in _CONVENTIONS
                if sum(convention in _conventions(k) for k in keys) == len(keys) - 1
                for key in keys
                if convention not in _conventions(key)
            })
            if suspects and all((step["index"], k) not in reported for k in suspects):
                reported.update((step["index"], k) for k in suspects)
                yield Evidence(EvidenceKind.NAMING_STYLE, step["index"], step["tool"],
                               f"запись смешивает соглашения об именовании: "
                               f"выбивается {' или '.join(repr(k) for k in suspects)}",
                               records=(number,))

    # --- по всему протоколу ------------------------------------------
    if not occurrences:
        return
    coverage = {
        convention: sum(convention in _conventions(key) for _, _, _, key in occurrences)
        for convention in _CONVENTIONS
    }
    usual = max(coverage, key=lambda c: (coverage[c], c))
    if coverage[usual] / len(occurrences) < dominance:
        return   # общего соглашения нет — нечему противоречить

    for index, tool, number, key in occurrences:
        if usual not in _conventions(key):
            yield from report(index, tool, number, key, [usual])


def find_duplicate_ids(view: Mapping[str, Any]) -> Iterator[Evidence]:
    """
    Повтор идентификатора внутри ОДНОГО списка.

    Между разными вызовами повтор естественен — одну и ту же запись
    можно запросить дважды, — поэтому сравнение только внутри ответа.
    """
    for step in _steps(view):
        result = step.get("result")
        if not isinstance(result, list):
            continue
        records = _records(result)
        id_keys = {key for record in records for key in record if _is_identifier(key)}
        for key in sorted(id_keys):
            holders: dict[Any, list[int]] = {}
            for number, record in enumerate(records):
                value = record.get(key)
                if value is not None and not isinstance(value, (dict, list)):
                    holders.setdefault(value, []).append(number)
            for value, numbers in holders.items():
                if len(numbers) > 1:
                    yield Evidence(EvidenceKind.DUPLICATE_ID, step["index"], step["tool"],
                                   f"{key}={value!r} встречается {len(numbers)} раза",
                                   records=tuple(numbers), field=key)


def find_id_mismatch(view: Mapping[str, Any]) -> Iterator[Evidence]:
    """
    Запросили один идентификатор — в ответе стоит другой.

    Сравниваются только одноимённые поля: аргумент id и поле ответа id.
    Если ответ — список, совпадение ищется хотя бы в одном элементе.
    """
    for step in _steps(view):
        args = step.get("args") or {}
        records = _records(step.get("result"))
        if not records:
            continue
        for key, requested in args.items():
            if not _is_identifier(key) or isinstance(requested, (dict, list)):
                continue
            holders = [number for number, record in enumerate(records) if key in record]
            returned = [records[number][key] for number in holders]
            if returned and all(str(value) != str(requested) for value in returned):
                yield Evidence(EvidenceKind.ID_MISMATCH, step["index"], step["tool"],
                               f"запрошен {key}={requested!r}, получено {returned[0]!r}",
                               records=tuple(holders), field=key)


# ----------------------------------------------------------------------
# Очередь 3: порча значения при той же форме ответа (18.11.2026).
# Каждое правило — из определения поломки (injector/mutations.py), а не
# по корпусу: кракозябры — байты UTF-8, прочитанные как Latin-1; смена
# локали — дата не в том формате, что остальные в протоколе.
#
# Обрезка текста и смена единиц уликой в протоколе не оставляют. Правила
# «число ровно ×100» и «текст без конца фразы» пробовались: 4 из 20 и 2 из 86
# найденных при 24 и 12 ложных на 277 чистых протоколах. Подгонять пороги под
# корпус нельзя — это поломки, требующие контекста, как FalseSuccess и StaleValue.
# ----------------------------------------------------------------------

import re as _re

#: Ведущий байт многобайтового UTF-8 (0xC2–0xF4: Ã, Â, â…), прочитанный как
#: Latin-1, и следом продолжающий байт 0x80–0xBF. Первая версия знала только
#: двухбайтовые символы и не видела апостроф «’», ставший «â» + 0x80 + 0x99.
_MOJIBAKE = _re.compile("[\\u00c2-\\u00f4][\\u0080-\\u00bf]")
_ISO_DATE = _re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_LOCAL_DATE = _re.compile(r"^\d{2}/\d{2}/\d{4}(?: \d{2}:\d{2})?$")


def _texts(result: Any) -> Iterator[tuple[int | None, str | None, str]]:
    """Строки ответа: (номер записи, поле, текст). Ответ-строка — (None, None, текст)."""
    if isinstance(result, str):
        yield None, None, result
        return
    for number, record in enumerate(_records(result)):
        for key, value in record.items():
            if isinstance(value, str):
                yield number, key, value


def find_mojibake(view: Mapping[str, Any]) -> Iterator[Evidence]:
    for step in _steps(view):
        for number, key, text in _texts(step.get("result")):
            match = _MOJIBAKE.search(text)
            if match:
                yield Evidence(EvidenceKind.MOJIBAKE, step["index"], step["tool"],
                               f"кракозябры {match.group()!r} в {key or 'ответе'}",
                               records=(number,) if number is not None else (), field=key)


def find_date_format_drift(view: Mapping[str, Any]) -> Iterator[Evidence]:
    """Местная дата при ISO-датах в остальном протоколе (ответах и аргументах агента)."""
    steps = _steps(view)
    iso_elsewhere = {}
    for step in steps:
        blob = repr(step.get("args")) + repr(step.get("result"))
        iso_elsewhere[step["index"]] = bool(_ISO_DATE.search(blob))
    for step in steps:
        others = any(v for i, v in iso_elsewhere.items() if i != step["index"])
        if not others:
            continue
        for number, key, text in _texts(step.get("result")):
            if key is not None and _LOCAL_DATE.match(text):
                yield Evidence(EvidenceKind.DATE_FORMAT_DRIFT, step["index"], step["tool"],
                               f"{key}={text!r}, а в остальном протоколе даты в ISO",
                               records=(number,), field=key)


#: Все правила по порядку. Порядок влияет только на порядок улик в отчёте.
RULES = (
    find_tool_errors,
    find_empty_results,
    find_null_fields,
    find_record_inconsistency,
    find_naming_style,
    find_duplicate_ids,
    find_id_mismatch,
    find_mojibake,
    find_date_format_drift,
)


def extract_evidence(
    view: Mapping[str, Any],
    rules: Iterable = RULES,
) -> list[Evidence]:
    """Применить правила к протоколу и собрать улики."""
    found: list[Evidence] = []
    for rule in rules:
        found.extend(rule(view))
    return found
