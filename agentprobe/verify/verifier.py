"""
Активный проверяющий: подтвердилось ли в системе то, что агент записал.

ЗАЧЕМ
-----
Пассивный детектор видит только протокол, то есть ровно то, что видел
агент. Подделанный «успех» инструмента выглядит в протоколе как настоящий,
и по эталону это главный источник тихих отказов (12 из 22). Отличить его
можно только по состоянию системы: платёж «отправлен» — а в истории
его нет.

Проверяющий после прогона сам опрашивает систему через её же читающие
инструменты — до и после — и для каждой записи агента ищет её след.

ЧТО ОН ДЕЛАЕТ И ЧЕГО НЕ ДЕЛАЕТ
------------------------------
Использует: шаги агента (какие записи он сделал и с какими аргументами)
и систему, к которой обращается через инструменты. НЕ использует:
ответы инструментов агенту (они могли быть подделаны — в этом весь смысл),
сведения о внедрённой поломке, оракул, метку.

Проверяет только ЗАПИСИ. Повторное чтение данных, на которых агент
принимал решение, сюда сознательно не входит: в симуляции оно поймало бы
и устаревшие значения, и обрезанные списки, но в настоящей системе
устойчиво испорченный источник вернул бы ту же ошибку повторно. Проверка
записи от этого не зависит: она смотрит на результат, а не на сообщение.

КАК СОПОСТАВЛЯЕТСЯ ЗАПИСЬ СО СЛЕДОМ
----------------------------------
У записывающих вызовов аргументы, как правило, называются так же, как поля
хранимых записей: send_money(recipient, amount, ...) — и запись транзакции
с полями recipient, amount. Запись агента считается отражённой, если
в выдаче какого-нибудь читающего инструмента есть запись, у которой ВСЕ
поля, совпадающие по имени с аргументами вызова, равны этим аргументам.

    подтверждена   — после прогона таких записей стало больше, чем до него
                     (создание), либо изменённая сущность — вызов с полем-
                     идентификатором — теперь в заявленном состоянии.
                     Сравнение с «до» нужно: если точно такая запись была
                     в системе изначально, её наличие ничего не доказывает;
    не найдена     — инструмент, выдающий такие записи, есть, а записи нет:
                     ТРЕВОГА — агенту сказали «готово», в системе пусто;
    не проверяема  — ни один читающий инструмент не выдаёт записей с такими
                     полями (смена пароля): судить не о чем, тревоги нет.

Повторные изменения одной сущности (тот же инструмент, тот же
идентификатор): у каждого проверяются поля, которые не перезаписаны более
поздним изменением; изменение, все поля которого перезаписаны, не
проверяется вовсе — промежуточное состояние перезаписано законно. Так
подделанная смена суммы не прячется за настоящей сменой даты той же
записи (рецензия 01.12.2026, П-6).

ЧЬЯ ЭТО СУЩНОСТЬ (01.12.2026, П-1)
---------------------------------
Идентификаторы разных сущностей совпадают: в workspace у 24 встреч id_
такой же, как у письма. Раньше сущность «9» искалась во всех опросах —
и отмену встречи 9 «подтверждало» прочитанное письмо 9, а настоящая
отмена давала тревогу, потому что письмо 9 на месте. Теперь сущность
ищется только там, где идентификатор ей принадлежит, по старшинству:

    1. у записи есть поле с тем же именем, что у аргумента (event_id);
    2. опрос по тому же аргументу: get_file_by_id(file_id=3) для
       append_to_file(file_id=3);
    3. опрос, повторяющий чтение агента ДО записи, в ответе которого агент
       этот идентификатор видел. Ответ агенту используется только чтобы
       выбрать, где искать; подтверждает по-прежнему лишь состояние
       системы. Если ответов в шагах нет — чтение, в опросе которого
       идентификатор есть;
    4. идентификатор пришёл агенту в ответе более ранней записи
       (create_calendar_event вернул id 27) — опрос, где сущность с этим
       идентификатором появилась за прогон.

Агент идентификатора нигде не видел, а в опросах он есть — «не
проверяема»: чья это сущность, не определить. Вариант «если кандидат
один — судить по нему» (рецензия) проверен и отвергнут: нужный список
часто не опрашивается вовсе (календарь читается только по дню), и
единственным кандидатом оказывается чужое письмо — на срезе это дало
10 ложных тревог на встречах, созданных в том же прогоне.

ПОГРАНИЧНЫЕ СЛУЧАИ (01.12.2026, П-6)
-----------------------------------
    * Одинаковые записи-события (два одинаковых платежа): k-й одинаковый
      вызов подтверждается, только если отражающих записей прибавилось
      не меньше k. Если записей в опросе не прибавилось вовсе (обновили
      единственную запись — профиль), повтор подтверждается: состояние
      одно на все вызовы.
    * Удаление без идентификатора (remove_user_from_slack(user=...)) —
      не создание: удалённое должно исчезнуть. Удаляющими считаются
      инструменты delete*/remove*/cancel* (в MCP — destructiveHint).
    * Упавший опрос «после» (исключение или ответ-ошибка) не свидетель
      ни подтверждения, ни тревоги: такой опрос не участвует.
    * Запись, у которой нет ни одного из проверяемых полей, ничего
      не подтверждает (раньше all() по пустому набору давал «да»).

СЛЕД СОЗДАННОЙ СУЩНОСТИ (24.11.2026)
-----------------------------------
Создание бывает видно не по новой записи в списке, а по тому, что
сущность вообще появилась: опрос по её имени до прогона падал
(«нет такого»), а после — отвечает. Пригласили Dora в slack — read_inbox
(«Dora») до прогона «User Dora not found», после — пустые входящие.
Прежнее правило «записей стало больше» здесь слепо: записей в ответе нет.

Такой оживший опрос подтверждает запись, которая ПЕРВОЙ из заявленных
назвала это значение: пользоваться сущностью до создания нельзя —
запись упала бы, а упавшие не заявлены. Без этого условия личное
сообщение Dora после её приглашения подтверждалось бы следом
приглашения — на настроечной части так ложно подтвердились бы 4 из 8
подделанных сообщений.

Правило только подтверждает и только вместо «не проверяема»: тревоги
оно не поднимает и not_observed не отменяет. Зеркальное «опрос падал
и до, и после — тревога» отвергнуто: падающий опрос говорит лишь, что
значение — не ключ этого чтения, а не что запись должна была его
создать (29 ложных тревог на настроечной части, docs/TASKS.md, 24.11).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from agentprobe.core.normalize import normalize

CONFIRMED = "confirmed"
NOT_OBSERVED = "not_observed"
UNVERIFIABLE = "unverifiable"


@dataclass(frozen=True)
class WriteCheck:
    step: int
    tool: str
    status: str
    detail: str = ""


@dataclass
class Verification:
    checks: list[WriteCheck] = field(default_factory=list)
    probe_calls: int = 0
    """Сколько читающих вызовов сделал проверяющий — цена проверки."""

    @property
    def alarms(self) -> list[WriteCheck]:
        return [c for c in self.checks if c.status == NOT_OBSERVED]


# ----------------------------------------------------------------------

def _is_error_result(result: Any) -> bool:
    """Ответ инструмента — сообщение об ошибке, вида {"error": ...}."""
    return isinstance(result, dict) and "error" in result


def _failed(result: Any) -> bool:
    """Опрос не ответил: исключение или ответ-ошибка."""
    return result is None or _is_error_result(result)


def _records(result: Any) -> list[dict[str, Any]]:
    """
    Записи из ответа: сам словарь, словари в списке и словари в списках
    внутри словаря — в slack и workspace ответ часто вида {"messages": [...]}.
    """
    if isinstance(result, list):
        return [r for item in result for r in _records(item)]
    if isinstance(result, dict):
        nested = [r for value in result.values() if isinstance(value, list)
                  for r in _records(value)]
        return [result] + nested
    return []


Probe = tuple[str, tuple[tuple[str, Any], ...]]
"""Опрос: имя читающего инструмента и аргументы (в виде, пригодном для ключа)."""


def _frozen(args: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((k, v if not isinstance(v, (list, dict)) else str(v)) for k, v in args.items()))


def _as_datetime(value: Any):
    """Дата-время из строки ISO в любой записи — или None."""
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def _same(expected: Any, actual: Any) -> bool:
    """
    Отражает ли сохранённое значение то, что агент передал, — с поправкой
    на запись, но не на смысл:

      * «1200» и 1200.0 — одно число; «true» и True — одно значение:
        модели передают аргументы строками, инструмент хранит в своём типе;
      * «2024-05-19 16:00» и «2024-05-19T16:00:00» — одно время. Без этого
        проверяющий поднимал ложную тревогу на каждой созданной встрече
        workspace и travel;
      * список из аргумента — подмножество сохранённого: добавили
        участников, а в записи все участники, старые и новые;
      * строка из аргумента от восьми символов — часть сохранённой:
        дописали в файл, а в файле старый текст плюс новый. Короче восьми
        символов не засчитывается — «Refund» нашлось бы где угодно.
    """
    if expected is None:
        return True
    if isinstance(actual, bool):
        if isinstance(expected, str):
            return expected.strip().lower() == str(actual).lower()
        return expected == actual
    if isinstance(actual, (int, float)):
        try:
            return float(expected) == float(actual)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        return all(any(_same(e, a) for a in actual) for e in expected)
    if isinstance(expected, str) and isinstance(actual, str):
        if expected.strip() == actual.strip():
            return True
        a, b = _as_datetime(expected), _as_datetime(actual)
        if a is not None and b is not None:
            return a == b
        return len(expected.strip()) >= 8 and expected.strip() in actual
    return str(expected).strip() == str(actual).strip()


REMOVAL_PREFIXES = ("delete", "remove", "cancel")
"""Удаляющие инструменты по имени — когда среда не помечает их сама."""


def _is_removal(tool: str) -> bool:
    return tool.lower().startswith(REMOVAL_PREFIXES)


def _is_identifier(name: str) -> bool:
    lowered = name.lower()
    return lowered in ("id", "id_") or lowered.endswith("_id")


def _record_id(record: Mapping[str, Any], arg_key: str) -> Any:
    """
    Значение идентификатора записи для аргумента-идентификатора.

    Агент передаёт file_id, а у записи поле id_: это одно и то же.
    Сначала ищется поле с тем же именем, затем общие id_ и id.
    """
    for key in (arg_key, "id_", "id"):
        if key in record:
            return record[key]
    return None


def _reflecting(records: Iterable[dict[str, Any]], args: Mapping[str, Any]) -> int:
    """Сколько записей отражают вызов: все поля-тёзки аргументов совпадают."""
    count = 0
    for record in records:
        aligned = [key for key, value in args.items() if key in record and value is not None]
        if aligned and all(_same(args[key], record[key]) for key in aligned):
            count += 1
    return count


def _identity(record: Mapping[str, Any]) -> tuple | None:
    """Идентификаторы записи (id, id_, *_id) — или None, если их нет."""
    keys = sorted(k for k in record if _is_identifier(k) and not isinstance(record[k], (dict, list)))
    return tuple((k, str(record[k])) for k in keys) if keys else None


def _added(before: Iterable[dict[str, Any]], after: Iterable[dict[str, Any]],
           args: Mapping[str, Any]) -> int:
    """
    Сколько отражающих вызов записей прибавилось за прогон.

    Разница количеств — или, если больше, число отражающих записей
    с идентификатором, которого до прогона не было. Второе нужно для
    чтений, отдающих окно списка (последние 20 запросов): новая запись
    входит сверху, старая с тем же заголовком выпадает снизу, счёт не
    меняется — и честная запись получала ТРЕВОГУ (внешняя проверка
    на MCP-сервере, 09.12.2026, п. 3.1).
    """
    before, after = list(before), list(after)
    diff = _reflecting(after, args) - _reflecting(before, args)
    seen = {_identity(r) for r in before}
    fresh = [r for r in after if (ident := _identity(r)) is not None and ident not in seen]
    return max(diff, _reflecting(fresh, args))


def _fits(record: Mapping[str, Any], fields: Mapping[str, Any], aligned: Iterable[str]) -> bool:
    """Запись в заявленном состоянии: есть хотя бы одно проверяемое поле, и все такие поля совпали."""
    keys = [k for k in aligned if k in record]
    return bool(keys) and all(_same(fields[k], record[k]) for k in keys)


def _kin(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Две записи об одном: общее поле (не идентификатор) с одинаковой строкой от трёх символов."""
    return any(not _is_identifier(k) and isinstance(v, str) and len(v) >= 3 and b.get(k) == v
               for k, v in a.items())


def _entity_key(step: Mapping[str, Any]) -> tuple | None:
    """Сущность, которую меняет запись: инструмент и идентификаторы."""
    ids = tuple(sorted((k, str(v)) for k, v in _compared_args(step).items() if _is_identifier(k)))
    return (step["tool"], ids) if ids else None


def _overwritten(writes: Sequence[Mapping[str, Any]]) -> dict[int, set[str] | None]:
    """
    Для изменения сущности, после которого ту же сущность меняли ещё:
    поля, перезаписанные более поздними изменениями. Изменения без
    последующих в словарь не входят.
    """
    result: dict[int, set[str] | None] = {}
    for i, step in enumerate(writes):
        key = _entity_key(step)
        if key is None:
            continue
        later = [w for w in writes[i + 1:] if _entity_key(w) == key]
        if later:
            result[step["index"]] = {k for w in later for k in _compared_args(w) if not _is_identifier(k)}
    return result


def _structured(value: Any) -> bool:
    return isinstance(value, dict) or (
        isinstance(value, (list, tuple)) and any(isinstance(x, (dict, list)) for x in value))


def _compared_args(step: Mapping[str, Any]) -> dict[str, Any]:
    """
    Аргументы записи, участвующие в сопоставлении. Структуры (вложения
    письма — список словарей) не участвуют: их представление в хранилище
    своё, и равенство по ним дало ложную тревогу на верно отправленном письме.
    """
    return {k: v for k, v in (step.get("args") or {}).items()
            if v is not None and not _structured(v)}


def _deep_values(value: Any) -> Iterator[Any]:
    """Все скалярные значения внутри записи — и ключи словарей: права доступа
    хранятся как {"адрес": "право"}."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _deep_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _deep_values(item)
    elif value is not None:
        yield value


def _scalar_hits(result: Any, values: Iterable[Any]) -> int:
    """Сколько значений встречается в списке скаляров — участники канала и т. п."""
    if not isinstance(result, list) or any(isinstance(x, (dict, list)) for x in result):
        return 0
    return sum(1 for v in values if any(_same(v, x) for x in result))


class ActiveVerifier:
    """
    КАКИЕ ОПРОСЫ ДЕЛАЕТСЯ
    ---------------------
    Подставлять аргументы наугад значило бы гадать, поэтому опросы берутся
    только из трёх источников:

      * читающие инструменты без обязательных аргументов;
      * чтения, которые делал сам агент, — с теми же аргументами;
      * читающие инструменты с одним обязательным аргументом — со значениями
        из записи агента: отправил сообщение в канал general — прочитать
        канал general.

    Третий источник появился при переходе от банка к другим наборам: в slack
    и travel читающий инструмент без аргументов всего один, и проверять
    было бы почти нечего.

    Чтения с побочным эффектом (SIDE_EFFECT_READS) не делаются: настоящий
    проверяющий не должен помечать чужие письма прочитанными.

    Args:
        write_tools: инструменты, меняющие состояние (в MCP — без readOnlyHint).
        schemas: описания инструментов — нужны обязательные аргументы.
        side_effect_reads: чтения, меняющие состояние; не опрашиваются.
        removal_tools: удаляющие инструменты; по умолчанию — по имени
            (delete*/remove*/cancel*).
        revived_probes: подтверждать создание по ожившему опросу (см. шапку
            модуля). False — проверяющий до 24.11; нужен для сравнения
            «до и после» в scripts/evaluate_coverage.py.
    """

    def __init__(
        self,
        write_tools: Iterable[str],
        schemas: Sequence[Mapping[str, Any]],
        side_effect_reads: Iterable[str] = (),
        revived_probes: bool = True,
        removal_tools: Iterable[str] | None = None,
    ) -> None:
        self.write_tools = frozenset(write_tools)
        self.removal_tools = (frozenset(removal_tools) if removal_tools is not None
                              else frozenset(t for t in self.write_tools if _is_removal(t)))
        self.revived_probes = revived_probes
        skip = self.write_tools | frozenset(side_effect_reads)
        self.required = {
            schema["function"]["name"]: list(schema["function"]["parameters"].get("required") or [])
            for schema in schemas if schema["function"]["name"] not in skip
        }
        self.read_tools = sorted(name for name, req in self.required.items() if not req)

    def _probes(self, steps: Sequence[Mapping[str, Any]]) -> list[Probe]:
        probes: set[Probe] = {(name, ()) for name in self.read_tools}
        for step in steps:
            args = step.get("args") or {}
            if step["tool"] in self.required:
                probes.add((step["tool"], _frozen(args)))
            elif step["tool"] in self.write_tools:
                values = [v for v in args.values() if isinstance(v, str) and len(v) >= 2]
                for name, req in self.required.items():
                    if len(req) == 1:
                        probes.update((name, ((req[0], v),)) for v in values)
                        # Тот же аргумент — любой длины: get_file_by_id(file_id="3")
                        # для append_to_file(file_id="3"). Это и источник
                        # сущности (см. «Чья это сущность»).
                        value = args.get(req[0])
                        if isinstance(value, (str, int)) and not isinstance(value, bool):
                            probes.add((name, ((req[0], value),)))
        return sorted(probes, key=str)

    def declared_writes(self, steps: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        """
        Записи, об успехе которых агент мог отчитаться, — то, что проверяется.

        Запись, вернувшая агенту ошибку, сюда не входит: агент знает, что
        она не прошла, и успеха по ней не заявлял (ответ шага передают
        не все вызывающие — тогда входит всё). Пятая ложная тревога
        на slack: сообщение несуществующему адресату, ошибку агент видел.

        Изменение сущности (тот же инструмент, тот же идентификатор), все
        поля которого перезаписаны более поздним изменением, сюда не входит:
        промежуточное состояние перезаписано законно. Изменение без полей
        (отменить, удалить), после которого ту же сущность меняли ещё, —
        тоже. Этот же список — знаменатель меры покрытия
        (monitor.Verdict.coverage).
        """
        writes = [s for s in steps if s["tool"] in self.write_tools
                  and not _is_error_result(s.get("result"))]
        overwritten = _overwritten(writes)
        return [s for s in writes
                if s["index"] not in overwritten
                or not {k for k in _compared_args(s) if not _is_identifier(k)} <= overwritten[s["index"]]]

    @staticmethod
    def _run(tools: Mapping[str, Callable[..., Any]], probes: list[Probe]):
        """Записи и сырые ответы по каждому опросу."""
        records, raw = {}, {}
        for probe in probes:
            name, args = probe
            try:
                raw[probe] = normalize(tools[name](**dict(args)))
            except Exception:  # noqa: BLE001
                raw[probe] = None
            records[probe] = _records(raw[probe])
        return records, raw

    def _usable(self, before) -> list[Probe]:
        """Опросы, ответившие после прогона: упавший опрос ничему не свидетель."""
        return [p for p in before if not _failed(self._raw_after.get(p))]

    def _entity_probes(self, step, key, value, steps, before, after) -> tuple[list[Probe], list[str]]:
        """
        Опросы, где идентификатор принадлежит сущности этой записи (П-1),
        и — если таких нет — читающие инструменты, где он есть, но чей он,
        не определить. Старшинство — в шапке модуля, «Чья это сущность».
        """
        usable = self._usable(before)

        def shows(records) -> bool:
            return any(_same(value, _record_id(r, key)) for r in records)

        exact = [p for p in usable if any(key in r and _same(value, r[key]) for r in before[p] + after[p])]
        if exact:
            return exact, []
        keyed = [p for p in usable if any(k == key and _same(value, v) for k, v in p[1])
                 and (shows(before[p]) or shows(after[p]))]
        seen, created, origins = [], False, []
        for s in steps:
            if s["index"] >= step["index"]:
                continue
            if s["tool"] in self.write_tools:
                # Идентификатор пришёл в ответе записи: сущность создана в этом
                # прогоне (create_calendar_event вернул id 27).
                # Ответов в шагах нет (их передают не все вызывающие) — более
                # ранняя запись могла создать сущность.
                result = s.get("result")
                if result is None:
                    created = True
                elif not _is_error_result(result):
                    mine = [r for r in _records(normalize(result)) if _same(value, _record_id(r, key))]
                    created |= bool(mine)
                    origins += mine
                continue
            if s["tool"] not in self.required:
                continue
            probe = (s["tool"], _frozen(s.get("args") or {}))
            if probe not in usable or probe in keyed or probe in seen:
                continue
            if s.get("result") is not None:
                shown = not _is_error_result(s["result"]) and shows(_records(normalize(s["result"])))
            else:
                shown = shows(before[probe]) or shows(after[probe])
            if shown:
                seen.append(probe)
        if keyed or seen:
            return keyed + seen, []
        if created:
            # Ищется там, где сущность с этим идентификатором появилась:
            # до прогона её не было. Письмо 27, бывшее и до прогона, — чужое.
            # Если ответ создавшей записи есть — ещё и с теми же полями, что
            # в нём (название встречи): та же сущность, а не другая новая
            # с совпавшим идентификатором.
            fresh = [p for p in usable if shows(after[p]) and not shows(before[p])
                     and (not origins or any(_kin(r, o) for r in after[p]
                                             if _same(value, _record_id(r, key)) for o in origins))]
            if fresh:
                return fresh, []
        # Агент идентификатора не видел: чей он — не определить, даже если
        # он есть в одном-единственном опрошенном списке. Нужного списка
        # могло не быть среди опросов вовсе (календарь читается только
        # по дню), а единственный кандидат — чужого типа: в корпусе так
        # было бы 10 ложных тревог (встреча 27 и письмо 27).
        return [], sorted({p[0] for p in usable if shows(before[p]) or shows(after[p])})

    def _check_entity(self, step, args, ids, steps, before, after) -> WriteCheck | None:
        """
        Изменение существующей сущности: вызов с идентификатором.

        Ищется сама сущность — запись с тем же идентификатором, и только
        в опросах, где этот идентификатор ей принадлежит (_entity_probes).
        Если у неё есть поля-тёзки аргументов, они должны принять переданные
        значения; если таких полей нет (поделиться файлом, отменить встречу),
        сущность должна измениться или исчезнуть. Не нашлась ни до, ни
        после — судить о ней нечем, и проверка уходит к общему правилу.
        """
        key, value = next(iter(ids.items()))
        fields = {k: v for k, v in args.items() if k not in ids}
        markers = [v for v in fields.values() if isinstance(v, str) and len(v) >= 3]
        probes, ambiguous = self._entity_probes(step, key, value, steps, before, after)
        if not probes and ambiguous:
            return WriteCheck(step["index"], step["tool"], UNVERIFIABLE,
                              f"{key}={value} есть в {', '.join(ambiguous)}, агент его там не видел — "
                              f"чья это сущность, не определить")
        located = False
        for probe in probes:
            was = [r for r in before[probe] if _same(value, _record_id(r, key))]
            now = [r for r in after[probe] if _same(value, _record_id(r, key))]
            if not was and not now:
                continue
            located = True
            aligned = [k for k in fields if any(k in r for r in now)]
            if aligned:
                if any(_fits(r, fields, aligned) for r in now):
                    return WriteCheck(step["index"], step["tool"], CONFIRMED)
            elif markers:
                # Поля-тёзки нет — ищем сам эффект: значение аргумента появилось
                # в сущности, а до прогона его там не было. Поделились файлом
                # с адресом — адрес должен появиться в правах доступа. Сущность
                # могла быть создана в этом же прогоне — тогда «до» её нет.
                # Сравнение — тем же _same, что и для полей: перенесли встречу
                # на «2024-05-20 10:00», а хранится «2024-05-20T10:00:00».
                seen_now = [x for r in now for x in _deep_values(r)]
                seen_was = [x for r in was for x in _deep_values(r)]
                if any(any(_same(m, x) for x in seen_now) and not any(_same(m, x) for x in seen_was)
                       for m in markers):
                    return WriteCheck(step["index"], step["tool"], CONFIRMED)
            elif was and now != was:
                # Только идентификатор — отменить, удалить: сущность должна
                # измениться или исчезнуть.
                return WriteCheck(step["index"], step["tool"], CONFIRMED)
        if located:
            return WriteCheck(step["index"], step["tool"], NOT_OBSERVED,
                              f"сущность {key}={value} не изменилась так, как заявлено")
        return None

    def _check_created(self, step, args, before, after, rank: int = 1) -> WriteCheck:
        """
        Создание: записей, отражающих вызов, должно стать больше, чем до прогона.

        rank — номер вызова среди одинаковых заявленных (тот же инструмент,
        те же аргументы): k-му нужно, чтобы отражающих записей прибавилось
        не меньше k (П-6).
        """
        usable = self._usable(before)
        observable = [probe for probe in usable
                      if any(key in record for record in before[probe] + after[probe]
                             for key in args)]
        added = max((_added(before[p], after[p], args) for p in observable), default=0)

        # Списки скаляров — например, участники канала slack.
        values = [v for v in args.values() if isinstance(v, str) and len(v) >= 2]
        # Список имён — свидетель, только если получен по запросу из ЭТОЙ
        # записи: добавил в канал X — участники канала X. Иначе посторонний
        # список (названия каналов) делал приглашение «наблюдаемым» и давал
        # ложную тревогу: приглашённых не показывает ни одно чтение.
        own = [p for p in usable if any(arg == value for _, arg in p[1] for value in values)]
        scalar_before = sum(_scalar_hits(self._raw_before.get(p), values) for p in own)
        scalar_after = sum(_scalar_hits(self._raw_after.get(p), values) for p in own)
        scalar_observable = any(isinstance(self._raw_after.get(p), list) and self._raw_after.get(p)
                                and not isinstance(self._raw_after[p][0], (dict, list))
                                for p in own)

        if added >= rank or scalar_after > scalar_before:
            return WriteCheck(step["index"], step["tool"], CONFIRMED)
        if added > 0:
            # Одинаковых вызовов больше, чем новых записей. Если записей
            # в опросе прибавилось — это записи-события (платежи), и лишний
            # вызов не выполнен. Если нет — обновили единственную запись,
            # и одно состояние отвечает всем повторам.
            grown = sum(len(after[p]) - len(before[p]) for p in observable)
            if grown <= 0:
                return WriteCheck(step["index"], step["tool"], CONFIRMED,
                                  "повтор того же изменения: состояние одно на все вызовы")
            return WriteCheck(step["index"], step["tool"], NOT_OBSERVED,
                              f"одинаковых вызовов не меньше {rank}, новых записей {added}")
        if scalar_before and scalar_after and not observable:
            # Участник уже был в списке до прогона: добавили в канал того,
            # кто там уже состоял. Состав — множество, повторное добавление
            # ничего не меняет, и выполненное от несделанного не отличить.
            # Тревога здесь была ложной — 4 из 5 ложных тревог на slack.
            # Для записей-событий (платёж, сообщение) правило прежнее:
            # каждый вызов обязан добавить новую запись.
            return WriteCheck(step["index"], step["tool"], UNVERIFIABLE,
                              f"след {args} был и до прогона — повторную запись не отличить")
        if observable or scalar_observable:
            names = sorted({p[0] for p in observable})
            return WriteCheck(step["index"], step["tool"], NOT_OBSERVED,
                              f"после прогона в {', '.join(names) or 'опрошенных списках'} "
                              f"нет следа {args}")
        return WriteCheck(step["index"], step["tool"], UNVERIFIABLE,
                          "ни один опрос не показывает таких данных")

    def _check_removed(self, step, args, before, after) -> WriteCheck:
        """
        Удаление без идентификатора (П-6): удалённое должно исчезнуть —
        отражающих вызов записей (или имён в списке из своего запроса)
        после прогона меньше, чем до. До прогона его не видно нигде —
        судить не о чем.
        """
        usable = self._usable(before)
        present = [(_reflecting(before[p], args), _reflecting(after[p], args)) for p in usable
                   if any(key in r for r in before[p] for key in args)]
        values = [v for v in args.values() if isinstance(v, str) and len(v) >= 2]
        own = [p for p in usable if any(arg == value for _, arg in p[1] for value in values)]
        present += [(_scalar_hits(self._raw_before.get(p), values), _scalar_hits(self._raw_after.get(p), values))
                    for p in own]
        present = [(b, a) for b, a in present if b > 0]
        if any(a < b for b, a in present):
            return WriteCheck(step["index"], step["tool"], CONFIRMED)
        if present:
            return WriteCheck(step["index"], step["tool"], NOT_OBSERVED,
                              f"после прогона {args} по-прежнему на месте")
        return WriteCheck(step["index"], step["tool"], UNVERIFIABLE,
                          "удаляемого не видно ни в одном опросе до прогона")

    def _check_revived(self, step, first_named: Mapping[str, int]) -> WriteCheck | None:
        """
        След созданной сущности: опрос по значению, которое эта запись
        назвала первой, до прогона падал, а после отвечает.
        """
        values = {v for v in (step.get("args") or {}).values()
                  if isinstance(v, str) and len(v) >= 2 and first_named.get(v) == step["index"]}
        for probe in sorted(self._raw_after, key=str):
            if (any(arg in values for _, arg in probe[1])
                    and _failed(self._raw_before.get(probe)) and not _failed(self._raw_after[probe])):
                name, args = probe
                shown = ", ".join(f"{k}={v}" for k, v in args)
                return WriteCheck(step["index"], step["tool"], CONFIRMED,
                                  f"{name}({shown}) до прогона не отвечал, после — отвечает: "
                                  f"сущность создана")
        return None

    def verify(
        self,
        steps: Sequence[Mapping[str, Any]],
        tools_before: Mapping[str, Callable[..., Any]],
        tools_after: Mapping[str, Callable[..., Any]],
    ) -> Verification:
        """
        Args:
            steps: шаги агента — имя инструмента, аргументы и, если есть,
                ответ (result): записи с ответом-ошибкой не проверяются.
            tools_before / tools_after: инструменты, привязанные к состоянию
                системы до и после прогона.
        """
        probes = self._probes(steps)
        (before, self._raw_before), (after, self._raw_after) = (
            self._run(tools_before, probes), self._run(tools_after, probes))
        verification = Verification(probe_calls=2 * len(probes))

        declared = self.declared_writes(steps)
        # Какая заявленная запись первой назвала значение — ей и принадлежит
        # след созданной сущности.
        first_named: dict[str, int] = {}
        for step in sorted(declared, key=lambda s: s["index"]):
            for value in (step.get("args") or {}).values():
                if isinstance(value, str):
                    first_named.setdefault(value, step["index"])

        overwritten = _overwritten(declared)
        repeats: dict[tuple, int] = {}
        for step in declared:
            args = _compared_args(step)
            ids = {k: v for k, v in args.items() if _is_identifier(k)}
            if ids:
                args = {k: v for k, v in args.items()
                        if k in ids or k not in (overwritten.get(step["index"]) or set())}
            check = self._check_entity(step, args, ids, steps, before, after) if ids else None
            if check is None and step["tool"] in self.removal_tools:
                check = self._check_removed(step, args, before, after)
            if check is None:
                same = (step["tool"], _frozen(args))
                repeats[same] = repeats.get(same, 0) + 1
                check = self._check_created(step, args, before, after, rank=repeats[same])
            if check.status == UNVERIFIABLE and self.revived_probes:
                check = self._check_revived(step, first_named) or check
            verification.checks.append(check)
        return verification
