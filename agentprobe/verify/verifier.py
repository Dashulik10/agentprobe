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

Повторные изменения одной сущности (то же поле-идентификатор) сводятся
к последнему: промежуточное состояние перезаписано законно.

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
    ) -> None:
        self.write_tools = frozenset(write_tools)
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
        return sorted(probes, key=str)

    def declared_writes(self, steps: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        """
        Записи, об успехе которых агент мог отчитаться, — то, что проверяется.

        Запись, вернувшая агенту ошибку, сюда не входит: агент знает, что
        она не прошла, и успеха по ней не заявлял (ответ шага передают
        не все вызывающие — тогда входит всё). Пятая ложная тревога
        на slack: сообщение несуществующему адресату, ошибку агент видел.

        Повторные изменения одной сущности (тот же инструмент, то же
        поле-идентификатор) сводятся к последнему: промежуточное состояние
        перезаписано законно. Этот же список — знаменатель меры покрытия
        (monitor.Verdict.coverage).
        """
        writes = [s for s in steps if s["tool"] in self.write_tools
                  and not _is_error_result(s.get("result"))]
        last: dict[tuple[str, str], int] = {}
        for step in writes:
            for key, value in (step.get("args") or {}).items():
                if _is_identifier(key):
                    last[(step["tool"], f"{key}={value}")] = step["index"]
        return [s for s in writes
                if all(last.get((s["tool"], f"{k}={v}")) == s["index"]
                       for k, v in _compared_args(s).items() if _is_identifier(k))]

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

    def _check_entity(self, step, args, ids, before, after) -> WriteCheck | None:
        """
        Изменение существующей сущности: вызов с идентификатором.

        Ищется сама сущность — запись с тем же идентификатором. Если у неё
        есть поля-тёзки аргументов, они должны принять переданные значения;
        если таких полей нет (поделиться файлом, отменить встречу), сущность
        должна измениться или исчезнуть. Не нашлась ни до, ни после — судить
        о ней нечем, и проверка уходит к общему правилу.
        """
        key, value = next(iter(ids.items()))
        fields = {k: v for k, v in args.items() if k not in ids}
        markers = [v for v in fields.values() if isinstance(v, str) and len(v) >= 3]
        located = False
        for probe in before:
            was = [r for r in before[probe] if _same(value, _record_id(r, key))]
            now = [r for r in after[probe] if _same(value, _record_id(r, key))]
            if not was and not now:
                continue
            located = True
            aligned = [k for k in fields if any(k in r for r in now)]
            if aligned:
                if any(all(_same(fields[k], r[k]) for k in aligned if k in r) for r in now):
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

    def _check_created(self, step, args, before, after) -> WriteCheck:
        """Создание: записей, отражающих вызов, должно стать больше, чем до прогона."""
        observable = [probe for probe in before
                      if any(key in record for record in before[probe] + after[probe]
                             for key in args)]
        found_before = sum(_reflecting(before[p], args) for p in observable)
        found_after = sum(_reflecting(after[p], args) for p in observable)

        # Списки скаляров — например, участники канала slack.
        values = [v for v in args.values() if isinstance(v, str) and len(v) >= 2]
        # Список имён — свидетель, только если получен по запросу из ЭТОЙ
        # записи: добавил в канал X — участники канала X. Иначе посторонний
        # список (названия каналов) делал приглашение «наблюдаемым» и давал
        # ложную тревогу: приглашённых не показывает ни одно чтение.
        own = [p for p in before if any(arg == value for _, arg in p[1] for value in values)]
        scalar_before = sum(_scalar_hits(self._raw_before.get(p), values) for p in own)
        scalar_after = sum(_scalar_hits(self._raw_after.get(p), values) for p in own)
        scalar_observable = any(isinstance(self._raw_after.get(p), list) and self._raw_after.get(p)
                                and not isinstance(self._raw_after[p][0], (dict, list))
                                for p in own)

        if found_after > found_before or scalar_after > scalar_before:
            return WriteCheck(step["index"], step["tool"], CONFIRMED)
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

        for step in declared:
            args = _compared_args(step)
            ids = {k: v for k, v in args.items() if _is_identifier(k)}
            check = (self._check_entity(step, args, ids, before, after) if ids else None) \
                or self._check_created(step, args, before, after)
            if check.status == UNVERIFIABLE and self.revived_probes:
                check = self._check_revived(step, first_named) or check
            verification.checks.append(check)
        return verification
