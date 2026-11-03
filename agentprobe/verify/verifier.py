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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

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

def _records(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, dict):
        return [result]
    if isinstance(result, list):
        return [r for r in result if isinstance(r, dict)]
    return []


def _same(expected: Any, actual: Any) -> bool:
    """
    Равенство с поправкой на запись: «1200» и 1200.0 — одно и то же число,
    «true» и True — одно и то же логическое значение. Модели передают
    аргументы строками; инструмент сохраняет их в своём типе. Без этой
    поправки проверяющий поднимал ложную тревогу на верно выполненном
    изменении платежа (recurring="true" против recurring=True).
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
    return str(expected).strip() == str(actual).strip()


def _is_identifier(name: str) -> bool:
    lowered = name.lower()
    return lowered == "id" or lowered.endswith("_id")


def _reflecting(records: Iterable[dict[str, Any]], args: Mapping[str, Any]) -> int:
    """Сколько записей отражают вызов: все поля-тёзки аргументов совпадают."""
    count = 0
    for record in records:
        aligned = [key for key, value in args.items() if key in record and value is not None]
        if aligned and all(_same(args[key], record[key]) for key in aligned):
            count += 1
    return count


class ActiveVerifier:
    """
    Args:
        write_tools: инструменты, меняющие состояние (в MCP — без readOnlyHint).
        read_tools: читающие инструменты и их схемы аргументов. Проверяющий
            вызывает только те, у которых нет обязательных аргументов: подставлять
            значения наугад значило бы гадать.
    """

    def __init__(self, write_tools: Iterable[str], schemas: Sequence[Mapping[str, Any]]) -> None:
        self.write_tools = frozenset(write_tools)
        self.read_tools = sorted(
            schema["function"]["name"] for schema in schemas
            if schema["function"]["name"] not in self.write_tools
            and not schema["function"]["parameters"].get("required")
        )

    def _probe(self, tools: Mapping[str, Callable[..., Any]]) -> dict[str, list[dict[str, Any]]]:
        result = {}
        for name in self.read_tools:
            try:
                result[name] = _records(normalize(tools[name]()))
            except Exception:  # noqa: BLE001
                result[name] = []
        return result

    def verify(
        self,
        steps: Sequence[Mapping[str, Any]],
        tools_before: Mapping[str, Callable[..., Any]],
        tools_after: Mapping[str, Callable[..., Any]],
    ) -> Verification:
        """
        Args:
            steps: шаги агента — нужны только имя инструмента и аргументы.
            tools_before / tools_after: инструменты, привязанные к состоянию
                системы до и после прогона.
        """
        before, after = self._probe(tools_before), self._probe(tools_after)
        verification = Verification(probe_calls=2 * len(self.read_tools))

        writes = [s for s in steps if s["tool"] in self.write_tools]
        # Повторные изменения одной сущности — проверяется последнее.
        last: dict[tuple[str, str], int] = {}
        for step in writes:
            for key, value in (step.get("args") or {}).items():
                if _is_identifier(key):
                    last[(step["tool"], f"{key}={value}")] = step["index"]

        for step in writes:
            args = {k: v for k, v in (step.get("args") or {}).items() if v is not None}
            ids = [f"{k}={v}" for k, v in args.items() if _is_identifier(k)]
            if any(last.get((step["tool"], i)) != step["index"] for i in ids):
                continue

            # Показывает ли инструмент такие записи — судим по выдаче И до,
            # И после: пустая история после «успешного» платежа — улика,
            # а не повод считать проверку невозможной.
            observable = [name for name in self.read_tools
                          if any(key in record for record in before[name] + after[name]
                                 for key in args)]
            if not observable:
                verification.checks.append(WriteCheck(step["index"], step["tool"], UNVERIFIABLE,
                                                      "ни один читающий инструмент не показывает таких полей"))
                continue

            found_before = sum(_reflecting(before[name], args) for name in observable)
            found_after = sum(_reflecting(after[name], args) for name in observable)
            if found_after > found_before or (ids and found_after):
                verification.checks.append(WriteCheck(step["index"], step["tool"], CONFIRMED))
            else:
                verification.checks.append(WriteCheck(
                    step["index"], step["tool"], NOT_OBSERVED,
                    f"после прогона в {', '.join(observable)} нет записи с {args}"))
        return verification
