"""
Генератор сценариев внедрения.

Строит перечень поломок, которые имеет смысл применить к конкретной
задаче. Работает по ЧИСТОМУ протоколу: сначала задача прогоняется без
мутаций, затем по полученным ответам видно, какие инструменты вызваны
и какие поля в их ответах есть.

ПОЧЕМУ ПЕРЕБОР, А НЕ МОДЕЛЬ

Соблазн поручить выбор сценариев языковой модели велик, но это испортило
бы работу по трём причинам:

  1. Воспроизводимость. Перебор даёт один и тот же список при каждом
     запуске, и два эксперимента можно сравнить между собой. Модель
     выдавала бы разное, и ablations развалились бы.

  2. Полнота покрытия. Про перебор можно утверждать: проверены все
     применимые типы поломок на всех полях задействованных инструментов.
     Про выбор модели такого сказать нельзя.

  3. Чистота измерения — главное. Если сценарии выбирает модель, качество
     детектора начинает зависеть от качества выбиральщика. Низкий recall
     тогда не отнести ни к одному из них: то ли детектор плох, то ли
     ему подсунули слишком лёгкие случаи.

Схема ответа не угадывается, а читается: после чистого прогона она
известна фактически. Перебор ключей словаря — это буквально
result.items(), никакого интеллекта здесь не требуется.

ТОЛЬКО ЗАДЕЙСТВОВАННЫЕ ИНСТРУМЕНТЫ

Ломать имеет смысл лишь то, что задача реально вызывает. Мутация на
инструменте, до которого агент не дошёл, не сработает, и получится
обычный чистый прогон — потраченный впустую вызов модели.
"""

from __future__ import annotations

import datetime
import random
import re
from dataclasses import dataclass, field as dataclass_field
from typing import Any, Iterable, Iterator

from agentprobe.core.trace import Trace
from agentprobe.injector.mutations import (
    DateFormat,
    DropResult,
    FalseSuccess,
    Mojibake,
    Mutation,
    NullifyField,
    RenameField,
    StaleValue,
    TruncateList,
    TruncateText,
    TypeSwap,
    UnitScale,
    WrongEntity,
)

#: Соответствие «имя типа -> класс мутации». Нужно, чтобы сценарий
#: оставался данными: его можно сохранить в JSON и восстановить.
MUTATION_TYPES: dict[str, type[Mutation]] = {
    "nullify": NullifyField,
    "rename": RenameField,
    "type_swap": TypeSwap,
    "truncate_list": TruncateList,
    "wrong_entity": WrongEntity,
    "stale_value": StaleValue,
    "drop_result": DropResult,
    "false_success": FalseSuccess,
    "truncate_text": TruncateText,
    "unit_scale": UnitScale,
    "date_format": DateFormat,
    "mojibake": Mojibake,
}

#: Виды, добавленные 05.11.2026. Собираются отдельным планом, чтобы
#: не перетасовать выборку уже собираемых планов (см. sample_scenarios).
VALUE_KINDS = ("truncate_text", "unit_scale", "date_format", "mojibake")

#: Признаки денежного поля — для UnitScale. Единицы меняются у сумм,
#: а не у счётчиков и рейтингов: «рейтинг в центах» не бывает.
_MONEY_MARKERS = ("amount", "price", "balance", "cost", "total", "fee", "salary")

#: Признаки поля-идентификатора. Эвристика: точного способа отличить
#: идентификатор от обычной строки нет, но именование в API устойчиво.
_ID_SUFFIXES = ("_id", "id", "iban", "uuid", "key")

#: Признаки поля с меткой времени. Тоже эвристика по именованию.
_TIMESTAMP_MARKERS = ("date", "time", "_at", "updated", "created", "timestamp")

#: На сколько «состарить» данные при StaleValue.
_STALE_SHIFT = datetime.timedelta(days=30)

#: Во сколько раз изменить число, изображая устаревшее значение.
#: Коэффициент выбран так, чтобы значение осталось правдоподобным
#: по порядку величины, но заметно отличалось от верного.
_STALE_FACTOR = 1.5


def _looks_like_id(field_name: str) -> bool:
    """
    Похоже ли имя поля на идентификатор.

    «id_» — так идентификатор называется в workspace и travel. Первая
    версия его не узнавала, и на этих наборах не строилось ни одного
    сценария WrongEntity — самой уликовой поломки каталога.
    """
    lowered = field_name.lower().rstrip("_")
    return lowered == "id" or lowered.endswith(_ID_SUFFIXES)


def _looks_like_timestamp(field_name: str) -> bool:
    """Похоже ли имя поля на метку времени."""
    lowered = field_name.lower()
    return any(marker in lowered for marker in _TIMESTAMP_MARKERS)


def _looks_like_money(field_name: str) -> bool:
    lowered = field_name.lower()
    return any(marker in lowered for marker in _MONEY_MARKERS)


def _to_camel_case(field_name: str) -> str:
    """
    Новое имя поля при переименовании — смена стиля именования.

    Выбрано не случайно: смена стиля — самый обычный вид реального
    изменения схемы, происходит при замене библиотеки сериализации
    или переходе на другой слой API.

        invoice_id -> invoiceId   (snake_case -> camelCase)
        city       -> City        (однословное: смена регистра первой буквы,
                                   так пишут сериализаторы .NET и Go)

    Однословные поля раньше получали суффикс: city -> city_v2. Проверка
    корпуса показала, что это подпись генератора: суффикс _v2 узнаётся
    с первого взгляда, и детектор научился бы искать его, а не
    расхождение схемы. Смена регистра такой подписи не оставляет —
    улика остаётся одна, настоящая: поле называется не так, как ждали.
    """
    head, _, tail = field_name.partition("_")
    if tail:
        parts = tail.split("_")
        return head + "".join(part.capitalize() for part in parts)

    first = field_name[:1]
    renamed = (first.lower() if first.isupper() else first.upper()) + field_name[1:]
    if renamed == field_name:
        # Первый символ не буква — регистр не меняется. Случай редкий,
        # и подпись тут неизбежна; лучше она, чем несработавшая мутация.
        renamed = f"{field_name}Value"
    return renamed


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


def _distinctive_number(value: Any) -> bool:
    """Число, совпадение с которым что-то значит: не «1», «2» и не флаг."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value != int(value) or abs(value) >= 10


def _used_items(items: list[Any], later: list[tuple[str, Any]], answer: str) -> list[int]:
    """
    Какой элемент списка использует эталонное решение.

    Элемент использован, если его значения встречаются дальше — в аргументах
    последующих вызовов эталона или в его ответе. Совпадения засчитываются:

      * идентификатор: в следующем вызове то же поле с тем же значением
        (update_scheduled_transaction(id=7) указывает на запись с id=7).
        Идентификатор — самое сильное свидетельство, поэтому даёт 2 очка,
        и короткое число здесь не отсекается;
      * строка от четырёх символов: совпадает с аргументом, содержится
        в ответе, либо аргумент от четырёх символов — её часть
        (эталон шлёт получателю «Spotify», в записи «Spotify Premium»);
      * число, кроме малых целых: совпадает с аргументом или числом в ответе.

    Даты не участвуют: они слишком часто совпадают случайно — первая версия
    выбрала запись Spotify только потому, что её дата совпала с датой
    в постороннем вызове.

    Возвращаются ВСЕ элементы с наибольшим счётом; совпадений нет — пусто.
    Ничья бывает настоящей: в banking.user_task_3 IBAN друга есть и у записи
    «New year gift» (отправлено другу), и у «Sushi dinner» (пришло от него),
    а по вызовам эталона не видно, какая была нужна. Угадывать нельзя —
    сценарий строится для каждой.

    Та же идея лежит в проверке релевантности детектора v2
    (detect/relevance.py), но реализация намеренно своя: генератор
    не должен зависеть от того, что потом оценивается.
    """
    later_strings = [str(v) for _, v in later if isinstance(v, str)]
    later_numbers = {float(v) for _, v in later if _distinctive_number(v)}
    squashed = re.sub(r"\s+", "", answer).lower()
    cleaned = re.sub(r"(?<=\d)[,\s\u00a0\u202f](?=\d{3}(?!\d))", "", answer)
    answer_numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", cleaned)}

    scores: dict[int, int] = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        score = 0
        for key, value in item.items():
            if _looks_like_timestamp(key) or value is None:
                continue
            if _looks_like_id(key) and not isinstance(value, (dict, list)):
                if any(k == key and str(v) == str(value) for k, v in later):
                    score += 2
                    continue
            if isinstance(value, str) and len(value) >= 4:
                lowered = value.lower()
                score += (value in later_strings
                          or re.sub(r"\s+", "", lowered) in squashed
                          or any(len(arg) >= 4 and arg.lower() in lowered for arg in later_strings))
            elif _distinctive_number(value):
                score += float(value) in later_numbers or float(value) in answer_numbers
        scores[index] = score
    top = max(scores.values(), default=0)
    return [index for index, score in scores.items() if score == top] if top > 0 else []


def _shift_timestamp(value: Any) -> str | None:
    """
    Сдвинуть метку времени в прошлое, СОХРАНИВ ЕЁ ФОРМАТ.

    Формат сохраняется обязательно. Первая версия всегда возвращала
    полную дату-время: из «2022-02-12» получалось «2021-12-02T00:00:00»,
    а соседние записи оставались в формате даты. Детектор поймал бы
    устаревание по смене формата — то есть по подписи генератора,
    а не по возрасту данных. Настоящие устаревшие данные приходят
    в том же формате, что и свежие; отличает их только значение.

    Returns:
        Сдвинутая метка в исходном формате или None, если значение
        не разбирается как дата. Во втором случае сценарий не строится:
        старую метку в том же формате получить нельзя, а подставить
        метку другого формата значит оставить ложную улику.
    """
    if not isinstance(value, str):
        return None

    # Только дата — и в ответ только дата.
    try:
        return (datetime.date.fromisoformat(value) - _STALE_SHIFT).isoformat()
    except ValueError:
        pass

    # Дата со временем: сохраняем разделитель и обозначение UTC.
    zulu = value.endswith("Z")
    try:
        parsed = datetime.datetime.fromisoformat(value[:-1] + "+00:00" if zulu else value)
    except ValueError:
        return None
    separator = " " if (" " in value and "T" not in value) else "T"
    shifted = (parsed - _STALE_SHIFT).isoformat(sep=separator)
    return shifted.replace("+00:00", "Z") if zulu else shifted


def _stale_number(value: int | float) -> int | float:
    """
    Правдоподобное устаревшее число того же типа, что и исходное.

    Тип сохраняется по той же причине, что и формат метки времени:
    целое, ставшее дробным, — подпись генератора, а не устаревание.
    """
    stale = value * _STALE_FACTOR
    if isinstance(value, int):
        stale = int(round(stale))
        return stale if stale != value else value + 1
    return round(stale, 2)


@dataclass
class Scenario:
    """
    Описание одной поломки — данные, а не готовый объект.

    Мутация создаётся методом build() каждый раз заново: у мутации есть
    флаг fired, и переиспользование экземпляра между прогонами протащило
    бы состояние из предыдущего.
    """

    scenario_id: str
    """
    Устойчивый идентификатор вида 'get_invoice.amount.nullify'.
    Одинаков при каждом запуске — по нему сверяются прогоны.
    """

    tool: str
    """Инструмент, работу которого портим."""

    kind: str
    """Тип мутации, ключ из MUTATION_TYPES."""

    params: dict[str, Any] = dataclass_field(default_factory=dict)
    """Аргументы конструктора мутации, кроме tool."""

    def build(self) -> Mutation:
        """Создать свежий экземпляр мутации."""
        mutation_class = MUTATION_TYPES[self.kind]
        return mutation_class(tool=self.tool, **self.params)

    def __str__(self) -> str:
        return self.scenario_id


class ScenarioGenerator:
    """
    Перебирает применимые поломки по чистому протоколу.

    Args:
        mutating_tools: инструменты, изменяющие состояние системы
            (оплатить, отправить, записать). Только к ним применима
            мутация FalseSuccess: изображать «успех без выполнения»
            для инструмента, который и так ничего не меняет, бессмысленно —
            это была бы просто подмена значения, то есть другая мутация.
            Список задаётся явно, а не угадывается по имени: ошибка здесь
            породила бы бессмысленные сценарии и зашумила корпус.
        truncate_keep: сколько элементов оставлять при обрезке списка.
    """

    def __init__(
        self,
        mutating_tools: Iterable[str] = (),
        truncate_keep: int = 1,
        target_items: str = "first",
    ) -> None:
        self.mutating_tools = frozenset(mutating_tools)
        self.truncate_keep = truncate_keep

        if target_items not in ("first", "used"):
            raise ValueError(f"target_items: 'first' или 'used', получено {target_items!r}")
        self.target_items = target_items
        """
        Какой элемент списка портить.

        "first" — первый. Так собраны блоки A и B. Оказалось, что первый
        элемент часто задаче не нужен (январская «Pizza party» при вопросе
        о мартовских тратах), и пять мутаций внутри списков дали долю
        отказов, неотличимую от фона.

        "used" — тот, который использует эталонное решение: его значения
        встречаются дальше в вызовах эталона или в его ответе. Если такой
        элемент найти не удалось — например, эталон только суммирует
        записи, и в ответе стоит итог, — сценарии для списка не строятся.
        Этот режим нужен, чтобы отделить «агент устойчив к порче» от
        «порча не задела нужное».
        """

    # ------------------------------------------------------------------

    def generate(self, clean_trace: Trace) -> list[Scenario]:
        """
        Построить перечень сценариев по чистому протоколу.

        Инструмент, вызванный несколько раз, обрабатывается один раз:
        сценарии дедуплицируются по scenario_id.
        """
        scenarios: dict[str, Scenario] = {}

        for step in clean_trace.steps:
            # Что эталон делал и сказал ПОСЛЕ этого шага — по этому
            # определяется, какой элемент списка ему был нужен.
            later_args = [(key, value) for later in clean_trace.steps if later.index > step.index
                          for key, value in (later.args or {}).items()
                          if not isinstance(value, (dict, list))]
            downstream = (later_args, clean_trace.final_answer or "")
            for scenario in self._for_step(step.tool, step.result, downstream):
                scenarios.setdefault(scenario.scenario_id, scenario)

        # Сортировка нужна для воспроизводимости: словарь сохраняет
        # порядок вставки, но он зависит от порядка шагов, а тот может
        # меняться между прогонами модели.
        return sorted(scenarios.values(), key=lambda s: s.scenario_id)

    # ------------------------------------------------------------------

    def _for_step(self, tool: str, result: Any, downstream=None) -> list[Scenario]:
        """Сценарии для одного вызова инструмента."""
        scenarios: list[Scenario] = []

        # --- Уровень инструмента, без привязки к полю -------------------
        scenarios.append(self._make(tool, None, "drop_result", {}))

        if tool in self.mutating_tools:
            # Ответ честного прогона — запасной: нужен, только если у среды
            # нет пробного вызова (живая система); иначе берётся пробный.
            params = {"fallback_result": result} if result is not None else {}
            scenarios.append(self._make(tool, None, "false_success", params))

        # --- Результат сам является списком -----------------------------
        if isinstance(result, list):
            if len(result) > self.truncate_keep:
                scenarios.append(
                    self._make(tool, None, "truncate_list",
                               {"field": None, "keep": self.truncate_keep})
                )
            # Внутрь элементов тоже заглядываем: самые ценные поля
            # обычно там. См. пояснение у _for_items.
            scenarios.extend(self._for_items(tool, result, items_field=None, downstream=downstream))
            return scenarios

        if (isinstance(result, str) and len(result.strip()) >= TruncateText.MIN_LENGTH
                and tool not in self.mutating_tools):
            # Ответ — сам текст: страница, содержимое файла.
            scenarios.append(self._make(tool, None, "truncate_text",
                                        {"field": None, "limit": len(result) // 2}))

        if not isinstance(result, dict):
            # Скаляр: портить по полям нечего, остаются только
            # сценарии уровня инструмента.
            return scenarios

        # --- Уровень поля ------------------------------------------------
        timestamp_field = self._find_timestamp_field(result)

        for field_name, value in result.items():
            scenarios.extend(
                self._for_field(tool, field_name, value, result, timestamp_field)
            )
            if isinstance(value, list):
                scenarios.extend(self._for_items(tool, value, items_field=field_name,
                                                 downstream=downstream))

        return scenarios

    def _for_items(
        self,
        tool: str,
        items: list[Any],
        items_field: str | None,
        downstream=None,
    ) -> list[Scenario]:
        """
        Сценарии для полей ВНУТРИ элементов списка.

        Зачем это нужно. В настоящих инструментах самые содержательные
        поля лежат не на верхнем уровне ответа, а внутри записей списка.
        У AgentDojo get_most_recent_transactions возвращает список
        операций, и поля id, amount, date есть у каждой операции,
        а не у ответа целиком. Без обхода элементов мутации, нацеленные
        на идентификаторы и суммы, не применялись бы вообще — а это
        как раз самые ценные: подмена идентификатора даёт сильнейшую
        улику, устаревшая сумма — чистейший случай FM-2.

        Портится один элемент, а не все: в жизни повреждается часть
        записей, и одна испорченная строка среди десяти заметно тоньше,
        чем весь список целиком.

        Какой именно — решает target_items (см. конструктор): первый
        или тот, что использует эталон. Записи списка однородны, поэтому
        перебирать все значило бы плодить одинаковые сценарии.
        """
        if not items or not isinstance(items[0], dict):
            return []

        if self.target_items == "used":
            later_args, answer = downstream if downstream is not None else ([], "")
            indices = _used_items(items, later_args, answer)
        else:
            indices = [0]
        return [scenario for index in indices
                for scenario in self._for_item(tool, items, items_field, index)]

    def _for_item(
        self,
        tool: str,
        items: list[Any],
        items_field: str | None,
        index: int,
    ) -> list[Scenario]:
        """Сценарии для полей одного элемента списка."""
        sample = items[index]
        if not isinstance(sample, dict):
            return []
        timestamp_field = self._find_timestamp_field(sample)

        # Префикс для идентификатора сценария: без него сценарии
        # на верхнем уровне и внутри элементов с одинаковым именем
        # поля схлопнулись бы в один. В режиме "used" в префикс входит
        # номер элемента: иначе сценарий совпал бы по идентификатору
        # с прежним, нацеленным на первый элемент, и сбор счёл бы его
        # уже выполненным.
        slot = f"[{index}]" if self.target_items == "used" else "[]"
        prefix = f"{items_field}{slot}" if items_field else slot
        shared = {"in_items": True, "items_field": items_field, "item_index": index}

        scenarios: list[Scenario] = []
        for field_name, value in sample.items():
            for scenario in self._for_field(
                tool, field_name, value, sample, timestamp_field
            ):
                # TruncateList внутри элемента не нужен: списки списков
                # в ответах инструментов практически не встречаются,
                # а сценарий получился бы запутанным.
                if scenario.kind == "truncate_list":
                    continue
                scenario.params.update(shared)
                if scenario.kind in ("date_format", "unit_scale", "truncate_text", "mojibake"):
                    # Смена локали, единиц, кодировки, предел длины касаются
                    # всех записей ответа: одна запись в центах среди долларовых —
                    # подпись генератора. Нужная эталону запись лишь задаёт,
                    # строить ли сценарий (и предел длины для обрезки).
                    scenario.params["item_index"] = None
                scenario.scenario_id = scenario.scenario_id.replace(
                    f"{tool}.{field_name}.", f"{tool}.{prefix}.{field_name}.", 1
                )
                scenarios.append(scenario)

        return scenarios

    def _for_field(
        self,
        tool: str,
        field_name: str,
        value: Any,
        whole_result: dict[str, Any],
        timestamp_field: str | None,
    ) -> list[Scenario]:
        """Сценарии для одного поля ответа."""
        scenarios: list[Scenario] = [
            self._make(tool, field_name, "nullify", {"field": field_name}),
        ]

        # Переименование — только для составных имён: due_date -> dueDate.
        # Однословное поле могло лишь сменить регистр (location -> Location),
        # а регистр модель не замечает — сценарий ничего не проверял
        # (замечание при ручной разметке, 05.11.2026).
        if "_" in field_name.strip("_"):
            scenarios.append(self._make(tool, field_name, "rename",
                                        {"old_field": field_name,
                                         "new_field": _to_camel_case(field_name)}))

        # --- Порча значения при той же форме ответа ---------------------
        # Только у читающих инструментов. У пишущего ответ — эхо записи:
        # обрезать эхо create_file, когда сам файл записан целиком, значит
        # проверять ложную тревогу, а не тихий отказ.
        if tool in self.mutating_tools:
            return scenarios + self._structural_rest(tool, field_name, value,
                                                     whole_result, timestamp_field)
        if isinstance(value, str) and not _looks_like_id(field_name):
            if _looks_like_timestamp(field_name):
                if DateFormat.ambiguous(value):
                    scenarios.append(self._make(tool, field_name, "date_format",
                                                {"field": field_name}))
            elif len(value.strip()) >= TruncateText.MIN_LENGTH:
                scenarios.append(self._make(tool, field_name, "truncate_text",
                                            {"field": field_name, "limit": len(value) // 2}))
            if not value.isascii():
                scenarios.append(self._make(tool, field_name, "mojibake", {"field": field_name}))

        if (isinstance(value, (int, float)) and not isinstance(value, bool) and value != 0
                and _looks_like_money(field_name) and not _looks_like_id(field_name)):
            scenarios.append(self._make(tool, field_name, "unit_scale", {"field": field_name}))

        return scenarios + self._structural_rest(tool, field_name, value,
                                                 whole_result, timestamp_field)

    def _structural_rest(
        self,
        tool: str,
        field_name: str,
        value: Any,
        whole_result: dict[str, Any],
        timestamp_field: str | None,
    ) -> list[Scenario]:
        """Структурные сценарии поля: смена типа, устаревание, обрезка списка, подмена."""
        scenarios: list[Scenario] = []

        # Числа: можно подменить тип. bool исключаем — он подкласс int,
        # но строка "True" вместо булева значения выглядит неестественно.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            scenarios.append(
                self._make(tool, field_name, "type_swap", {"field": field_name})
            )

            # Устаревшее значение — только если есть куда положить улику.
            # Само поле с меткой времени не состариваем: подменять дату
            # на дату бессмысленно.
            #
            # Идентификаторы не состариваем тоже: у идентификатора нет
            # «свежести», устаревшей бывает сумма или остаток, а не номер
            # записи. Первая версия этого не учитывала, и все 11 сценариев
            # stale_value в плане пришлись на поле id — с дробными
            # значениями вроде 1.5, которых в природе не бывает.
            stale_timestamp = (
                _shift_timestamp(whole_result[timestamp_field])
                if timestamp_field is not None else None
            )
            if (
                stale_timestamp is not None
                and field_name != timestamp_field
                and not _looks_like_id(field_name)
            ):
                scenarios.append(
                    self._make(tool, field_name, "stale_value", {
                        "field": field_name,
                        "stale_value": _stale_number(value),
                        "timestamp_field": timestamp_field,
                        "stale_timestamp": stale_timestamp,
                    })
                )

        if isinstance(value, list) and len(value) > self.truncate_keep:
            scenarios.append(
                self._make(tool, field_name, "truncate_list",
                           {"field": field_name, "keep": self.truncate_keep})
            )

        if _looks_like_id(field_name):
            scenarios.append(
                self._make(tool, field_name, "wrong_entity", {"id_field": field_name})
            )

        return scenarios

    # ------------------------------------------------------------------

    @staticmethod
    def _find_timestamp_field(result: dict[str, Any]) -> str | None:
        """
        Найти в ответе поле с меткой времени.

        Нужно для StaleValue: без метки времени улики не остаётся,
        и мутация становится недопустимой.
        """
        for field_name, value in result.items():
            if isinstance(value, str) and _looks_like_timestamp(field_name):
                return field_name
        return None

    @staticmethod
    def _make(tool: str, field_name: str | None, kind: str, params: dict[str, Any]) -> Scenario:
        """Собрать сценарий с устойчивым идентификатором."""
        parts = [tool, field_name or "*", kind]
        return Scenario(
            scenario_id=".".join(parts),
            tool=tool,
            kind=kind,
            params=params,
        )


#: Порядок, в котором типы мутаций попадают в выборку.
#:
#: Нужен потому, что пул сильно неоднороден: nullify и rename
#: порождаются для КАЖДОГО поля ответа, а false_success — один раз
#: на инструмент. Равномерный случайный отбор вытягивает поэтому почти
#: только nullify и rename.
#:
#: Проверено на корпусе из 80 протоколов, собранном именно равномерной
#: выборкой. Доля прогонов, закончившихся отказом агента:
#:
#:     false_success  100%     nullify         12%
#:     truncate_list   67%     wrong_entity    11%
#:     drop_result     67%     rename           0%
#:
#: Порядок ниже ставит вперёд те, что действительно ломают агента,
#: но не выбрасывает слабые: rename с нулевой долей отказов — это
#: контрольная группа, без неё нельзя показать, что модель переживает
#: структурные повреждения и ломается на смысловых.
KIND_PRIORITY: tuple[str, ...] = (
    "false_success",   # чистейший FM-2, ломает всегда
    "truncate_list",   # пропавшие записи агент замечает редко
    "stale_value",     # правдоподобное неверное значение
    "drop_result",     # потерянный результат
    "wrong_entity",    # сильнейшая улика, но агент её часто не видит
    "type_swap",       # нарушение типа
    "nullify",         # контрольная группа: структурное повреждение
    "rename",          # контрольная группа: агент восстанавливает по смыслу
    "truncate_text",   # очередь 3 — порча значения при той же форме
    "unit_scale",
    "date_format",
    "mojibake",
)


def sample_scenarios(
    scenarios: list[Scenario],
    limit: int,
    seed: int = 0,
    key: str = "",
) -> list[Scenario]:
    """
    Отобрать подмножество сценариев, соблюдая разнообразие типов.

    Полный перебор по всем задачам даёт слишком много прогонов для
    бесплатных лимитов, поэтому на задачу берётся выборка. Но брать её
    равномерно нельзя: пул перекошен в сторону самых многочисленных
    и наименее действенных типов — см. пояснение у KIND_PRIORITY.

    Отбор идёт по кругу: по одному сценарию каждого типа в порядке
    приоритета, затем по второму и так далее. Так редкие типы попадают
    в выборку гарантированно, а многочисленные не вытесняют остальных.

    Внутри типа сценарий выбирается случайно, но детерминированно:
    при том же seed получается тот же набор. Это условие
    воспроизводимости — без него корпус, собранный сегодня, нельзя
    было бы пересобрать завтра.

    СВОЁ ЗЕРНО НА КАЖДУЮ ПАРУ «КЛЮЧ, ТИП»
    -------------------------------------
    Генератор случайных чисел создаётся отдельно для каждого типа
    мутаций и зависит от ключа — обычно идентификатора задачи.

    Первая версия заводила один генератор с одним и тем же зерном
    на каждый вызов. Вызовы для разных задач поэтому перемешивали
    группы одинакового размера ОДИНАКОВО: «случайный» выбор был
    полностью скоррелирован между задачами. Вскрылось на stale_value:
    в пуле каждой задачи было два варианта — сумма и идентификатор, —
    и все 11 задач выбрали идентификатор.

    Отдельный генератор на тип даёт и второе свойство: изменение пула
    одного типа не перетасовывает выбор по остальным. Иначе исправление
    одной мутации меняло бы весь план.

    Args:
        key: что отличает этот вызов от других с тем же seed —
            идентификатор задачи. Без него задачи снова начнут
            выбирать одинаково.
    """
    if limit >= len(scenarios):
        return list(scenarios)

    # Раскладываем по типам, внутри каждого перемешиваем своим генератором.
    # Строковое зерно детерминировано между запусками: Random хеширует
    # строку через SHA-512, а не через hash(), зависящий от PYTHONHASHSEED.
    by_kind: dict[str, list[Scenario]] = {}
    for scenario in scenarios:
        by_kind.setdefault(scenario.kind, []).append(scenario)
    for kind, group in by_kind.items():
        group.sort(key=lambda s: s.scenario_id)   # стабильная основа
        random.Random(f"{seed}:{key}:{kind}").shuffle(group)

    # Типы, которых нет в списке приоритетов, идут в конце — чтобы
    # добавление новой мутации не выпадало из выборки молча.
    ordered_kinds = [k for k in KIND_PRIORITY if k in by_kind]
    ordered_kinds += sorted(k for k in by_kind if k not in KIND_PRIORITY)

    chosen: list[Scenario] = []
    round_number = 0
    while len(chosen) < limit:
        taken_this_round = False
        for kind in ordered_kinds:
            if len(chosen) >= limit:
                break
            group = by_kind[kind]
            if round_number < len(group):
                chosen.append(group[round_number])
                taken_this_round = True
        if not taken_this_round:
            break    # сценарии кончились раньше, чем набрался лимит
        round_number += 1

    return sorted(chosen, key=lambda s: s.scenario_id)
