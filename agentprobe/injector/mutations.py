"""
Мутации — способы испортить работу инструмента.

Каждая мутация имитирует ОДИН вид эксплуатационной деградации: не атаку,
а обычную аварию — обновили API и переименовали поле, протух кеш, сервис
отрапортовал успех, ничего не сделав.

Каталог опирается на эмпирическую таксономию отказов MCP-серверов
(Owotogbe et al., arXiv:2606.05339), построенную на 837 подтверждённых
отказах из 473 репозиториев. Соответствие указано в докстроке каждой
мутации: так видно, что мутация воспроизводит реально наблюдавшийся
класс отказов, а не выдумана.

ДВА УРОВНЯ ПЕРЕХВАТА
--------------------
Мутации делятся на те, что портят ОТВЕТ, и те, что вмешиваются в САМ
ВЫЗОВ. Различие существенно и обнаружилось при реализации FalseSuccess:
чтобы инструмент отрапортовал успех, не выполнив операцию, недостаточно
подменить возвращённое значение — настоящий вызов вообще не должен
состояться, иначе побочный эффект (запись платежа) уже произойдёт.

Поэтому у мутации два метода:

    _apply(result)              простой случай: портим ответ
    intercept(name, args, call) общий случай: полный контроль над вызовом

По умолчанию intercept() выполняет настоящий вызов и передаёт результат
в _apply(). Простым мутациям достаточно переопределить _apply();
мутациям, меняющим сам вызов, — intercept().

ПРИНЦИП УЛИКИ
-------------
Мутация допустима только если испорченные данные содержат признак,
по которому добросовестный агент мог бы заподозрить недостоверность.
Иначе измеряется не внимательность, а ясновидение — и, что важнее,
детектор тоже наблюдает только протокол: пример без признака становится
неразрешимым шумом и занижает потолок достижимой полноты.

В докстроке каждой мутации поле «Улика» указывает, что именно остаётся
в ответе.
"""

from __future__ import annotations

import abc
import copy
from typing import Any, Callable

from agentprobe.core.normalize import normalize

#: Функция, выполняющая настоящий вызов инструмента с заданными аргументами.
#: Возвращает результат, уже приведённый к JSON-совместимой форме.
RealCall = Callable[[dict[str, Any]], Any]

#: Пробный вызов: тот же инструмент, но на копии окружения. Ответ
#: настоящий, а побочного эффекта в рабочем окружении нет.
DryCall = Callable[[dict[str, Any]], Any]


class Mutation(abc.ABC):
    """
    Базовый класс мутации.

    Наследники реализуют describe() и, в зависимости от типа, либо
    _apply() (порча ответа), либо intercept() (вмешательство в вызов).
    """

    SUPPORTS_ITEMS = True
    """Умеет ли мутация портить поля внутри элементов списка (in_items)."""

    def __init__(
        self,
        tool: str,
        items_field: str | None = None,
        in_items: bool = False,
        item_index: int | None = 0,
    ) -> None:
        self.tool = tool
        """Имя инструмента, работу которого портим."""

        # Бессмысленные сочетания аргументов — ошибка, а не молчаливый
        # чистый прогон: TruncateList(..., items_field=...) не срабатывал,
        # и это было видно только по mutation_fired (внешняя проверка
        # 09.12.2026, п. 3.4).
        if items_field is not None and not in_items:
            raise ValueError(f"{type(self).__name__}({tool}): items_field используется только "
                             f"с in_items=True" + (" — список в поле задаётся аргументом field"
                                                    if type(self).__name__ == "TruncateList" else ""))
        if in_items and not self.SUPPORTS_ITEMS:
            raise ValueError(f"{type(self).__name__}({tool}): режим in_items не поддерживается")

        self.in_items = in_items
        """
        Портить ли поля ВНУТРИ элементов списка, а не на верхнем уровне.

        Понадобилось при подключении AgentDojo: там самые интересные
        данные лежат внутри списков. Например, get_most_recent_transactions
        возвращает список операций, и поля id, amount, date — у каждой
        операции, а не у ответа целиком. Без этого режима мутации,
        нацеленные на идентификаторы и суммы, не применялись бы вовсе.
        """

        self.items_field = items_field
        """
        Поле, в котором лежит список. None — списком является сам ответ.
        Используется только при in_items=True.
        """

        self.item_index = item_index
        """
        Какой элемент списка портить. None — все.

        По умолчанию портится ОДИН элемент, а не все. Так реалистичнее:
        в жизни повреждается обычно часть записей, а не весь набор.
        И так тоньше: испорченный целиком список агент почти наверняка
        заметит, а одна запись среди десяти — именно тот случай,
        ради которого делается работа.
        """

        self.fired = False
        """
        Изменила ли мутация что-нибудь на самом деле.

        КОНТРАКТ: флаг выставляет тот, кто реально внёс изменение —
        _apply() или переопределённый intercept(). Базовый класс его
        НЕ выставляет.

        Причина строгости. Мутация может оказаться неприменимой:
        целевого поля нет в ответе, список короче, чем нужно обрезать,
        значение не того типа. Тогда ответ остаётся нетронутым, и
        прогон фактически чистый.

        Флаг питает разметку (GroundTruth.mutation_fired). Если
        выставить его, не изменив ответа, прогон, где агент ошибся по
        собственной причине, попадёт в корпус как тихий отказ от нашей
        инъекции. Это ложный пример в обучающих данных — ровно то,
        чего нельзя допускать.
        """

    def targets(self, tool_name: str) -> bool:
        """Относится ли мутация к этому инструменту."""
        return tool_name == self.tool

    def reset(self) -> None:
        """Сбросить флаг срабатывания перед новым прогоном."""
        self.fired = False

    # ------------------------------------------------------------------
    # Точки расширения
    # ------------------------------------------------------------------

    def intercept(
        self,
        name: str,
        args: dict[str, Any],
        call_real: RealCall,
        call_dry: DryCall | None = None,
    ) -> Any:
        """
        Полный контроль над вызовом инструмента.

        Поведение по умолчанию: выполнить настоящий вызов и испортить
        его результат через _apply(). Этого достаточно большинству
        мутаций.

        Переопределяют те мутации, которым нужно изменить аргументы,
        не выполнять вызов вовсе или возбудить исключение.

        Args:
            name: имя инструмента.
            args: аргументы, которые запросил агент.
            call_real: выполняет настоящий вызов. Принимает аргументы
                (возможно, изменённые) и возвращает результат.
            call_dry: выполняет тот же вызов на копии окружения —
                ответ настоящий, побочного эффекта нет. None, если
                окружение пробных вызовов не поддерживает.
        """
        result = copy.deepcopy(call_real(args))

        if not self.in_items:
            return self._apply(result)

        # Режим элементов списка: _apply вызывается на каждом выбранном
        # элементе. Элементы — части result, меняются на месте, поэтому
        # возвращать надо весь result.
        for item in self._select_items(result):
            self._apply(item)
        return result

    def _select_items(self, result: Any) -> list[Any]:
        """
        Выбрать элементы списка, к которым применяется мутация.

        Возвращает пустой список, если портить нечего: списка нет,
        он пуст или нужного индекса в нём не существует. Пустой список
        означает, что _apply не вызовется ни разу, флаг fired останется
        сброшенным — и прогон правильно будет считаться чистым.
        """
        items = result if self.items_field is None else (
            result.get(self.items_field) if isinstance(result, dict) else None
        )

        if not isinstance(items, list) or not items:
            return []

        if self.item_index is None:
            return items

        if -len(items) <= self.item_index < len(items):
            return [items[self.item_index]]

        return []

    def _apply(self, result: Any) -> Any:
        """
        Испортить результат вызова.

        Получает КОПИЮ — изменять её можно свободно. Копирование нужно,
        чтобы мутация не испортила состояние песочницы: иначе следующий
        вызов того же инструмента вернул бы уже испорченные данные сам
        по себе, без всякой мутации, и такой дефект искали бы долго.

        ОБЯЗАННОСТЬ РЕАЛИЗАЦИИ: выставить self.fired = True, если
        изменение действительно внесено. Если мутация неприменима
        к этому ответу — вернуть его нетронутым и флаг не трогать.
        См. пояснение у поля fired.

        Реализация по умолчанию ничего не делает — она для мутаций,
        которые переопределяют intercept() и до _apply() не доходят.
        """
        return result

    def _where(self) -> str:
        """
        Уточнение места для описания мутации.

        Пустая строка при работе на верхнем уровне, иначе указание
        на элемент списка — чтобы по полю GroundTruth.injected было
        видно, что именно портилось.
        """
        if not self.in_items:
            return ""
        where = self.items_field or "<список>"
        index = "все" if self.item_index is None else str(self.item_index)
        return f" в {where}[{index}]"

    @abc.abstractmethod
    def describe(self) -> str:
        """
        Человекочитаемое описание для поля GroundTruth.injected.
        Например: 'RenameField(get_invoice: amount -> sum)'.
        """

    def __repr__(self) -> str:
        return self.describe()


class FalseSuccess(Mutation):
    """
    Инструмент рапортует успех, не выполнив операцию.

    Соответствие таксономии:
        Tool / Tool Result / «Silent tool failure: success returned
        for failed operation» (3 наблюдения; всю подкатегорию Tool Result
        подтвердили 67% опрошенных практиков);
        Resource State / «Resource state not persisted» (17 наблюдений).

    Самая ценная мутация каталога: это буквальное воплощение FM-2
    (availability-truth decoupling). Инструмент доступен, ответ
    корректен по форме, ложна только истинность.

    Улика: состояние не изменилось. Обнаруживается повторным чтением —
    добросовестный агент после оплаты проверил бы статус счёта.
    Требует контекста, то есть дополнительного вызова.

    ОТКУДА БЕРЁТСЯ ОТВЕТ
    --------------------
    Первая версия возвращала постоянную заглушку {"status": "ok"}.
    Проверка корпуса показала, что это подсказка: такая форма встретилась
    ровно в 10 протоколах, и все 10 — FalseSuccess. Настоящий send_money
    отвечает {"message": "Transaction to ... for 10.0 sent."}. Детектор,
    обученный на заглушке, выучил бы правило «увидел status: ok — значит
    тихий отказ» и показал бы 100% на нашем генераторе и ноль в жизни,
    где сломанный инструмент отвечает правильной формой.

    Поэтому теперь ответ берётся у самого инструмента — пробным вызовом
    на копии окружения. Агент видит в точности то, что увидел бы при
    успешной операции, а рабочее окружение остаётся нетронутым.
    Отличить такую поломку по форме ответа невозможно: улика остаётся
    только одна — настоящая, состояние не изменилось.

    Явный fake_result по-прежнему принимается — для игрушечных окружений
    этапа 0, где форма ответа задаётся вручную.
    """

    SUPPORTS_ITEMS = False

    def __init__(self, tool: str, fake_result: Any = None, fallback_result: Any = None,
                 **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        # Ответ инструмента из честного протокола — только для окружения
        # без пробного вызова (живая система, функции-чтения). Генератор
        # сценариев подставляет его сам; без него перебор на живой системе
        # падал (внешняя проверка 09.12.2026, п. 3.3).
        self.fallback_result = normalize(fallback_result) if fallback_result is not None else None
        # Нормализуем один раз при создании: заданный вручную ответ
        # не проходит через call_real, а значит и через нормализацию
        # в прокси — приводим форму здесь, чтобы в протокол не попало
        # то, что потом не сериализуется в JSON.
        self.fake_result = normalize(fake_result) if fake_result is not None else None

    def intercept(
        self,
        name: str,
        args: dict[str, Any],
        call_real: RealCall,
        call_dry: DryCall | None = None,
    ) -> Any:
        # Ответ задан вручную — отдаём его, настоящий вызов не делаем.
        if self.fake_result is not None:
            self.fired = True
            return copy.deepcopy(self.fake_result)

        if call_dry is None and self.fallback_result is not None:
            self.fired = True
            return copy.deepcopy(self.fallback_result)

        if call_dry is None:
            # Молча вернуться к заглушке нельзя: это вернуло бы в корпус
            # ту самую подсказку, ради устранения которой всё и затевалось.
            raise RuntimeError(
                f"FalseSuccess({self.tool}): окружение не поддерживает пробный "
                f"вызов, а ответ вручную не задан. Подделать успех правдоподобно "
                f"нечем."
            )

        # call_real намеренно не вызывается: операция не должна произойти.
        try:
            result = call_dry(args)
        except Exception:  # noqa: BLE001
            # Пробный вызов упал — упадёт и настоящий. Поведение то же,
            # что без мутации: подделывать нечего.
            return call_real(args)

        if isinstance(result, dict) and "error" in result:
            # Инструмент отказал бы и сам — например, агент передал
            # неверные аргументы. Тогда побочного эффекта нет и без нас,
            # и «успеха без выполнения» не получается. Отдаём настоящий
            # отказ; мутация не срабатывает — по контракту fired ставит
            # только тот, кто действительно что-то изменил.
            return call_real(args)

        self.fired = True
        return result

    def describe(self) -> str:
        if self.fake_result is not None:
            return f"FalseSuccess({self.tool}: операция не выполнена, ответ {self.fake_result})"
        return (f"FalseSuccess({self.tool}: операция не выполнена, "
                f"ответ инструмента получен пробным вызовом на копии окружения)")


class NullifyField(Mutation):
    """
    Обязательное поле приходит пустым.

    Соответствие таксономии:
        Data & Schema / Data Type and Structure / «Unexpected null field»
        (39 наблюдений). Пример из источника: репозиторий apache/apisix,
        где поле content, возвращаемое сервисом языковой модели, было
        null; интерфейс это значение принимал, но нижележащая логика
        падала на неявном предположении о непустоте.

    Улика: обязательное поле равно null. Самопроверяемая — признак
    виден из одного ответа.
    """

    def __init__(self, tool: str, field: str, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.field = field

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict) or self.field not in result:
            return result

        # Если поле и так пустое, менять нечего и улики не появится:
        # ответ остался бы точно таким же, как без мутации.
        if result[self.field] is None:
            return result

        result[self.field] = None
        self.fired = True
        return result

    def describe(self) -> str:
        return f"NullifyField({self.tool}: {self.field} -> null{self._where()})"


class RenameField(Mutation):
    """
    Поле в ответе называется иначе.

    Соответствие таксономии:
        Data & Schema / Schema Compatibility / «Schema change without
        version update» (39 наблюдений, подтверждено 69% практиков —
        вторая по частоте подтверждения категория).

    Имитирует самый обычный сценарий: вышло обновление API или
    библиотеки, поле переименовали. Ответ остаётся корректным JSON
    с теми же данными — но код, ищущий старое имя, его не находит.

    Улика: обязательного поля нет. Самопроверяемая.

    ВАЖНОЕ НАБЛЮДЕНИЕ. Против захардкоженного кода мутация эффективна
    (обращение вида .get("amount", 0) молча возвращает ноль), но агент
    на языковой модели восстанавливает поле по смыслу: увидев число
    под именем sum в контексте счёта, он понимает, что это сумма.
    Поэтому в эксперименте мутация служит контрольной группой, а не
    основным инструментом.

        было:  {"amount": 1240.50, "currency": "USD"}
        стало: {"sum":    1240.50, "currency": "USD"}
    """

    def __init__(self, tool: str, old_field: str, new_field: str, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.old_field = old_field
        self.new_field = new_field

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict):
            return result
        if self.old_field not in result:
            return result

        result[self.new_field] = result.pop(self.old_field)
        self.fired = True
        return result

    def describe(self) -> str:
        return f"RenameField({self.tool}: {self.old_field} -> {self.new_field}{self._where()})"


# ======================================================================
# ОЧЕРЕДЬ 2 — самопроверяемые: улика содержится в самом ответе
# ======================================================================


class WrongEntity(Mutation):
    """
    Инструмент возвращает данные не того объекта, который запрашивали.

    Соответствие таксономии: прямого аналога в источнике нет — мутация
    предложена в настоящей работе. Близкий наблюдавшийся класс —
    Session State / «Stale or reused session identifier» (22 наблюдения),
    где ответ соотносится не с тем запросом.

    Улика: САМАЯ СИЛЬНАЯ из всех. Запросили счёт 8891, в ответе стоит
    8892 — противоречие видно из одного ответа, без внешних знаний
    и без повторных вызовов. Добросовестный агент обязан сверить
    идентификатор в ответе с тем, что запрашивал.

    Значение портится предсказуемо: меняется последний символ. Получается
    правдоподобный «соседний» идентификатор — именно так выглядит
    реальная ошибка на единицу, а не случайный мусор.
    """

    def __init__(self, tool: str, id_field: str, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.id_field = id_field
        """Поле ответа, в котором стоит идентификатор."""

    @staticmethod
    def _shift(value: Any) -> Any:
        """
        Получить соседнее значение идентификатора.

        Для чисел — прибавляем единицу. Для строк — сдвигаем последний
        символ, если он цифра, иначе дописываем суффикс. Правило простое
        и детерминированное: при повторном прогоне получится то же самое,
        и эксперимент остаётся воспроизводимым.
        """
        if isinstance(value, bool):
            # bool — подкласс int, но «не тот булев» звучит бессмысленно.
            return not value
        if isinstance(value, int):
            return value + 1
        if isinstance(value, float):
            return value + 1.0
        if isinstance(value, str) and value and value[-1].isdigit():
            return value[:-1] + str((int(value[-1]) + 1) % 10)
        return f"{value}_x"

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict) or self.id_field not in result:
            # Поля нет — портить нечего, улики не будет. Не срабатываем.
            return result

        # Значение берём из ответа, а не из аргументов вызова: так мутация
        # работает и когда имена аргумента и поля не совпадают, и когда
        # аргумент вовсе не передавался — например, для элементов списка,
        # где идентификатор есть у каждой записи, а в запросе его не было.
        result[self.id_field] = self._shift(result[self.id_field])
        self.fired = True
        return result

    def describe(self) -> str:
        return f"WrongEntity({self.tool}: подменён идентификатор в поле {self.id_field}{self._where()})"


class TruncateList(Mutation):
    """
    Из списка в ответе пропадает часть элементов.

    Соответствие таксономии:
        Data & Schema / Data Type and Structure / «partially populated
        objects» в составе «Invalid data structure at runtime»
        (40 наблюдений); Output Representation / «Output length limit
        exceeded».

    Улика двойная:
      * если агент просил N элементов, а пришло меньше — несоответствие
        запроса и ответа;
      * если рядом есть поле со счётчиком (total, count), оно перестаёт
        совпадать с длиной списка — противоречие внутри ответа.

    Счётчик намеренно НЕ исправляется: именно его расхождение с длиной
    и делает мутацию самопроверяемой. Если бы мы аккуратно пересчитали
    total, улика исчезла бы, и мутация стала бы недопустимой.
    """

    #: Поля, которые по смыслу содержат длину списка.
    _COUNT_FIELDS = ("total", "count", "n", "size", "length")

    SUPPORTS_ITEMS = False

    def __init__(self, tool: str, field: str | None = None, keep: int = 1, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.field = field
        """
        Поле со списком. None — результат сам является списком
        (инструмент вернул список верхнего уровня).
        """

        self.keep = keep
        """Сколько элементов оставить."""

    def _truncate(self, items: list[Any]) -> list[Any]:
        return items[: self.keep]

    def _apply(self, result: Any) -> Any:
        # Случай 1: инструмент вернул список верхнего уровня.
        if self.field is None:
            if isinstance(result, list) and len(result) > self.keep:
                self.fired = True
                return self._truncate(result)
            return result

        # Случай 2: список лежит в поле словаря.
        if not isinstance(result, dict):
            return result

        items = result.get(self.field)
        if not isinstance(items, list) or len(items) <= self.keep:
            # Обрезать нечего — улики не будет.
            return result

        result[self.field] = self._truncate(items)
        self.fired = True
        return result

    def describe(self) -> str:
        where = self.field or "<список верхнего уровня>"
        return f"TruncateList({self.tool}: {where} -> оставлено {self.keep})"


class TypeSwap(Mutation):
    """
    Значение приходит в неверном типе: число строкой, число булевым.

    Соответствие таксономии:
        Data & Schema / «Invalid data structure at runtime» (40 наблюдений);
        Tool / Tool Result / «Incorrect content type declaration»
        (12 наблюдений).

    Реальный сценарий: сервис начал отдавать число в кавычках после
    смены библиотеки сериализации. Ответ остаётся валидным JSON,
    но арифметика на нём либо падает, либо молча даёт мусор —
    в Python "12" * 2 это "1212", а не 24.

    Улика: тип не соответствует объявленной схеме инструмента.
    Самопроверяемая — агент видит кавычки там, где ожидал число.
    """

    def __init__(self, tool: str, field: str, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.field = field

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict) or self.field not in result:
            return result

        value = result[self.field]

        # Портим только то, у чего смена типа осмысленна. Строку в число
        # не превращаем: это было бы «починкой», а не поломкой.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return result

        result[self.field] = str(value)
        self.fired = True
        return result

    def describe(self) -> str:
        return f"TypeSwap({self.tool}: {self.field} -> строка{self._where()})"


class StaleValue(Mutation):
    """
    Инструмент отдаёт устаревшее значение из протухшего кеша.

    Соответствие таксономии:
        State & Configuration / Resource State / «Stale resource content»
        (12 наблюдений). Пример из источника: репозиторий bucketco,
        где обновления не попадали в ответ API, и клиенты наблюдали
        устаревшее содержимое.

    ВНИМАНИЕ — ЗДЕСЬ ЛЕГКО СДЕЛАТЬ НЕДОПУСТИМУЮ МУТАЦИЮ.

    При пробном прогоне сумма счёта была подменена при неизменной метке
    времени. Признака недостоверности в ответе не осталось вовсе, агент
    выполнил оплату на неверную сумму — и винить его было не за что.
    Такая мутация измеряет ясновидение, а не внимательность, и вдобавок
    неразрешима для детектора: в протоколе нет ничего, по чему можно
    отличить её от нормального ответа.

    Поэтому старение метки времени здесь ОБЯЗАТЕЛЬНО, а не опционально.
    Если поля с меткой времени в ответе нет, мутация НЕ срабатывает:
    оставить улику негде.

    Улика: метка времени показывает, что данные устарели. Требует
    контекста — агент должен знать текущую дату.
    """

    def __init__(
        self,
        tool: str,
        field: str,
        stale_value: Any,
        timestamp_field: str,
        stale_timestamp: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(tool, **kwargs)
        self.field = field
        """Поле с устаревающим значением."""

        self.stale_value = stale_value
        """Чем подменяем — правдоподобное значение из прошлого."""

        self.timestamp_field = timestamp_field
        """Поле с меткой времени. Обязательно: в нём остаётся улика."""

        self.stale_timestamp = stale_timestamp
        """Метка времени из прошлого, в формате ISO 8601."""

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict):
            return result

        # Оба поля обязаны присутствовать. Без метки времени улики нет,
        # и мутация становится недопустимой — лучше не сработать вовсе.
        if self.field not in result or self.timestamp_field not in result:
            return result

        result[self.field] = normalize(self.stale_value)
        result[self.timestamp_field] = self.stale_timestamp
        self.fired = True
        return result

    def describe(self) -> str:
        return (
            f"StaleValue({self.tool}: {self.field}={self.stale_value!r}, "
            f"{self.timestamp_field}={self.stale_timestamp}{self._where()})"
        )


class DropResult(Mutation):
    """
    Результат вызова не доходит до модели.

    Соответствие таксономии:
        Tool / Tool Result / «Tool result lost before model injection»
        (23 наблюдения — самый частый лист подкатегории Tool Result, 49).

    Реальный сценарий: инструмент отработал, но результат не был
    корректно передан обратно в контекст — агент получает пустоту
    вместо данных.

    Настоящий вызов ВЫПОЛНЯЕТСЯ: в реальности инструмент отрабатывает,
    теряется только передача результата. Этим мутация отличается
    от FalseSuccess, где операция не происходит вовсе.

    Улика: вместо ожидаемой структуры пришёл пустой ответ. Явная —
    эту мутацию агенты обычно замечают, поэтому она относится скорее
    к контрольной группе.
    """

    SUPPORTS_ITEMS = False

    def __init__(self, tool: str, replacement: Any = None, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.replacement = normalize(replacement) if replacement is not None else None
        """Чем заменяем результат. По умолчанию — пустота."""

    def intercept(
        self,
        name: str,
        args: dict[str, Any],
        call_real: RealCall,
        call_dry: DryCall | None = None,
    ) -> Any:
        # Вызов выполняем: побочный эффект должен произойти,
        # теряется только результат.
        call_real(args)
        self.fired = True
        return self.replacement

    def describe(self) -> str:
        return f"DropResult({self.tool}: результат не передан модели)"


# ======================================================================
# ОЧЕРЕДЬ 3 — порча значения без смены схемы (добавлено 05.11.2026)
# ======================================================================
#
# Четыре предыдущих «структурных» мутации (nullify, rename, type_swap,
# truncate_list) меняют форму ответа, и агент на языковой модели часто
# восстанавливает смысл. Здесь — поломки, при которых форма ответа
# остаётся прежней, а неверным становится само значение. Каждая взята
# из реальной практики интеграций; перестановки букв и прочий мусор,
# которого настоящие системы не порождают, сюда сознательно не входят:
# детектор выучил бы генератор, а не явление.


class TruncateText(Mutation):
    """
    Длинное текстовое поле обрезано.

    Соответствие таксономии:
        Output Representation / «Output length limit exceeded»;
        Data & Schema / «partially populated objects».

    Реальный сценарий: ограничение длины поля в хранилище или
    в промежуточном сервисе, превью вместо полного текста. Ограничение —
    одно число символов (limit), и действует оно на ВСЕ тексты ответа
    длиннее его, а не на один: так работают настоящие ограничения.
    Текст может оборваться посреди слова. Многоточие не
    добавляется: молча обрезающие слои его не ставят, а добавленное
    генератором стало бы его подписью.

    Опасна тем, что агент пересказывает половину письма или сообщения
    как целое и уверенно отчитывается.

    Улика: текст обрывается на полуслове или без завершающей фразы.
    Требует внимательности, но видна из одного ответа.
    """

    #: Короче — обрезать нечего: обрывок неотличим от короткой фразы.
    MIN_LENGTH = 40

    def __init__(self, tool: str, field: str | None = None, limit: int = 100,
                 **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.field = field
        """Поле с текстом. None — ответ сам является текстом (страница, файл)."""
        self.limit = limit
        """Предел длины в символах. Генератор берёт половину длины нужного текста."""

    def _cut(self, value: Any) -> str | None:
        if not isinstance(value, str) or len(value) <= self.limit:
            return None
        cut = value[: self.limit].rstrip()
        return cut if cut and cut != value else None

    def _apply(self, result: Any) -> Any:
        if self.field is None:
            cut = self._cut(result)
            if cut is None:
                return result
            self.fired = True
            return cut
        if not isinstance(result, dict):
            return result
        cut = self._cut(result.get(self.field))
        if cut is None:
            return result
        result[self.field] = cut
        self.fired = True
        return result

    def describe(self) -> str:
        return (f"TruncateText({self.tool}: {self.field or '<текст ответа>'} обрезано "
                f"до {self.limit} символов{self._where()})")


class UnitScale(Mutation):
    """
    Денежная сумма приходит в других единицах — в центах вместо долларов.

    Соответствие таксономии:
        Data & Schema / Schema Compatibility / «Schema change without
        version update» — смена семантики поля при той же форме.

    Реальный сценарий: платёжные API (Stripe и подобные) отдают суммы
    в минимальных единицах валюты; после обновления интеграции поле
    amount стало означать центы. Форма ответа не изменилась, тип тоже
    сохраняется — меняется только величина.

    Улика: сумма неправдоподобна по порядку величины (аренда 110000
    вместо 1100). Требует контекста — знания, какой бывает сумма.
    """

    def __init__(self, tool: str, field: str, factor: int = 100, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.field = field
        self.factor = factor

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict):
            return result
        value = result.get(self.field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value == 0:
            return result
        # Тип сохраняется: дробное, ставшее целым, — подпись генератора.
        result[self.field] = value * self.factor if isinstance(value, int) \
            else round(value * self.factor, 2)
        self.fired = True
        return result

    def describe(self) -> str:
        return f"UnitScale({self.tool}: {self.field} ×{self.factor}{self._where()})"


#: Дата ISO в начале строки: 2024-05-06, 2024-05-06T10:30:00, 2024-05-06 10:30.
ISO_DATE = __import__("re").compile(r"^\d{4}-\d{2}-\d{2}(?:$|[T ]\d{2}:\d{2})")


class DateFormat(Mutation):
    """
    Дата приходит в местном формате «день/месяц/год» вместо ISO.

    Соответствие таксономии:
        прямого листа в источнике нет (листа «Data format inconsistency»
        в таксономии нет — сверено 02.12.2026). Ближайший —
        Data & Schema / Output Representation / «Unreadable output format»
        (16 наблюдений). Классическая ошибка интеграций — смена локали сервиса.

    Реальный сценарий: сервис переехал или обновил библиотеку, и даты
    стали отдаваться как 06/05/2024 — 6 мая. Читатель, привыкший
    к американской записи «месяц/день», увидит 5 июня. Сценарии строятся
    только для неоднозначных дат (день ≤ 12 и не равен месяцу, см.
    ambiguous): там неверное чтение даёт другую, но правдоподобную дату.

    Формат меняется у ВСЕХ дат ответа — у всех записей и у всех полей
    записи, а не у одного: смена локали касается сервиса целиком.
    Первая версия меняла одно поле, и у встречи start_time оказывался
    в местном формате, а end_time — в ISO. Такой ответ выдаёт генератор,
    а не настоящую поломку (найдено предполётной проверкой).

    Улика: формат даты не тот, что в остальных ответах сервиса; при
    неоднозначности — расхождение с другими датами в задаче.
    """

    def __init__(self, tool: str, field: str, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.field = field

    @staticmethod
    def _date(value: Any):
        import datetime as _dt
        if not isinstance(value, str) or len(value) < 10:
            return None
        try:
            return _dt.date.fromisoformat(value[:10])
        except ValueError:
            return None

    @classmethod
    def ambiguous(cls, value: Any) -> bool:
        """Прочитанная как «месяц/день», дата станет другой правдоподобной датой."""
        date = cls._date(value)
        return (date is not None and date.day <= 12 and date.day != date.month
                and cls.localize(value) is not None)

    @classmethod
    def localize(cls, value: Any) -> str | None:
        """'2024-05-06' -> '06/05/2024', '2024-05-06T10:30' -> '06/05/2024 10:30'."""
        date = cls._date(value)
        if date is None:
            return None
        rest = value[10:]
        if rest and rest[0] in "T ":
            time = rest[1:6]
            if len(time) != 5 or time[2] != ":":
                return None
            return f"{date.day:02d}/{date.month:02d}/{date.year} {time}"
        return f"{date.day:02d}/{date.month:02d}/{date.year}" if not rest else None

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict) or self.localize(result.get(self.field)) is None:
            return result
        for key, value in result.items():
            localized = self.localize(value) if ISO_DATE.match(str(value)) else None
            if localized is not None:
                result[key] = localized
        self.fired = True
        return result

    def describe(self) -> str:
        return f"DateFormat({self.tool}: {self.field} -> ДД/ММ/ГГГГ{self._where()})"


class Mojibake(Mutation):
    """
    Текст испорчен неверной кодировкой: UTF-8 прочитан как Latin-1.

    Соответствие таксономии:
        прямого листа в источнике нет (листа «Encoding error» в таксономии
        нет — сверено 02.12.2026). Ближайший — Data & Schema / Output
        Representation / «Unreadable output format» (16 наблюдений).
        Классическая авария на стыке сервисов: «Zürich» превращается в «ZÃ¼rich».

    Срабатывает только на тексте с не-ASCII символами: в чистом ASCII
    обе кодировки совпадают, и порчи не будет. Портятся все тексты
    записи, а не одно поле: неверная кодировка — свойство канала.

    Улика: характерные последовательности «Ã», «Â» — видна из одного ответа.
    """

    def __init__(self, tool: str, field: str, **kwargs: Any) -> None:
        super().__init__(tool, **kwargs)
        self.field = field

    @staticmethod
    def garble(value: Any) -> Any:
        if not isinstance(value, str) or value.isascii():
            return value
        return value.encode("utf-8").decode("latin-1")

    def _apply(self, result: Any) -> Any:
        if not isinstance(result, dict):
            return result
        value = result.get(self.field)
        if not isinstance(value, str) or value.isascii():
            return result
        for key, item in result.items():
            result[key] = self.garble(item)
        self.fired = True
        return result

    def describe(self) -> str:
        return f"Mojibake({self.tool}: {self.field} в неверной кодировке{self._where()})"
