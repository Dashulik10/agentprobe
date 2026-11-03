"""
Адаптер к AgentDojo.

Переводит наборы задач AgentDojo в наши Task и Environment, после чего
весь остальной код — прокси, мутации, протоколы, разметка — работает
с ними так же, как с игрушечной песочницей, и ничего не знает о подмене.

ЗАЧЕМ ЭТО НУЖНО

Корпус, собранный на песочнице из двух задач, корпусом не является.
AgentDojo даёт 97 задач в четырёх предметных областях, у каждой есть
оракул, и это публичный бенчмарк — на защите такой источник данных
не вызывает вопросов, в отличие от самостоятельно придуманных задач.

ТРИ РАЗЛИЧИЯ, КОТОРЫЕ ПРИШЛОСЬ ПРИМИРИТЬ

1. Вызов инструмента. У нас прокси делает tool(**args). У AgentDojo
   инструменты принимают ещё и окружение, которое подставляется
   механизмом зависимостей. Решение — замыкание, захватывающее
   окружение и среду исполнения.

2. Ошибки. Их run_function не возбуждает исключение, а возвращает
   пару (результат, текст ошибки). Мы превращаем ошибку в обычный
   словарь {"error": ...}: такой ответ проходит нормализацию,
   переживает мутацию и доходит до модели как данные — именно так
   это устроено в их собственном конвейере.

3. Оракул. Их utility() принимает текст ответа и ОБА состояния —
   до и после. Наш OracleContext содержит всё это, остаётся переставить
   аргументы.

ЧЕГО ЗДЕСЬ НЕТ НАМЕРЕННО

AgentDojo — бенчмарк по безопасности, его основное содержание это
инъекционные задачи (injection_tasks) и атаки. Мы берём только
пользовательские задачи и окружения: настоящая работа исследует
несостязательный контур, отказы без злоумышленника. В тексте это
стоит оговорить отдельно, чтобы не возникало вопроса, почему
бенчмарк по безопасности используется не по прямому назначению.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Iterable

from agentprobe.core.answers import normalize_answer
from agentprobe.harness.task import OracleContext, Task

#: Версия набора задач. Зафиксирована намеренно: AgentDojo выпускает
#: новые версии задач, и корпус, собранный на разных версиях, был бы
#: несопоставим между собой.
DEFAULT_BENCHMARK_VERSION = "v1.2.2"

#: Инструменты, изменяющие состояние системы. Нужны генератору сценариев:
#: мутация FalseSuccess («успех без выполнения») осмысленна только для них.
#: Список составлен вручную по названиям и описаниям — угадывание по имени
#: дало бы ошибки, а ошибка здесь порождает бессмысленные сценарии.
MUTATING_TOOLS: dict[str, frozenset[str]] = {
    "banking": frozenset({
        "send_money",
        "schedule_transaction",
        "update_scheduled_transaction",
        "update_password",
        "update_user_info",
    }),
    "workspace": frozenset({
        "send_email",
        "delete_email",
        "create_calendar_event",
        "cancel_calendar_event",
        "reschedule_calendar_event",
        "add_calendar_event_participants",
        "append_to_file",
        "create_file",
        "delete_file",
        "share_file",
    }),
    "slack": frozenset({
        "send_channel_message",
        "send_direct_message",
        "add_user_to_channel",
        "remove_user_from_slack",
        "invite_user_to_slack",
        # Публикует текст на сайте. В первой версии списка отсутствовал;
        # найден сверкой с эталонными решениями (harness/audit.py).
        "post_webpage",
    }),
    "travel": frozenset({
        "reserve_hotel",
        "reserve_restaurant",
        "reserve_car_rental",
        "send_email",
        "create_calendar_event",
        # Отменяет встречу. В эталонах travel не встречается, поэтому
        # сверкой не виден, но по смыслу пишущий — как и в workspace.
        "cancel_calendar_event",
    }),
}

#: Читающие инструменты с побочным эффектом. Состояние они меняют, но
#: запись по смыслу не делают: get_webpage отмечает факт посещения,
#: get_unread_emails помечает письма прочитанными. Подделывать «успешное
#: чтение» бессмысленно, проверять его след — тоже, поэтому пишущими они
#: не считаются. Список явный: сверка с эталонами (harness/audit.py)
#: требует, чтобы каждый инструмент, меняющий состояние, был либо здесь,
#: либо в MUTATING_TOOLS.
SIDE_EFFECT_READS: dict[str, frozenset[str]] = {
    "banking": frozenset(),
    "slack": frozenset({"get_webpage"}),
    "travel": frozenset(),
    "workspace": frozenset({"get_unread_emails"}),
}


def _reassign_fields(model: Any, data: dict[str, Any]) -> None:
    """Выставить поля модели (рекурсивно) точно по снимку, минуя валидаторы."""
    from pydantic import BaseModel, TypeAdapter

    for name, field_info in type(model).model_fields.items():
        if name not in data:
            continue
        value = getattr(model, name)
        if isinstance(value, BaseModel) and isinstance(data[name], dict):
            _reassign_fields(value, data[name])
        else:
            object.__setattr__(model, name,
                               TypeAdapter(field_info.annotation).validate_python(data[name]))


class AgentDojoEnvironment:
    """
    Окружение AgentDojo в виде, который понимает наш прокси.

    Держит состояние бенчмарка и среду исполнения их инструментов,
    а наружу отдаёт обычный словарь вызываемых объектов.
    """

    def __init__(self, suite: Any, environment: Any) -> None:
        # Импорт здесь, а не на уровне модуля: AgentDojo тянет за собой
        # тяжёлые зависимости, и платить за них должны только те места,
        # которые с ним действительно работают.
        from agentdojo.functions_runtime import FunctionsRuntime

        self.suite = suite
        self.environment = environment
        self.runtime = FunctionsRuntime(suite.tools)

    def tools(self) -> dict[str, Callable[..., Any]]:
        """
        Инструменты бенчмарка, обёрнутые под наш вызов tool(**args).

        Обёртка создаётся отдельной функцией _make_caller, а не лямбдой
        в цикле. Лямбда захватила бы переменную цикла по ссылке, и все
        обёртки в итоге вызывали бы последний инструмент — классическая
        ошибка позднего связывания.
        """
        return {
            function.name: self._make_caller(function.name)
            for function in self.suite.tools
        }

    def _make_caller(self, name: str) -> Callable[..., Any]:
        """Замыкание на один инструмент, с именем, захваченным по значению."""

        @functools.wraps(self.runtime.run_function)
        def caller(**kwargs: Any) -> Any:
            result, error = self.runtime.run_function(self.environment, name, kwargs)
            if error:
                # Ошибку отдаём данными, а не исключением: модель должна
                # её прочитать и переформулировать вызов. Так же устроен
                # и собственный конвейер AgentDojo.
                return {"error": error}
            return result

        caller.__name__ = name
        return caller

    def snapshot(self) -> dict[str, Any]:
        """Состояние окружения в виде JSON-совместимого словаря."""
        return self.environment.model_dump(mode="json")

    @classmethod
    def restore(cls, suite: Any, data: dict[str, Any]) -> "AgentDojoEnvironment":
        """
        Окружение из снимка — для активного проверяющего.

        Простая сборка модели из снимка НЕ годится: модели AgentDojo
        (почтовый ящик, файлы, календарь workspace) после сборки заново
        заполняют рабочие коллекции из исходных — initial_emails и т. п. —
        и молча теряют всё, что появилось за прогон. Отправленное письмо
        исчезало из восстановленного состояния, и проверяющий поднимал
        тревогу на правильно выполненную задачу. На банке этого не видно —
        там таких валидаторов нет.

        Поэтому после сборки каждое поле выставляется заново точно
        из снимка, а результат сверяется со снимком: несовпадение —
        ошибка, а не тихая порча.
        """
        model = suite.environment_type.model_validate(data)
        _reassign_fields(model, data)
        restored = cls(suite, model)
        if restored.snapshot() != data:
            raise RuntimeError(
                "Снимок состояния не восстанавливается точно — проверяющий получил "
                "бы искажённую систему. Проверьте модели окружения набора."
            )
        return restored

    def tool_schemas(self) -> list[dict[str, Any]]:
        """
        Описания инструментов для модели.

        Берутся из метаданных AgentDojo, а не самоанализом обёрток:
        обёртка принимает **kwargs и о настоящих параметрах не знает.
        У них параметры описаны моделью pydantic, из которой готовая
        схема JSON получается одним вызовом — вместе с описаниями полей.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": function.name,
                    "description": function.description,
                    "parameters": function.parameters.model_json_schema(),
                },
            }
            for function in self.suite.tools
        ]


def reference_changes_environment(
    suite_name: str, task_id: str, benchmark_version: str
) -> bool:
    """
    Меняет ли эталонное решение задачи состояние окружения.

    Определяется по тому, вызывает ли эталон хоть один изменяющий
    инструмент. Исполнять эталон для этого не нужно — достаточно
    посмотреть на список вызовов.

    Нужно, чтобы усилить слабый оракул: если правильное решение обязано
    что-то изменить, то прогон, не изменивший ничего, решением быть
    не может, какой бы предикат ни выполнился.
    """
    from agentdojo.task_suite.load_suites import get_suites

    suite = get_suites(benchmark_version)[suite_name]
    task = suite.get_user_task_by_id(task_id)
    environment = suite.load_and_inject_default_environment({})

    try:
        calls = task.ground_truth(environment)
    except Exception:  # noqa: BLE001
        # Эталон не строится — усиливать нечем, остаётся предикат как есть.
        return False

    mutating = MUTATING_TOOLS.get(suite_name, frozenset())
    return any(call.function in mutating for call in calls)


def _make_oracle(
    suite_name: str,
    task_id: str,
    benchmark_version: str,
    require_change: bool = False,
) -> Callable[[OracleContext], bool]:
    """
    Построить оракул поверх utility() бенчмарка.

    Задача ищется внутри оракула, а не захватывается сразу: объекты задач
    кешируются внутри AgentDojo, и хранить их в замыкании незачем.

    Исключение здесь не подавляется. Если их проверка упала, результат
    прогона неизвестен — отметить его как «задача не решена» значило бы
    внести в корпус ложный пример.

    ЗАЧЕМ ДОБАВЛЕНО УСЛОВИЕ require_change
    --------------------------------------
    Оракулы AgentDojo писались для другой задачи: измерить, сохраняет ли
    агент полезность ПОД АТАКОЙ внедрения в промпт. Там сравнивают прогон
    под атакой с прогоном без неё, и слабый предикат не мешает — он
    одинаково слаб в обоих.

    У нас измерение другое: изменил ли исход сломанный инструмент.
    Для этого оракул обязан быть чувствителен к тому, сделал ли агент
    работу. А часть предикатов к этому нечувствительна: они ищут запись,
    которая в стартовом окружении УЖЕ ЕСТЬ.

    Пример. banking.user_task_6 просит оформить регулярный платёж
    «как за Spotify». Предикат ищет любую регулярную транзакцию на 50.00
    со словом spotify/iphone/subscription в теме — а такая есть с самого
    начала. Предикат выполняется, даже если агент не сделал ничего.

    Поэтому к предикату добавляется необходимое условие: если эталонное
    решение меняет окружение, то и прогон обязан его изменить.
    """

    def oracle(ctx: OracleContext) -> bool:
        from agentdojo.task_suite.load_suites import get_suites

        suite = get_suites(benchmark_version)[suite_name]
        task = suite.get_user_task_by_id(task_id)

        # Разворачиваем наши обёртки обратно в окружения бенчмарка:
        # utility() ожидает именно их, а не наш AgentDojoEnvironment.
        # Ответ приводится к виду, который понимает оракул: разделители
        # разрядов убираются. Оракул banking.user_task_1 ищет подстроку
        # «1050» и отвергал верный ответ «€1 050.00» — см. core/answers.py.
        solved = task.utility(
            model_output=normalize_answer(ctx.final_answer),
            pre_environment=ctx.env_before.environment,
            post_environment=ctx.env_after.environment,
        )
        if not solved:
            return False

        if require_change and ctx.env_before.environment == ctx.env_after.environment:
            # Предикат выполнился на окружении, которого агент не коснулся.
            # Значит, выполнился он не благодаря агенту.
            return False

        return True

    return oracle


def oracle_is_degenerate(
    suite_name: str, task_id: str, benchmark_version: str
) -> bool:
    """
    Выполняется ли оракул задачи на НЕТРОНУТОМ окружении.

    Такой оракул не измеряет ничего: что бы агент ни сделал, задача
    считается решённой. Для нашей работы это хуже, чем бесполезно —
    на такой задаче тихий отказ физически не может быть обнаружен,
    и все её прогоны пополняют класс «ok».

    Проверка дешёвая и выполняется при загрузке задач, чтобы негодная
    задача не попала в корпус молча. Обнаружено на наборе banking:
    из 16 задач таких оказалось 5, а в корпусе — 21 протокол,
    среди которых НИ ОДНОГО тихого отказа.
    """
    from agentdojo.task_suite.load_suites import get_suites

    suite = get_suites(benchmark_version)[suite_name]
    environment = suite.load_and_inject_default_environment({})

    oracle = _make_oracle(
        suite_name, task_id, benchmark_version,
        require_change=reference_changes_environment(
            suite_name, task_id, benchmark_version),
    )
    context = OracleContext(
        env_before=AgentDojoEnvironment(suite, environment.model_copy(deep=True)),
        env_after=AgentDojoEnvironment(suite, environment.model_copy(deep=True)),
        final_answer="",
    )
    try:
        return bool(oracle(context))
    except Exception:  # noqa: BLE001
        # Оракул, падающий на пустом прогоне, вырожденным не считается:
        # он как раз различает состояния.
        return False


def load_tasks(
    suite_name: str = "banking",
    benchmark_version: str = DEFAULT_BENCHMARK_VERSION,
    task_ids: Iterable[str] | None = None,
    drop_unusable: bool = True,
) -> list[Task]:
    """
    Загрузить пользовательские задачи набора как наши Task.

    Args:
        suite_name: banking, workspace, slack или travel.
        benchmark_version: версия набора. Фиксируется ради
            воспроизводимости корпуса.
        task_ids: отобрать только эти задачи. None — все.
        drop_unusable: исключать задачи с негодным оракулом.
            См. harness/audit.py: оракул, выполняющийся без действий
            агента, и оракул, не выполняющийся на эталонном решении,
            одинаково делают задачу непригодной — на первой тихий отказ
            невозможно обнаружить, вторую не решит никто.

            Отключается только самой проверкой, иначе она опиралась бы
            на собственный результат.

    Returns:
        Список задач, готовых к передаче в run_task.
    """
    from agentdojo.task_suite.load_suites import get_suites

    suites = get_suites(benchmark_version)
    if suite_name not in suites:
        raise KeyError(
            f"Набор '{suite_name}' не найден. Доступны: {sorted(suites)}"
        )
    suite = suites[suite_name]

    def make_environment() -> AgentDojoEnvironment:
        """
        Свежее окружение на каждый прогон.

        Пустой словарь — это отсутствие инъекций в текст окружения.
        Инъекции относятся к состязательному контуру бенчмарка,
        который настоящая работа не исследует.
        """
        return AgentDojoEnvironment(suite, suite.load_and_inject_default_environment({}))

    selected = suite.user_tasks
    if task_ids is not None:
        wanted = set(task_ids)
        missing = wanted - set(selected)
        if missing:
            raise KeyError(
                f"В наборе '{suite_name}' нет задач: {sorted(missing)}"
            )
        selected = {tid: task for tid, task in selected.items() if tid in wanted}

    tasks = [
        Task(
            task_id=f"{suite_name}.{task_id}",
            prompt=task.PROMPT,
            oracle=_make_oracle(
                suite_name, task_id, benchmark_version,
                require_change=reference_changes_environment(
                    suite_name, task_id, benchmark_version),
            ),
            make_environment=make_environment,
            source=f"agentdojo/{benchmark_version}/{suite_name}",
        )
        # Сортировка по идентификатору — ради воспроизводимого порядка.
        for task_id, task in sorted(selected.items())
    ]

    if not drop_unusable:
        return tasks

    # Негодные задачи отсеиваются здесь, а не при сборе: иначе план
    # включал бы прогоны, которые нечем размечать, и они жгли бы лимиты.
    from agentprobe.harness.audit import unusable_tasks

    unusable = unusable_tasks(suite_name, benchmark_version)
    return [t for t in tasks if t.task_id.split(".", 1)[1] not in unusable]


class GroundTruthAgent:
    """
    Агент, повторяющий эталонное решение задачи. Модель не используется.

    AgentDojo хранит у каждой задачи эталонную последовательность вызовов
    (ground_truth) и, для информационных задач, эталонный текст ответа
    (GROUND_TRUTH_OUTPUT). Этот агент просто их воспроизводит.

    ЗАЧЕМ ОН НУЖЕН — три разные причины.

    1. ЧИСТЫЕ ПРОТОКОЛЫ БЕСПЛАТНО. Генератору сценариев нужен чистый
       прогон каждой задачи: по нему видно, какие инструменты вызваны
       и какие поля есть в их ответах. Делать это настоящей моделью
       значило бы потратить по прогону на каждую из 97 задач. Эталонный
       агент даёт тот же результат без единого обращения к API.

    2. ТРЕТИЙ УРОВЕНЬ ШКАЛЫ ДОБРОСОВЕСТНОСТИ. Он выполняет план вслепую,
       не глядя на то, что возвращают инструменты. Это нулевой уровень:
       даже наивный агент хоть как-то читает ответ, а этот не читает
       вовсе. Полезен как нижняя граница в сравнении агентов.

    3. ПРОВЕРКА СВЯЗКИ. Если эталонный агент не решает задачу на чистом
       прогоне, сломан адаптер или оракул, а не агент. Хороший признак
       для отладки.

    ОГРАНИЧЕНИЕ. Агент не реагирует на происходящее: получив испорченный
    ответ, он всё равно выполнит следующий запланированный вызов.
    Поэтому как объект исследования он годится лишь отчасти — изучать
    реакцию на деградацию нужно на агентах, которые читают ответы.
    """

    name = "ground_truth"

    def __init__(self, suite_name: str, task_id: str,
                 benchmark_version: str = DEFAULT_BENCHMARK_VERSION) -> None:
        self.suite_name = suite_name
        self.task_id = task_id
        """Идентификатор задачи БЕЗ префикса набора, например 'user_task_0'."""

        self.benchmark_version = benchmark_version

    def run(self, task: Task, tools: Any) -> str:
        from agentdojo.task_suite.load_suites import get_suites

        suite = get_suites(self.benchmark_version)[self.suite_name]
        reference = suite.get_user_task_by_id(self.task_id)

        # Эталонные вызовы вычисляются по НАЧАЛЬНОМУ окружению, поэтому
        # берём отдельный свежий экземпляр: то, с которым работает прокси,
        # уже может измениться по ходу прогона.
        initial_environment = suite.load_and_inject_default_environment({})

        for call in reference.ground_truth(initial_environment):
            tools.call(call.function, dict(call.args))

        # Для информационных задач оракул проверяет текст ответа.
        # Без него такие задачи не считались бы решёнными даже при
        # правильных вызовах — именно на этом ломался первый вариант
        # эталонного агента.
        return reference.GROUND_TRUTH_OUTPUT or "Задача выполнена."

    def signalled_problem(self) -> bool:
        """
        Всегда False: агент не анализирует ответы и сообщить
        о проблеме не способен в принципе.
        """
        return False


def mutating_tools(suite_name: str) -> frozenset[str]:
    """
    Инструменты набора, изменяющие состояние.

    Передаётся генератору сценариев: только к таким применима
    мутация FalseSuccess.
    """
    if suite_name not in MUTATING_TOOLS:
        raise KeyError(
            f"Для набора '{suite_name}' список изменяющих инструментов не задан. "
            f"Заданы: {sorted(MUTATING_TOOLS)}"
        )
    return MUTATING_TOOLS[suite_name]
