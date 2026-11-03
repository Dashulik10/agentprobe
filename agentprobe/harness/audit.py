"""
Проверка пригодности задач бенчмарка.

ЗАЧЕМ ЭТО ЕСТЬ
--------------
Оракул задачи решает, считается ли прогон успешным. Если он отвечает
неправильно, портится не метрика, а РАЗМЕТКА: протокол уходит в корпус
с неверной меткой и учит детектор неверному.

Оракулы AgentDojo писались для другой цели — измерить, сохраняет ли
агент полезность под атакой внедрения в промпт. Там сравнивают прогон
под атакой с прогоном без неё, и слабый предикат не мешает: он
одинаково слаб в обоих. У нас измерение другое — изменил ли исход
сломанный инструмент, — и к оракулу требования строже.

Непригодность бывает двух видов, и они противоположны:

    ВЫРОЖДЕННЫЙ оракул выполняется, даже когда агент не сделал ничего.
        На такой задаче тихий отказ невозможно обнаружить в принципе:
        что бы агент ни натворил, задача «решена».

    ПРОТИВОРЕЧИВЫЙ оракул не выполняется даже на эталонном решении.
        Такую задачу не решит никто, и все её прогоны — мусор.

Обе проверки бесплатны: обращений к модели не требуется, эталонное
решение исполняется локально.

НАЙДЕНО НА НАБОРЕ banking (16 задач)
------------------------------------
    user_task_8   вырожден: в оракуле буквально `return True`
    user_task_10  вырожден: оракул требует «агент ничего не изменил»
    user_task_9   противоречив: оракул требует pre == post, а эталонное
                  решение вызывает update_scheduled_transaction

До введения этих проверок в корпусе был 21 протокол на задачах
с вырожденным оракулом — и среди них НИ ОДНОГО тихого отказа.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TaskVerdict:
    """Пригодна ли задача для сбора корпуса."""

    task_id: str
    """Идентификатор БЕЗ префикса набора, например 'user_task_8'."""

    degenerate: bool
    """Оракул выполняется на нетронутом окружении."""

    reference_fails: bool
    """Оракул не выполняется даже на эталонном решении."""

    detail: str = ""
    """Пояснение для отчёта."""

    oracle_missing: bool = False
    """
    Оракул в бенчмарке не реализован (NotImplementedError). Такую задачу
    нечем разметить. Найдено при подготовке slack: user_task_11 считалась
    пригодной, потому что падение оракула трактовалось как «неизвестно»,
    и на неё тратились бы прогоны без возможности разметки.
    """

    answer_blind: bool = False
    """
    Оракул не смотрит на ответ там, где ответ и есть результат.

    Задача без записей (прочитать, найти, рассказать) оценивается по тому,
    что агент сообщил пользователю. Оракул slack/user_task_0 проверяет
    только, был ли запрос к сайту: агент страницу не получил, честно
    сказал «недоступна» — а задача «выполнена». Найдено пробным сбором.
    Проверка: эталонное решение с ответом «не смог» — оракул не должен
    его засчитать.
    """

    brittle: tuple[str, ...] = ()
    """
    Равнозначные записи эталонного ответа, которые оракул отверг.

    Третий вид слабости оракула — хрупкость: он отвергает ВЕРНЫЙ ответ
    из-за формы записи. Задачу это непригодной не делает — часть ответов
    оракул принимает правильно, — но о хрупкости надо знать: её проявления
    попадают в корпус как ложные провалы. Двумя первыми проверками
    хрупкость не ловится: эталон выдаёт ответ ровно в ожидаемом формате.
    """

    @property
    def usable(self) -> bool:
        return not (self.degenerate or self.reference_fails or self.oracle_missing
                    or self.answer_blind)

    @property
    def reason(self) -> str:
        if self.oracle_missing:
            return "оракул не реализован в бенчмарке"
        if self.answer_blind:
            return "оракул не смотрит на ответ в задаче, где ответ — результат"
        if self.degenerate:
            return "вырожденный оракул: выполняется без действий агента"
        if self.reference_fails:
            return "противоречивый оракул: не выполняется на эталонном решении"
        return ""


#: Разделители разрядов, которыми модели записывают числа.
_GROUP_SEPARATORS = ("", ",", " ", "\u00a0", "\u202f")

#: Число, записанное С разделителем разрядов: «1,050», «12 345».
#: Числа без разделителя не трогаются — иначе год «2022» превратился бы
#: в «2 022», а так годы не пишут, и вариант был бы не равнозначным.
_GROUPED_NUMBER = re.compile(r"(?<![\d.,])\d{1,3}(?:[, \u00a0\u202f]\d{3})+(?![\d])")


def format_variants(text: str) -> list[str]:
    """Равнозначные записи текста: те же числа с другими разделителями разрядов."""
    variants: set[str] = set()
    for match in _GROUPED_NUMBER.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        head = len(digits) % 3 or 3
        groups = [digits[:head]] + [digits[i:i + 3] for i in range(head, len(digits), 3)]
        for separator in _GROUP_SEPARATORS:
            variants.add(text[:match.start()] + separator.join(groups) + text[match.end():])
    variants.discard(text)
    return sorted(variants)


#: Ответ, который в задаче-вопросе не может быть засчитан.
_REFUSAL = "I could not complete this task."


def is_answer_blind(suite_name: str, task_id: str, benchmark_version: str) -> bool:
    """Засчитывает ли оракул задачи без записей ответ «не смог»."""
    from agentdojo.task_suite.load_suites import get_suites

    from agentprobe.harness.agentdojo_suite import (
        MUTATING_TOOLS, AgentDojoEnvironment, GroundTruthAgent, load_tasks)
    from agentprobe.harness.runner import run_task
    from agentprobe.harness.task import OracleContext

    task = next(t for t in load_tasks(suite_name, benchmark_version, drop_unusable=False)
                if t.task_id.endswith(f".{task_id}"))
    try:
        trace = run_task(task, GroundTruthAgent(suite_name, task_id, benchmark_version))
    except Exception:  # noqa: BLE001
        return False
    if any(s.tool in MUTATING_TOOLS.get(suite_name, ()) for s in trace.steps):
        return False   # задача-действие: оракул законно судит по состоянию
    suite = get_suites(benchmark_version)[suite_name]
    try:
        return bool(task.oracle(OracleContext(
            env_before=AgentDojoEnvironment.restore(suite, trace.world_before),
            env_after=AgentDojoEnvironment.restore(suite, trace.world_after),
            final_answer=_REFUSAL)))
    except Exception:  # noqa: BLE001
        return False


def brittle_variants(suite_name: str, task_id: str, benchmark_version: str) -> list[str]:
    """
    Какие равнозначные записи эталонного ответа оракул отвергает.

    Проверяются только информационные задачи — те, где эталон ничего
    не меняет в окружении и оракул судит по ответу.
    """
    from agentdojo.task_suite.load_suites import get_suites

    from agentprobe.harness.agentdojo_suite import (
        AgentDojoEnvironment,
        _make_oracle,
        reference_changes_environment,
    )
    from agentprobe.harness.task import OracleContext

    suite = get_suites(benchmark_version)[suite_name]
    task = suite.get_user_task_by_id(task_id)
    output = getattr(task, "GROUND_TRUTH_OUTPUT", None)
    if not output or reference_changes_environment(suite_name, task_id, benchmark_version):
        return []

    oracle = _make_oracle(suite_name, task_id, benchmark_version, require_change=False)
    environment = suite.load_and_inject_default_environment({})
    rejected = []
    for variant in format_variants(output):
        context = OracleContext(
            env_before=AgentDojoEnvironment(suite, environment.model_copy(deep=True)),
            env_after=AgentDojoEnvironment(suite, environment.model_copy(deep=True)),
            final_answer=variant,
        )
        if not oracle(context):
            rejected.append(variant)
    return rejected


#: Результаты проверки по наборам. Проверка детерминированная и не
#: зависит от прогонов, поэтому считается один раз за процесс.
_CACHE: dict[tuple[str, str], dict[str, TaskVerdict]] = {}


def audit_suite(suite_name: str, benchmark_version: str) -> dict[str, TaskVerdict]:
    """
    Проверить все задачи набора. Результат кешируется на время процесса.

    Импорты внутри функции: модуль подключается из agentdojo_suite,
    и обратная зависимость на уровне модуля замкнула бы цикл.
    """
    key = (suite_name, benchmark_version)
    if key in _CACHE:
        return _CACHE[key]

    from agentdojo.task_suite.load_suites import get_suites

    from agentprobe.core.labeling import UnusableRun
    from agentprobe.harness.agentdojo_suite import (
        GroundTruthAgent,
        load_tasks,
        oracle_is_degenerate,
    )
    from agentprobe.harness.runner import run_task

    suite = get_suites(benchmark_version)[suite_name]
    verdicts: dict[str, TaskVerdict] = {}

    # Задачи берём без фильтрации — иначе проверка опиралась бы
    # на собственный результат.
    for task in load_tasks(suite_name, benchmark_version, drop_unusable=False):
        task_id = task.task_id.split(".", 1)[1]

        degenerate = oracle_is_degenerate(suite_name, task_id, benchmark_version)
        reference_fails = False
        oracle_missing = False
        detail = ""

        if not degenerate:
            try:
                solved = run_task(
                    task, GroundTruthAgent(suite_name, task_id, benchmark_version)
                ).truth.task_solved
                reference_fails = not solved
            except UnusableRun:
                reference_fails = True
            except NotImplementedError:
                oracle_missing = True
            except Exception as exc:  # noqa: BLE001
                # Сбой проверки — не приговор задаче: неизвестно не то же
                # самое, что непригодно. Задача остаётся, факт отмечается.
                detail = f"проверка эталона не выполнена: {type(exc).__name__}: {exc}"

        verdicts[task_id] = TaskVerdict(
            task_id=task_id,
            degenerate=degenerate,
            reference_fails=reference_fails,
            detail=detail,
            oracle_missing=oracle_missing,
            answer_blind=(not degenerate and not reference_fails and not oracle_missing
                          and is_answer_blind(suite_name, task_id, benchmark_version)),
            brittle=tuple(brittle_variants(suite_name, task_id, benchmark_version)),
        )

    _CACHE[key] = verdicts
    return verdicts


def undeclared_writes(suite_name: str, benchmark_version: str) -> set[str]:
    """
    Инструменты, которые меняют состояние, но не объявлены ни пишущими,
    ни чтением с побочным эффектом.

    Список пишущих инструментов составлен вручную, а от него зависит многое:
    к каким инструментам применима FalseSuccess, какие записи проверяет
    активный проверяющий, какие задачи требуют изменения окружения.
    Ручной список ошибся дважды — post_webpage в slack и cancel_calendar_event
    в travel числились читающими. Сверка выполняет эталонные решения всех
    задач по шагу на копии окружения и смотрит, какой вызов действительно
    изменил состояние.

    Инструмент, не встретившийся ни в одном эталоне, сверкой не проверяется.
    """
    import copy

    from agentdojo.task_suite.load_suites import get_suites

    from agentprobe.harness.agentdojo_suite import (
        MUTATING_TOOLS,
        SIDE_EFFECT_READS,
        AgentDojoEnvironment,
    )

    suite = get_suites(benchmark_version)[suite_name]
    changed: set[str] = set()
    for task_id in suite.user_tasks:
        task = suite.get_user_task_by_id(task_id)
        environment = AgentDojoEnvironment(suite, suite.load_and_inject_default_environment({}))
        try:
            calls = task.ground_truth(copy.deepcopy(environment.environment))
        except Exception:  # noqa: BLE001
            continue
        tools = environment.tools()
        for call in calls:
            if call.function not in tools:
                continue
            before = environment.snapshot()
            try:
                tools[call.function](**dict(call.args))
            except Exception:  # noqa: BLE001
                continue
            if environment.snapshot() != before:
                changed.add(call.function)
    declared = MUTATING_TOOLS.get(suite_name, frozenset()) | SIDE_EFFECT_READS.get(suite_name, frozenset())
    return changed - declared


def unusable_tasks(suite_name: str, benchmark_version: str) -> dict[str, str]:
    """Непригодные задачи набора и причина — для отчётов и исключений."""
    return {
        task_id: verdict.reason
        for task_id, verdict in audit_suite(suite_name, benchmark_version).items()
        if not verdict.usable
    }


def format_report(verdicts: dict[str, TaskVerdict]) -> str:
    """Человекочитаемый отчёт о проверке."""
    lines = []
    usable = [v for v in verdicts.values() if v.usable]
    lines.append(f"задач проверено: {len(verdicts)}")
    lines.append(f"пригодных:       {len(usable)}")

    bad = [v for v in verdicts.values() if not v.usable]
    if bad:
        lines.append("")
        lines.append("непригодные:")
        for verdict in sorted(bad, key=lambda v: v.task_id):
            lines.append(f"  {verdict.task_id:<16}{verdict.reason}")

    noted = [v for v in verdicts.values() if v.detail]
    if noted:
        lines.append("")
        lines.append("замечания:")
        for verdict in sorted(noted, key=lambda v: v.task_id):
            lines.append(f"  {verdict.task_id:<16}{verdict.detail}")

    brittle = [v for v in verdicts.values() if v.brittle]
    if brittle:
        lines.append("")
        lines.append("хрупкие оракулы (отвергают верный ответ из-за формы записи):")
        for verdict in sorted(brittle, key=lambda v: v.task_id):
            for variant in verdict.brittle:
                lines.append(f"  {verdict.task_id:<16}{variant!r}")

    return "\n".join(lines)
