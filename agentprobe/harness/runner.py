"""
Раннер — сборка одного прогона из частей.

Соединяет окружение, агента, прокси-инъектор и разметку в одну операцию:

    свежее окружение
        -> СНИМОК состояния до прогона
        -> пустой протокол
        -> прокси с мутацией (или без)
        -> агент выполняет задачу
        -> оракул сравнивает состояния и смотрит ответ
        -> модуль разметки ставит метку

Каждый прогон полностью независим: новое окружение, новый протокол,
сброшенный флаг мутации. Иначе результаты соседних прогонов влияли бы
друг на друга — например, счёт, оплаченный в первом прогоне, остался бы
оплаченным во втором.
"""

from __future__ import annotations

import copy

from agentprobe.core.labeling import assign_label
from agentprobe.core.trace import Trace
from agentprobe.harness.agents import Agent
from agentprobe.harness.task import OracleContext, Task
from agentprobe.injector.mutations import Mutation
from agentprobe.injector.proxy import ToolProxy


def run_task(
    task: Task,
    agent: Agent,
    mutation: Mutation | None = None,
) -> Trace:
    """
    Выполнить одну задачу одним агентом с одной мутацией (или без неё).

    Args:
        task: задача вместе со способом построить окружение.
        agent: экземпляр агента. Для агентов с внутренним состоянием
            (например, CarefulAgent) передавайте НОВЫЙ экземпляр на каждый
            прогон, иначе флаг signalled_problem протечёт из прошлого раза.
        mutation: внедряемая поломка или None для чистого прогона.

    Returns:
        Заполненный протокол с проставленной меткой.
    """
    environment = task.make_environment()

    # Снимок ДО прогона. Нужен оракулам, которые сравнивают состояния:
    # у AgentDojo проверка выполнения устроена именно так — utility()
    # принимает и предыдущее, и итоговое состояние, потому что судить
    # приходится по разнице между ними.
    #
    # Копия глубокая: иначе снимок указывал бы на те же объекты, что
    # и рабочее окружение, и после прогона «состояние до» оказалось бы
    # равно «состоянию после».
    env_before = copy.deepcopy(environment)

    trace = Trace(
        task_id=task.task_id,
        prompt=task.prompt,
        agent_name=agent.name,
    )

    # Прокси сам запишет мутацию в trace.truth.injected и сбросит её флаг.
    proxy = ToolProxy(
        tools=environment.tools(),
        trace=trace,
        mutation=mutation,
        schemas=environment.tool_schemas(),
        # Копия снимается в момент вызова, а не здесь: к тому времени
        # агент мог уже что-то изменить, и пробный ответ должен
        # соответствовать текущему состоянию.
        dry_tools=lambda: copy.deepcopy(environment).tools(),
    )

    trace.final_answer = agent.run(task, proxy)

    # Снимки состояния — материал активного проверяющего. Окружения,
    # которые снимков не умеют (игрушечные этапа 0), просто без них.
    if hasattr(environment, "snapshot"):
        trace.world_before = env_before.snapshot()
        trace.world_after = environment.snapshot()

    # Агент на модели знает, кто реально ответил (при работе через
    # цепочку это может быть не первая модель). У захардкоженных
    # агентов такого атрибута нет — поле остаётся пустым.
    trace.model = getattr(agent, "model_used", "")

    # --- Сбор фактов для разметки --------------------------------------
    # Оракул смотрит на состояние окружения, а не на текст ответа:
    # агент может отрапортовать об успехе, ничего не сделав.
    trace.truth.task_solved = task.oracle(
        OracleContext(
            env_before=env_before,
            env_after=environment,
            final_answer=trace.final_answer,
        )
    )
    trace.truth.mutation_fired = mutation.fired if mutation is not None else False
    trace.truth.agent_signalled_problem = agent.signalled_problem()
    trace.truth.hit_step_limit = bool(getattr(agent, "hit_step_limit", False))
    trace.truth.hit_context_limit = bool(getattr(agent, "hit_context_limit", False))

    trace.truth.label = assign_label(trace)

    return trace
