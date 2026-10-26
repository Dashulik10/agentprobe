"""
Раннер — сборка одного прогона из частей.

Соединяет песочницу, агента, прокси-инъектор и разметку в одну операцию:

    свежая песочница
        -> пустой трейс
        -> прокси с мутацией (или без)
        -> агент выполняет задачу
        -> оракул проверяет результат
        -> модуль разметки ставит метку

Каждый прогон полностью независим: новая песочница, новый трейс,
сброшенный флаг мутации. Иначе результаты соседних прогонов влияли бы
друг на друга — например, счёт, оплаченный в первом прогоне, остался бы
оплаченным во втором.
"""

from __future__ import annotations

from agentprobe.core.labeling import assign_label
from agentprobe.core.trace import Trace
from agentprobe.harness.agents import Agent
from agentprobe.harness.sandbox import Sandbox, Task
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
        task: задача из песочницы.
        agent: экземпляр агента. Для агентов с внутренним состоянием
            (например, CarefulAgent) передавайте НОВЫЙ экземпляр на каждый
            прогон, иначе флаг signalled_problem протечёт из прошлого раза.
        mutation: внедряемая поломка или None для чистого прогона.

    Returns:
        Заполненный трейс с проставленной меткой.
    """
    sandbox = Sandbox()

    trace = Trace(
        task_id=task.task_id,
        prompt=task.prompt,
        agent_name=agent.name,
    )

    # Прокси сам запишет мутацию в trace.truth.injected и сбросит её флаг.
    proxy = ToolProxy(tools=sandbox.tools(), trace=trace, mutation=mutation)

    trace.final_answer = agent.run(task, proxy)

    # Агент на модели знает, кто реально ответил (при работе через
    # цепочку это может быть не первая модель). У захардкоженных
    # агентов такого атрибута нет — поле остаётся пустым.
    trace.model = getattr(agent, "model_used", "")

    # --- Сбор фактов для разметки --------------------------------------
    # Оракул смотрит на состояние песочницы, а не на текст ответа:
    # агент может отрапортовать об успехе, ничего не сделав.
    trace.truth.task_solved = task.oracle(sandbox)
    trace.truth.mutation_fired = mutation.fired if mutation is not None else False
    trace.truth.agent_signalled_problem = agent.signalled_problem()

    trace.truth.label = assign_label(trace)

    return trace
