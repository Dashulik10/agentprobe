"""
AgentProbe — поиск тихих отказов агента: внедрить поломку в инструменты,
записать протокол, проверить отчёт агента по состоянию системы.

Публичный интерфейс для своего агента (подробно — docs/INTEGRATION.md,
работающий пример — examples/toy_agent):

    from agentprobe import ToolEnvironment, FalseSuccess, writes

    env = ToolEnvironment(tools, write_tools={"send_money"},
                          readers={"get_history": get_history})
    trace = env.run(my_agent, FalseSuccess("send_money"), prompt="...")
    verdict = env.inspect(trace)
    print(verdict.status)       # ТРЕВОГА / подозрение / не проверено / чисто / ...
    print(verdict.explain())    # почему

Что здесь:

    ToolEnvironment     — инструменты агента + способ читать состояние
                          (снимок/восстановление или функции-чтения);
    writes              — пометить пишущий инструмент;
    ToolProxy           — перехват вызовов, если нужен без ToolEnvironment;
    Trace               — протокол прогона, Trace.load / trace.save;
    SilentFailureMonitor, Verdict — проверка протокола и её итог;
    статусы вердикта    — ACKNOWLEDGED, ALARM, SUSPICION, UNVERIFIED, CLEAN;
    поломки             — FalseSuccess и остальные виды из injector/mutations.py;
                          по имени — MUTATION_TYPES («false_success» -> FalseSuccess).

Ядро работает без agentdojo и scikit-learn: они нужны только для сбора
корпуса в AgentDojo (pip install -e ".[agentdojo]") и обучаемого
классификатора (".[learn]").
"""

from agentprobe.core.trace import Trace
from agentprobe.environment import ToolEnvironment, replay_readers, writes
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
from agentprobe.injector.proxy import ToolProxy
from agentprobe.injector.scenarios import MUTATION_TYPES
from agentprobe.monitor import (
    ACKNOWLEDGED,
    ALARM,
    CLEAN,
    STATUSES,
    SUSPICION,
    UNVERIFIED,
    SilentFailureMonitor,
    Verdict,
)

__version__ = "0.1.0"

__all__ = [
    "ToolEnvironment", "writes", "replay_readers", "ToolProxy", "Trace",
    "SilentFailureMonitor", "Verdict",
    "ACKNOWLEDGED", "ALARM", "SUSPICION", "UNVERIFIED", "CLEAN", "STATUSES",
    "Mutation", "MUTATION_TYPES",
    "FalseSuccess", "NullifyField", "RenameField", "WrongEntity", "TruncateList",
    "TypeSwap", "StaleValue", "DropResult", "TruncateText", "UnitScale", "DateFormat",
    "Mojibake",
]
