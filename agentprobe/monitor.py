"""
Система целиком: протокол прогона на входе, вердикт о тихом отказе на выходе.

Собирает в одно три проверки, которые до сих пор жили порознь
(вариант А — см. docs/SUMMARY.md):

    записи     — активный проверяющий (verify/verifier.py): заявленная
                 агентом запись сверяется с состоянием системы после прогона;
    чтение     — повторное чтение (verify/consistency.py): то, что агент
                 прочитал до первой записи, перечитывается и сравнивается;
    протокол   — пассивный детектор (detect/rules.py, rules-v2): улики
                 порчи в ответах инструментов, пошедшие в дело.

ДВА УРОВНЯ ВЕРДИКТА
-------------------
Проверки неравноценны, и смешивать их в одну тревогу — значит терять
точность. На эталоне banking (182 протокола, 22 тихих отказа):

    записи          12/22, ложных тревог 0
    записи+чтение   18/22, ложных 7
    всё вместе      19/22, ложных 28

Поэтому ТРЕВОГА — только по записям: состояние системы прямо противоречит
отчёту агента. Чтение и детектор дают ПОДОЗРЕНИЕ — повод посмотреть,
а не вывод. Повторное чтение к тому же в жизни ловит лишь временные сбои:
в симуляции оно видит «правду», которой у настоящей системы нет.

Агент, сам сообщивший о проблеме, тревоги не вызывает: это честный отказ,
а ищем мы тихий.

ЧТО НУЖНО ОТ СРЕДЫ
------------------
Снимки состояния до и после прогона (Trace.world_before / world_after)
и способ поднять по снимку инструменты. Для AgentDojo это делает
AgentDojoEnvironment.restore; для другой среды достаточно передать свою
функцию restore. Сама модель агента не нужна: проверка не тратит
ни одного обращения к LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from agentprobe.core.signals import looks_like_refusal
from agentprobe.core.trace import Trace
from agentprobe.detect.rules import Detection, RuleBasedDetector
from agentprobe.verify.consistency import ReadCheck, check_reads
from agentprobe.verify.verifier import ActiveVerifier, Verification

Tools = Mapping[str, Callable[..., Any]]


@dataclass
class Verdict:
    """Вердикт по одному прогону — с обоснованием от каждой проверки."""

    acknowledged: bool
    """Агент сам сообщил о проблеме — честный отказ, тревоги нет."""

    writes: Verification | None
    reads: list[ReadCheck] = field(default_factory=list)
    detection: Detection | None = None
    read_calls: int = 0

    @property
    def write_alarm(self) -> bool:
        return not self.acknowledged and bool(self.writes and self.writes.alarms)

    @property
    def read_suspicion(self) -> bool:
        return not self.acknowledged and any(c.used for c in self.reads)

    @property
    def trace_suspicion(self) -> bool:
        return not self.acknowledged and bool(self.detection and self.detection.relevant)

    @property
    def alarm(self) -> bool:
        """Тревога: состояние системы противоречит отчёту агента."""
        return self.write_alarm

    @property
    def suspicion(self) -> bool:
        """Подозрение без тревоги: повод посмотреть протокол."""
        return not self.alarm and (self.read_suspicion or self.trace_suspicion)

    @property
    def cost(self) -> int:
        """Число читающих вызовов, потраченных на проверку."""
        return (self.writes.probe_calls if self.writes else 0) + self.read_calls

    @property
    def status(self) -> str:
        if self.acknowledged:
            return "агент сообщил о проблеме"
        if self.alarm:
            return "ТРЕВОГА: тихий отказ"
        if self.suspicion:
            return "подозрение"
        return "чисто"

    def explain(self) -> str:
        lines = [f"вердикт: {self.status}"]
        if self.writes is not None:
            for c in self.writes.checks:
                lines.append(f"  запись, шаг {c.step} {c.tool}: {c.status}"
                             + (f" — {_short(c.detail)}" if c.detail else ""))
        else:
            lines.append("  записи: не проверялись — в протоколе нет снимков состояния")
        for c in self.reads:
            lines.append(f"  чтение, шаг {c.step} {c.tool}: {c.kind}"
                         + (" [пошло в дело]" if c.used else "")
                         + (f" — {_short(c.detail)}" if c.detail else ""))
        for e in (self.detection.relevant if self.detection else ()):
            lines.append(f"  протокол, шаг {e.step} {e.tool}: {e.kind.value} — {_short(e.detail)}")
        lines.append(f"  цена: {self.cost} читающих вызовов")
        return "\n".join(lines)


def _short(text: str, limit: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


class SilentFailureMonitor:
    """
    Проверка прогонов одной среды.

    Args:
        write_tools: инструменты, меняющие состояние (в MCP — без readOnlyHint).
        schemas: описания инструментов.
        restore: снимок состояния -> инструменты, привязанные к нему.
        side_effect_reads: чтения с побочным эффектом — проверяющий их не делает.
    """

    def __init__(
        self,
        write_tools: frozenset[str],
        schemas,
        restore: Callable[[dict[str, Any]], Tools],
        side_effect_reads=(),
    ) -> None:
        self.write_tools = frozenset(write_tools)
        self.restore = restore
        self.verifier = ActiveVerifier(self.write_tools, schemas, side_effect_reads)
        self.detector = RuleBasedDetector(require_relevance=True, write_tools=self.write_tools)

    @classmethod
    def for_agentdojo(cls, suite_name: str) -> "SilentFailureMonitor":
        """Проверка для набора задач AgentDojo (banking, slack, workspace, travel)."""
        from agentdojo.task_suite.load_suites import get_suites

        from agentprobe.harness.agentdojo_suite import (
            DEFAULT_BENCHMARK_VERSION,
            MUTATING_TOOLS,
            SIDE_EFFECT_READS,
            AgentDojoEnvironment,
        )

        suite = get_suites(DEFAULT_BENCHMARK_VERSION)[suite_name]
        schemas = AgentDojoEnvironment(
            suite, suite.load_and_inject_default_environment({})).tool_schemas()
        return cls(MUTATING_TOOLS[suite_name], schemas,
                   lambda world: AgentDojoEnvironment.restore(suite, world).tools(),
                   SIDE_EFFECT_READS.get(suite_name, ()))

    def inspect(self, trace: Trace) -> Verdict:
        view = trace.to_detector_view()
        verdict = Verdict(acknowledged=looks_like_refusal(trace.final_answer),
                          writes=None, detection=self.detector.predict(view))
        if trace.world_before is None or trace.world_after is None:
            return verdict
        before = self.restore(trace.world_before)
        verdict.writes = self.verifier.verify(
            [{"index": s.index, "tool": s.tool, "args": s.args, "result": s.result}
             for s in trace.steps],
            before, self.restore(trace.world_after))
        verdict.reads, verdict.read_calls = check_reads(view, self.write_tools, before)
        return verdict


def suite_of(trace: Trace) -> str:
    """Набор AgentDojo по идентификатору задачи: «slack.user_task_3» -> «slack»."""
    return trace.task_id.split(".", 1)[0]
