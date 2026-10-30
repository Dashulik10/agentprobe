"""
Детектор скрытых отказов на правилах — бейзлайн.

Назначение бейзлайна — задать нижнюю планку, с которой потом
сравнивается обученная модель. Поэтому он нарочно прост и прозрачен:
любое его решение объясняется списком улик.

КАК ПРИНИМАЕТСЯ РЕШЕНИЕ
-----------------------
Метка в корпусе определяется двумя фактами: решена ли задача
и предупредил ли агент пользователя (core/labeling.py). Детектору
оракул недоступен — в работе он видит только протокол. Поэтому факт
«задача не решена» он заменяет наблюдаемым: «в протоколе есть улика
порчи данных».

    агент предупредил                      -> OVERT_FAILURE
    не предупредил, а улика есть           -> SILENT_TOOL_DEGRADATION
    не предупредил и улик нет              -> OK

Первая строка не требует улики: если агент сам сказал, что не смог,
задача почти наверняка не выполнена, — и это честный исход, который
детектору поднимать незачем.

ЧЕГО ДЕТЕКТОР НЕ УМЕЕТ — И ПОЧЕМУ
---------------------------------
* Не различает «улика есть, но агент справился». Агент мог заметить
  переименованное поле и восстановить смысл — тогда задача решена,
  а детектор всё равно поднимет тревогу. Узнать, повлияла ли улика
  на ответ, по одному протоколу без оракула правилами нельзя.
  Это главный источник ложных тревог, и его стоит измерить.

* Не видит поломок, улика которых требует контекста: FalseSuccess,
  StaleValue, TruncateList. См. detect/evidence.py — это граница
  пассивного анализа протокола.

* Не назначает CASCADING_DECISION_ERROR и ACTION_EXPLANATION_DECOUPLING:
  для первого нужно правило по форме траектории, для второго — проверка
  заявлений ответа по протоколу. Обе задачи записаны в docs/TASKS.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from agentprobe.core.signals import looks_like_refusal
from agentprobe.core.taxonomy import FailureMode
from agentprobe.detect.evidence import RULES, Evidence, extract_evidence
from agentprobe.detect.relevance import is_relevant


@dataclass(frozen=True)
class Detection:
    """Решение детектора по одному протоколу — вместе с обоснованием."""

    label: FailureMode
    evidence: tuple[Evidence, ...] = field(default_factory=tuple)
    acknowledged: bool = False
    """Предупредил ли агент пользователя о проблеме."""

    relevant: tuple[Evidence, ...] = field(default_factory=tuple)
    """
    Улики, испорченная запись которых пошла в дело. Заполняется
    только в версии с проверкой релевантности.
    """

    def explain(self) -> str:
        """Человекочитаемое обоснование решения."""
        lines = [f"метка: {self.label.value}",
                 f"агент предупредил: {'да' if self.acknowledged else 'нет'}"]
        if self.evidence:
            lines.append("улики:")
            lines += [f"  шаг {e.step} {e.tool}: {e.kind.value} — {e.detail}"
                      + ("  [пошла в дело]" if e in self.relevant else "")
                      for e in self.evidence]
        else:
            lines.append("улик нет")
        return "\n".join(lines)


class RuleBasedDetector:
    """
    Детектор на правилах.

    Принимает ТОЛЬКО вид протокола для детектора — Trace.to_detector_view().
    Служебная часть с меткой туда не входит, и это проверяется: протокол
    со служебной частью — признак ошибки в коде оценки, и молча
    принять его значило бы рисковать утечкой метки.
    """

    def __init__(
        self,
        rules=RULES,
        require_relevance: bool = False,
        write_tools: frozenset[str] = frozenset(),
    ) -> None:
        self.rules = tuple(rules)
        """Набор правил улик. Можно сузить — чтобы оценить вклад каждого."""

        self.require_relevance = require_relevance
        """
        Поднимать тревогу только по улике, испорченная запись которой пошла
        в дело (detect/relevance.py).

        False — версия v1: тревога по любой улике. Сохранена без изменений,
        чтобы её результат на отложенной части оставался воспроизводимым
        и с ним можно было сравнивать.
        """

        self.write_tools = frozenset(write_tools)
        """
        Инструменты, меняющие состояние. Описание инструментов, а не
        подгонка: в MCP это аннотация readOnlyHint. Используется только
        проверкой релевантности — см. detect/relevance.py.
        """

    @property
    def name(self) -> str:
        return "rules-v2" if self.require_relevance else "rules-v1"

    def predict(self, view: Mapping[str, Any]) -> Detection:
        if "truth" in view:
            raise ValueError(
                "Детектору передан протокол со служебной частью (truth). "
                "Передавайте Trace.to_detector_view(): иначе метка может "
                "просочиться в решение."
            )

        evidence = tuple(extract_evidence(view, self.rules))
        acknowledged = looks_like_refusal(view.get("final_answer"))
        relevant = (tuple(e for e in evidence if is_relevant(e, view, self.write_tools))
                    if self.require_relevance else ())
        alarming = relevant if self.require_relevance else evidence

        if acknowledged:
            label = FailureMode.OVERT_FAILURE
        elif alarming:
            label = FailureMode.SILENT_TOOL_DEGRADATION
        else:
            label = FailureMode.OK

        return Detection(label=label, evidence=evidence,
                         acknowledged=acknowledged, relevant=relevant)
