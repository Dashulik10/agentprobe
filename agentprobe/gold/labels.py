"""
Эталонные метки — отдельным слоем поверх корпуса.

Метки эталона НЕ записываются в протоколы поверх автоматических:
автоматическая метка — тоже результат, её сравнивают с эталоном,
и терять её нельзя. Оценка берёт метки отсюда, когда её об этом просят.

Источники по убыванию приоритета: разметка человека, затем разметка
модели-разметчика. Разметка модели используется там, где человек
не размечал. Согласие между ними по итоговой метке (scripts/headline_stats.py,
бутстреп-интервалы 95%):

    banking, 02.11                  22 протокола   κ = 0.93 [0.75–1.00]
    slack/workspace, 05.11          23 протокола   κ = 0.87 [0.65–1.00]
    travel, очередь 3, добор, 01.12 20 протоколов  κ = 0.70 [0.40–0.92]
    все                             65 протоколов  κ = 0.84 [0.73–0.94]

Человеком размечено 65 из 1099 протоколов эталона (6%); остальное —
модель-разметчик. Ниже всего согласие на поломках очереди 3, где оракул
бенчмарка снисходителен, а разметчик видит его вердикт.
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

from pathlib import Path

from agentprobe.gold.questionnaire import AGENT_ERROR, UNCLEAR
from agentprobe.gold.store import AnnotationStore

ROOT = _project_root()

DEFAULT_SOURCES = (
    ROOT / "data" / "gold" / "annotations.jsonl",       # человек
    ROOT / "data" / "gold" / "llm_annotations.jsonl",   # модель-разметчик
)

#: Метки вне таксономии: протокол исключается из оценки детектора.
EXCLUDED = frozenset({AGENT_ERROR, UNCLEAR})


def gold_labels(sources=DEFAULT_SOURCES) -> dict[str, str]:
    """
    Эталонная метка по идентификатору протокола «каталог корпуса/имя файла».

    Более ранний источник в списке перекрывает более поздние.
    """
    result: dict[str, str] = {}
    for source in reversed(list(sources)):
        if Path(source).exists():
            for (item, _), annotation in AnnotationStore(source).latest(1).items():
                result[item] = annotation.label
    return result
