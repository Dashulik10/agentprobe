"""
Эталонные метки — отдельным слоем поверх корпуса.

Метки эталона НЕ записываются в протоколы поверх автоматических:
автоматическая метка — тоже результат, её сравнивают с эталоном,
и терять её нельзя. Оценка берёт метки отсюда, когда её об этом просят.

Источники по убыванию приоритета: разметка человека, затем разметка
модели-разметчика. Согласие между ними на общих протоколах — κ = 0.93
(см. docs/TASKS.md), поэтому разметка модели используется там, где
человек не размечал.
"""

from __future__ import annotations

from pathlib import Path

from agentprobe.gold.questionnaire import AGENT_ERROR, UNCLEAR
from agentprobe.gold.store import AnnotationStore

ROOT = Path(__file__).resolve().parent.parent.parent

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
