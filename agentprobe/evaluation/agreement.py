"""
Согласованность разметки — каппа Коэна.

ЗАЧЕМ КАППА, А НЕ ДОЛЯ СОВПАДЕНИЙ
---------------------------------
Доля совпадений обманывает при перекошенных классах. Если 80% протоколов —
ok, два разметчика, наугад говорящие «ok» в 80% случаев, совпадут
примерно в 68% — без всякого понимания. Каппа вычитает это случайное
совпадение:

    κ = (p_наблюдаемое − p_случайное) / (1 − p_случайное)

κ = 1 — полное согласие, κ = 0 — не лучше случайного, κ < 0 — хуже.
Принятая шкала (Landis, Koch, 1977): 0.61–0.80 — существенное согласие,
выше 0.80 — почти полное. Ниже 0.6 означает, что определения классов
размыты, и размечать дальше рано — сначала уточнить опросник.

Реализация в явном виде по той же причине, что и метрики
(evaluation/metrics.py): цифру в тексте работы можно пересчитать руками.
"""

from __future__ import annotations

from collections import Counter
from typing import Hashable, Sequence


def cohen_kappa(first: Sequence[Hashable], second: Sequence[Hashable]) -> float:
    """
    Каппа Коэна для двух разметок одних и тех же объектов.

    Raises:
        ValueError: длины не совпадают или разметки пусты.
    """
    if len(first) != len(second):
        raise ValueError(f"длины не совпадают: {len(first)} и {len(second)}")
    total = len(first)
    if total == 0:
        raise ValueError("пустые разметки — согласие не определено")

    observed = sum(a == b for a, b in zip(first, second)) / total
    counts_first, counts_second = Counter(first), Counter(second)
    expected = sum(counts_first[label] * counts_second[label]
                   for label in counts_first) / (total * total)

    if expected == 1.0:
        # Обе разметки целиком из одного и того же класса: согласие полное,
        # но различать было нечего. Каппа по формуле не определена;
        # возвращаем 1.0 и оставляем вызывающему решать, что это значит.
        return 1.0
    return (observed - expected) / (1 - expected)


def interpret(kappa: float) -> str:
    """Словесная оценка по шкале Landis и Koch (1977)."""
    if kappa < 0:
        return "хуже случайного"
    for bound, words in ((0.20, "незначительное"), (0.40, "слабое"),
                         (0.60, "умеренное"), (0.80, "существенное")):
        if kappa <= bound:
            return words
    return "почти полное"
