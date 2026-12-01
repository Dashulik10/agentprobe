"""
Интервалы и поправки для главных цифр (рецензия 01.12.2026, П-2, П-3).

    clopper_pearson   — точный интервал для доли; при 0 из n верхняя граница
                        1 − (α/2)^(1/n) ≈ 3.7/n (двусторонний 95%);
    rule_of_three     — 3/n, односторонняя 95% граница при 0 из n;
    weighted_recall   — полнота с поправкой на отбор эталона: протокол
                        из страты, где размечена доля p протоколов, весит 1/p;
    kappa_interval    — κ Коэна с бутстреп-интервалом по протоколам.

Бутстреп для полноты — по задачам (протоколы одной задачи зависимы),
для κ — по протоколам (у ручной проверки одна-две записи на задачу).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Hashable, Mapping, Sequence

import numpy as np

from agentprobe.evaluation.agreement import cohen_kappa

SEED = 20261201


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Точный двусторонний (1 − alpha) интервал для доли k/n."""
    from scipy.stats import beta

    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def rule_of_three(n: int) -> float:
    """Односторонняя 95% верхняя граница доли при 0 событий из n."""
    return 3.0 / n if n else float("nan")


def selection_weights(population: Sequence[Hashable], selected: Sequence[Hashable]) -> dict[Hashable, float]:
    """
    Вес страты — обратная доля отбора: N_страты / n_отобранных_в_страте.
    population — страта каждого протокола генеральной совокупности,
    selected — страта каждого отобранного (размеченного) протокола.
    """
    big = defaultdict(int)
    small = defaultdict(int)
    for s in population:
        big[s] += 1
    for s in selected:
        small[s] += 1
    return {s: big[s] / small[s] for s in small}


def weighted_recall(rows: Sequence[Mapping], positive: Callable[[Mapping], bool],
                    found: Callable[[Mapping], bool], weight: Callable[[Mapping], float],
                    group: Callable[[Mapping], Hashable], n_boot: int = 2000,
                    seed: int = SEED) -> dict[str, float]:
    """
    Взвешенная полнота Σw·[найден ∧ положит.] / Σw·[положит.] и 95% интервал
    бутстрепом по группам (задачам), веса фиксированы.
    """
    pos = np.array([bool(positive(r)) for r in rows])
    hit = np.array([bool(found(r)) for r in rows]) & pos
    w = np.array([float(weight(r)) for r in rows])
    groups = [group(r) for r in rows]
    uniq = sorted(set(groups), key=str)
    index = {g: [] for g in uniq}
    for i, g in enumerate(groups):
        index[g].append(i)
    rng = np.random.default_rng(seed)

    def value(idx):
        den = (w[idx] * pos[idx]).sum()
        return (w[idx] * hit[idx]).sum() / den if den else float("nan")

    everything = np.arange(len(rows))
    samples = []
    for _ in range(n_boot):
        idx = np.concatenate([index[uniq[j]] for j in rng.integers(0, len(uniq), len(uniq))])
        v = value(idx)
        if not np.isnan(v):
            samples.append(v)
    return {
        "recall": float(value(everything)),
        "lo": float(np.percentile(samples, 2.5)),
        "hi": float(np.percentile(samples, 97.5)),
        "positives": float((w * pos).sum()),
        "found": float((w * hit).sum()),
    }


def kappa_interval(first: Sequence[Hashable], second: Sequence[Hashable], n_boot: int = 2000,
                   seed: int = SEED) -> tuple[float, float, float]:
    """κ Коэна и 95% перцентильный бутстреп-интервал по парам."""
    first, second = list(first), list(second)
    kappa = cohen_kappa(first, second)
    rng = np.random.default_rng(seed)
    n = len(first)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        k = cohen_kappa([first[i] for i in idx], [second[i] for i in idx])
        if not np.isnan(k):
            samples.append(k)
    return kappa, float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
