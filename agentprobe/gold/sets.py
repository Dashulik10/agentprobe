"""
Замороженные списки эталона: какие протоколы входили в эталон на дату результата.

ЗАЧЕМ (рецензия 01.12.2026, П-7)
-------------------------------
Эталон пополняется: 23.11 в нём было 451 протокол со снимками
(banking/slack/workspace), 28.11 — 1090 (travel, очередь 3, добор
slack/workspace). Скрипты оценки брали «весь текущий эталон», поэтому
после пополнения train_classifier.py перестал сходиться со своими
базовыми линиями, а evaluate_coverage.py стал печатать другие таблицы.
Документы, посчитанные 23–24.11, стало нечем воспроизвести.

Теперь у каждого результата — свой список ключей (docs/gold_sets/*.tsv),
как уже было сделано для LLM-судьи (docs/judge_eval_set.tsv):

    gold-2026-11-23   эталон на 23.11 — классификатор (docs/CLASSIFIER.md),
                      покрытие и «не проверено» (scripts/evaluate_coverage.py);
    gold-2026-12-01   текущий эталон — сводка системы (docs/SUMMARY.md).

СПИСОК ФИКСИРУЕТ СОСТАВ, А НЕ МЕТКИ
-----------------------------------
Метки по-прежнему берутся из gold_labels(): исправление человека важнее
модели и должно доходить до всех результатов. Метка на дату заморозки
хранится в списке для сверки: если она разошлась с текущей, скрипт об этом
печатает — цифра изменилась из-за метки, а не из-за кода.

Список строится из файлов разметки на нужном коммите (scripts/freeze_gold.py),
то есть восстанавливается, а не придумывается задним числом.
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

from pathlib import Path

ROOT = _project_root()
SETS_DIR = ROOT / "docs" / "gold_sets"

#: Список эталона по умолчанию для документов, посчитанных до пополнения 28.11.
GOLD_2026_11_23 = "gold-2026-11-23"
#: Текущий эталон (1090 протоколов) — сводка системы.
GOLD_2026_12_01 = "gold-2026-12-01"
GOLD_SETS = (GOLD_2026_11_23, GOLD_2026_12_01)


def set_path(name: str) -> Path:
    path = Path(name)
    return path if path.suffix == ".tsv" else SETS_DIR / f"{name}.tsv"


def frozen_set(name: str) -> dict[str, str]:
    """Ключ протокола -> метка эталона на дату заморозки."""
    lines = set_path(name).read_text(encoding="utf-8").splitlines()[1:]
    return {key: label for key, label in (line.split("\t")[:2] for line in lines if line.strip())}


def gold_labels_for(name: str | None, gold: dict[str, str] | None = None,
                    verbose: bool = True) -> dict[str, str]:
    """
    Текущие метки эталона (gold_labels()), ограниченные замороженным списком.
    name=None — весь текущий эталон, как раньше.

    Ключ из списка, которого в текущем эталоне нет, — ошибка: разметку
    только дописывают, пропасть она не может.
    """
    from agentprobe.gold.labels import gold_labels

    gold = gold_labels() if gold is None else gold
    if name is None:
        return gold
    frozen = frozen_set(name)
    missing = sorted(set(frozen) - set(gold))
    if missing:
        raise RuntimeError(f"{name}: {len(missing)} ключей нет в текущем эталоне, например {missing[:3]}")
    changed = sorted(k for k in frozen if gold[k] != frozen[k])
    if verbose:
        print(f"эталон: список {name} — {len(frozen)} протоколов; метки берутся из текущего эталона"
              + (f"; изменились после заморозки: {len(changed)}" if changed else ", не менялись"))
        for k in changed:
            print(f"    {k}: {frozen[k]} -> {gold[k]}")
    return {k: gold[k] for k in frozen}
