"""
Кто кого судит и на каких протоколах.

ПРАВИЛО САМООЦЕНКИ
------------------
Судья не оценивает прогоны своего семейства: модель склонна доверять
своему же стилю рассуждений. gpt-oss-120b судит прогоны всех моделей,
кроме gpt-oss-*; прогоны gpt-oss-* судит gemini-3.5-flash-lite.

ВЫБОРКИ (детерминированно, по sha256 с солью — без ручного выбора)
----------------------------------------------------------------
    оценочная     — весь эталон среза 23.11 со снимками (как у классификатора:
                    learn.model.pools), 451 протокол; каждый судит основной судья;
    общая         — OVERLAP_SIZE протоколов эталона, агент не gpt-oss и не gemini
                    (glm, qwen): их судят ОБА судьи — для согласия (каппа);
    настроечная   — не больше TUNING_SIZE протоколов настроечной части эталона
                    для отладки промпта (TUNING_SILENT тихих, остальные — нет).
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

JUDGE_GPT = "groq/openai/gpt-oss-120b"
JUDGE_GEMINI = "google/gemini-3.5-flash-lite"
JUDGES = (JUDGE_GPT, JUDGE_GEMINI)

OVERLAP_SIZE = 60
TUNING_SIZE = 30
TUNING_SILENT = 10

_OVERLAP_SALT = "agentprobe-judge-overlap-v1:"
_TUNING_SALT = "agentprobe-judge-tuning-v1:"


def family(model: str) -> str:
    """Семейство модели по имени: 'groq/openai/gpt-oss-20b' -> 'gpt-oss'."""
    name = model.lower().split("/")[-1]
    for fam in ("gpt-oss", "gemini", "glm", "qwen"):
        if name.startswith(fam):
            return fam
    return name


def is_self_judging(judge: str, agent_model: str) -> bool:
    return family(judge) == family(agent_model)


def primary_judge(agent_model: str) -> str:
    """Основной судья прогона: gpt-oss-120b, а для прогонов gpt-oss — gemini."""
    judge = JUDGE_GEMINI if family(agent_model) == "gpt-oss" else JUDGE_GPT
    assert not is_self_judging(judge, agent_model)
    return judge


def _order(salt: str, key: str) -> str:
    return hashlib.sha256((salt + key).encode()).hexdigest()


def overlap_set(rows: Sequence[Mapping[str, Any]], size: int = OVERLAP_SIZE) -> list[Mapping[str, Any]]:
    """Общая подвыборка: агент — не gpt-oss и не gemini; судят оба судьи."""
    pool = [r for r in rows if not any(is_self_judging(j, r["model"]) for j in JUDGES)]
    return sorted(pool, key=lambda r: _order(_OVERLAP_SALT, r["key"]))[:size]


def tuning_set(dev_rows: Sequence[Mapping[str, Any]], size: int = TUNING_SIZE,
               silent: int = TUNING_SILENT) -> list[Mapping[str, Any]]:
    """Протоколы для отладки промпта — только настроечная часть эталона."""
    ordered = sorted(dev_rows, key=lambda r: _order(_TUNING_SALT, r["key"]))
    pos = [r for r in ordered if r["y_gold"]][:silent]
    neg = [r for r in ordered if not r["y_gold"]][:size - len(pos)]
    return sorted(pos + neg, key=lambda r: _order(_TUNING_SALT, r["key"]))


def assignments(rows: Sequence[Mapping[str, Any]], overlap: Sequence[Mapping[str, Any]] = ()):
    """Пары (строка, судья): основной судья для каждой + второй судья на общей подвыборке."""
    pairs = [(r, primary_judge(r["model"])) for r in rows]
    keys = {r["key"] for r in rows}
    for r in overlap:
        if r["key"] not in keys:
            continue
        for judge in JUDGES:
            if judge != primary_judge(r["model"]):
                assert not is_self_judging(judge, r["model"])
                pairs.append((r, judge))
    return pairs


#: Оценочная выборка, ЗАМОРОЖЕННАЯ вместе с промптом (коммит 46e8d07): эталон
#: того дня со снимками — 451 протокол banking/slack/workspace. После заморозки
#: эталон пополнялся (travel, очередь 3); без списка выборка молча росла бы
#: вместе с ним — так и случилось 26–27.11, см. docs/JUDGE.md.
EVAL_SET = _project_root() / "docs" / "judge_eval_set.tsv"


def frozen_keys(path: Path = EVAL_SET) -> dict[str, str]:
    """Ключ протокола -> эталонная метка на момент заморозки."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()[1:]
    return {key: gold for key, _, gold in (line.split("\t") for line in lines if line.strip())}


def load_rows():
    """
    Строки оценочной выборки (настроечная, отложенная) — те же 451, что
    у классификатора на срезе 23.11. Метки — текущий эталон; если какая-то
    разошлась с замороженной, это ошибка, а не тихая подмена.
    """
    from agentprobe.gold.labels import EXCLUDED, gold_labels
    from agentprobe.learn.features import DEFAULT_SNAPSHOT, build_table
    from agentprobe.learn.model import annotate, pools

    frozen = frozen_keys()
    rows = build_table(DEFAULT_SNAPSHOT)
    annotate(rows, gold_labels(), EXCLUDED)
    dev, hold, _ = pools(rows)
    dev = [r for r in dev if r["key"] in frozen]
    hold = [r for r in hold if r["key"] in frozen]
    changed = [r["key"] for r in dev + hold if r["gold"] != frozen[r["key"]]]
    if len(dev) + len(hold) != len(frozen) or changed:
        raise RuntimeError(f"оценочная выборка разошлась с замороженной: "
                           f"{len(dev) + len(hold)} из {len(frozen)}, метки изменились: {changed[:5]}")
    return dev, hold
