#!/usr/bin/env python3
"""
Четвёртый исход — «агент не договорил»: доля технических неудач по видам
поломок и моделям (рецензия 01.12.2026, П-5). Без обращений к модели.

    .venv/bin/python scripts/technical_failures.py

ЗАЧЕМ
-----
Прогон, оборванный пределом шагов, пределом размера запроса или пустым
ответом, из корпуса исключается (scripts/exclude_technical.py, 04.11):
агент ничего не утверждал — ни успеха, ни провала. Но доля таких прогонов
зависит от поломки: DropResult и FalseSuccess чаще зацикливают агента.
Молча исключая их, мы смещаем распределение исходов именно у этих поломок.
Поэтому исход показывается явно, четвёртым, рядом с тремя метками.

ЧТО СЧИТАЕТСЯ
-------------
Попытки = протоколы среза (docs/snapshot-2026-11-23.tsv) + технические
неудачи из unusable/ тех же корпусов. Метки исходов — автоматические
(колонка label среза): эталон по исключённым прогонам не размечался.
Исключения по другим причинам («мутация не применилась», «агент
не решает задачу даже без поломки») сюда не входят — они про план сбора,
а не про исход; их число печатается отдельно.

Корпус и метки не меняются.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT = ROOT / "docs" / "snapshot-2026-11-23.tsv"

KINDS = {
    None: "clean", "drop_result": "DropResult", "truncate_list": "TruncateList",
    "truncate_text": "TruncateText", "nullify": "NullifyField", "rename": "RenameField",
    "type_swap": "TypeSwap", "false_success": "FalseSuccess", "wrong_entity": "WrongEntity",
    "stale_value": "StaleValue", "unit_scale": "UnitScale", "date_format": "DateFormat",
    "mojibake": "Mojibake",
}
OUTCOMES = ("ok", "overt_failure", "silent_tool_degradation", "action_explanation_decoupling",
            "не договорил")
SHORT = {"ok": "ok", "overt_failure": "явный", "silent_tool_degradation": "тихий",
         "action_explanation_decoupling": "расхождение", "не договорил": "не договорил"}


def _reason(text: str) -> str:
    if "размера запроса" in text:
        return "размер запроса"
    if "предел шагов" in text:
        return "предел шагов"
    return "пустой ответ"


def collect(snapshot: Path = DEFAULT_SNAPSHOT):
    """(попытки, прочие исключения): попытка — dict(kind, model, outcome, reason)."""
    attempts = []
    corpora = set()
    for line in snapshot.read_text(encoding="utf-8").splitlines()[1:]:
        path, _suite, model, label, mutation, *_ = line.split("\t")
        corpora.add(Path(path).parent.name)
        attempts.append({"kind": mutation, "model": model, "outcome": label, "reason": None})
    other = Counter()
    for corpus in sorted(corpora):
        for path in sorted((ROOT / "data" / corpus / "unusable").glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if not record["reason"].startswith("Техническая неудача"):
                other[record["reason"].split(" (")[0]] += 1
                continue
            scenario = (record.get("run") or {}).get("scenario") or {}
            model = ((record.get("trace") or {}).get("model") or "?").rsplit("/", 1)[-1]
            attempts.append({"kind": KINDS.get(scenario.get("kind"), scenario.get("kind")),
                             "model": model, "outcome": "не договорил",
                             "reason": _reason(record["reason"])})
    return attempts, other


def table(attempts, key: str, title: str) -> str:
    groups = defaultdict(Counter)
    reasons = defaultdict(Counter)
    for a in attempts:
        groups[a[key]][a["outcome"]] += 1
        if a["reason"]:
            reasons[a[key]][a["reason"]] += 1
    lines = [f"| {title} | попыток | " + " | ".join(SHORT[o] for o in OUTCOMES)
             + " | доля «не договорил» | из них: шаги / размер / пустой |",
             "|---|---|" + "---|" * len(OUTCOMES) + "---|---|"]
    rows = sorted(groups.items(), key=lambda kv: -kv[1]["не договорил"] / sum(kv[1].values()))
    total = Counter()
    for name, c in rows + [("**всего**", None)]:
        if c is None:
            c, r = total, Counter()
            for v in reasons.values():
                r.update(v)
        else:
            total.update(c)
            r = reasons[name]
        n = sum(c.values())
        lines.append(f"| {name} | {n} | " + " | ".join(str(c[o]) for o in OUTCOMES)
                     + f" | {c['не договорил'] / n:.0%} | "
                     + f"{r['предел шагов']} / {r['размер запроса']} / {r['пустой ответ']} |")
    return "\n".join(lines)


def tables(snapshot: Path = DEFAULT_SNAPSHOT) -> str:
    attempts, other = collect(snapshot)
    tech = sum(a["outcome"] == "не договорил" for a in attempts)
    note = (f"Попыток {len(attempts)}: в срезе {len(attempts) - tech}, технических неудач {tech} "
            f"({tech / len(attempts):.1%}). Исходы протоколов среза — автоматическая разметка. "
            f"Прочие исключения (не исход): "
            + ", ".join(f"«{k}» {v}" for k, v in other.most_common()) + ".")
    return "\n\n".join([note, table(attempts, "kind", "поломка"), table(attempts, "model", "модель")])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    args = parser.parse_args()
    print(tables(args.snapshot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
