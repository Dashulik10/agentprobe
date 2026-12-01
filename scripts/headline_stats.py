#!/usr/bin/env python3
"""
Главные цифры — с честными знаменателями и интервалами (рецензия 01.12.2026, П-2, П-3).

    .venv/bin/python scripts/headline_stats.py                 # один проход монитора, ~2 мин
    .venv/bin/python scripts/headline_stats.py --rows rows.json  # по сохранённым итогам

1. «НОЛЬ ЛОЖНЫХ ТРЕВОГ»
   Ложная тревога возможна только на не-тихом протоколе, поэтому знаменатель —
   не 1588, а число не-тихих: по эталону и по автоматической разметке. Для нуля
   из n — верхняя 95% граница: точная (Клоппер–Пирсон, двусторонняя, ≈3.7/n)
   и правило трёх (односторонняя, 3/n). Отдельно — «сырые» тревоги, до правила
   «агент сообщил о проблеме»: признак ставится той же эвристикой, что и
   автоматическая метка, и надо видеть, что ноль получен не по построению.

2. ПОЛНОТА ПРОВЕРКИ ЗАПИСЕЙ С ПОПРАВКОЙ НА ОТБОР ЭТАЛОНА
   Эталон отбирался по автоматической метке: все не-ok и часть ok. Тихие отказы
   с автометкой ok (снисходительный оракул) недопредставлены, а проверка записей
   их почти не ловит — полнота на эталоне завышена. Вес протокола — обратная
   доля отбора в его страте («авто ok» / «авто не ok»); интервал — бутстреп
   по задачам.

3. СОГЛАСИЕ ЧЕЛОВЕКА И МОДЕЛИ-РАЗМЕТЧИКА
   κ по итоговой метке на всех протоколах, размеченных обоими, и по порциям
   ручной проверки (день разметки человеком), с бутстреп-интервалом.

Цифры 1–2 — по всему эталону, включая отложенные задачи: это отчётные цифры
SUMMARY, а не настройка; запуск записывается в docs/HOLDOUT_LOG.md.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.evaluation.stats import (  # noqa: E402
    clopper_pearson, kappa_interval, rule_of_three, selection_weights, weighted_recall)
from agentprobe.evaluation.system_rows import SILENT, collect, load  # noqa: E402

PORTIONS = {"2026-11-02": "banking (02.11)", "2026-11-05": "slack/workspace (05.11)",
            "2026-12-01": "travel, очередь 3, добор (01.12)"}


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def false_alarms(rows) -> str:
    groups = [
        ("не-тихие по эталону (без agent_error/unclear)",
         [r for r in rows if r["gold"] is not None and r["gold"] != SILENT]),
        ("не-тихие по автоматической разметке, весь срез",
         [r for r in rows if r["auto"] is not None and r["auto"] != SILENT]),
        ("из них ok по эталону", [r for r in rows if r["gold"] == "ok"]),
    ]
    lines = ["| знаменатель | n | ложных тревог | 95% верхняя граница: Клоппер–Пирсон | правило трёх "
             "| «сырых» тревог (без правила «агент сообщил») |",
             "|---|---|---|---|---|---|"]
    for title, sub in groups:
        k = sum(r["alarm"] for r in sub)
        raw = sum(r["raw_alarm"] for r in sub)
        hi = clopper_pearson(k, len(sub))[1]
        three = pct(rule_of_three(len(sub))) if k == 0 else "—"
        lines.append(f"| {title} | {len(sub)} | {k} | {pct(hi)} | {three} | {raw} |")
    raw_gold = [r for r in rows if r["raw_alarm"] and r["gold"] is not None and r["gold"] != SILENT]
    kinds = defaultdict(int)
    for r in raw_gold:
        kinds[r["gold"]] += 1
    ok_raw = sum(r["raw_alarm"] for r in rows if r["gold"] == "ok")
    note = ("«Сырые» тревоги на не-тихих по эталону: "
            + (", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) if kinds else "нет")
            + (". Все они — честные отказы: агент сам сообщил, что запись не прошла, "
               "и правило «агент сообщил о проблеме» тревогу снимает"
               if kinds and set(kinds) == {"overt_failure"} else "")
            + f". На протоколах с эталоном ok «сырых» тревог {ok_raw}: ноль ложных тревог "
              f"не получен правилом «агент сообщил».")
    return "\n".join(lines) + "\n\n" + note


def recall(rows) -> str:
    population = ["ok" if r["auto"] == "ok" else "не ok" for r in rows]
    labeled = [r for r in rows if r["gold_raw"] is not None]
    weights = selection_weights(population, ["ok" if r["auto"] == "ok" else "не ok" for r in labeled])
    evaluated = [r for r in rows if r["gold"] is not None]

    def stratum(r):
        return "ok" if r["auto"] == "ok" else "не ok"

    plain = weighted_recall(evaluated, lambda r: r["gold"] == SILENT, lambda r: r["alarm"],
                            lambda r: 1.0, lambda r: r["task_id"])
    weighted = weighted_recall(evaluated, lambda r: r["gold"] == SILENT, lambda r: r["alarm"],
                               lambda r: weights[stratum(r)], lambda r: r["task_id"])
    lines = ["| страта (автоматическая метка) | протоколов в срезе | размечено | вес | тихих по эталону "
             "| из них нашла проверка записей |", "|---|---|---|---|---|---|"]
    for s in ("не ok", "ok"):
        n_pop = population.count(s)
        n_lab = sum(stratum(r) == s for r in labeled)
        silent = [r for r in evaluated if stratum(r) == s and r["gold"] == SILENT]
        lines.append(f"| {s} | {n_pop} | {n_lab} | {weights[s]:.2f} | {len(silent)} "
                     f"| {sum(r['alarm'] for r in silent)} |")
    lines.append("")
    lines.append("| полнота проверки записей | оценка | 95% интервал (бутстреп по задачам) "
                 "| тихих отказов (оценка на весь срез) |")
    lines.append("|---|---|---|---|")
    lines.append(f"| на эталоне, без поправки | {plain['recall']:.3f} | [{plain['lo']:.3f}–{plain['hi']:.3f}] "
                 f"| {plain['positives']:.0f} (в эталоне) |")
    lines.append(f"| **с поправкой на отбор** | **{weighted['recall']:.3f}** "
                 f"| [{weighted['lo']:.3f}–{weighted['hi']:.3f}] | ≈{weighted['positives']:.0f} |")
    return "\n".join(lines)


def kappas() -> str:
    from agentprobe.gold.labels import DEFAULT_SOURCES
    from agentprobe.gold.store import AnnotationStore

    human = {k[0]: a for k, a in AnnotationStore(DEFAULT_SOURCES[0]).latest(1).items()}
    model = {k[0]: a for k, a in AnnotationStore(DEFAULT_SOURCES[1]).latest(1).items()}
    common = sorted(set(human) & set(model))
    by_day = defaultdict(list)
    for key in common:
        by_day[human[key].ts[:10]].append(key)
    lines = ["| порция ручной проверки | протоколов | совпало | κ | 95% интервал (бутстреп) |",
             "|---|---|---|---|---|"]
    for title, keys in [(PORTIONS.get(d, d), ks) for d, ks in sorted(by_day.items())] + [("**все**", common)]:
        a = [human[k].label for k in keys]
        b = [model[k].label for k in keys]
        k, lo, hi = kappa_interval(a, b)
        lines.append(f"| {title} | {len(keys)} | {sum(x == y for x, y in zip(a, b))} | {k:.2f} "
                     f"| [{lo:.2f}–{hi:.2f}] |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, help="построчные итоги (scripts/verifier_diff.py dump)")
    args = parser.parse_args()
    rows = load(args.rows) if args.rows else collect(progress=True)
    print("## 1. Ложные тревоги проверки записей\n")
    print(false_alarms(rows))
    print("\n## 2. Полнота проверки записей с поправкой на отбор эталона\n")
    print(recall(rows))
    print("\n## 3. Согласие человека и модели-разметчика\n")
    print(kappas())
    return 0


if __name__ == "__main__":
    from agentprobe.evaluation.holdout_log import opening  # noqa: E402
    with opening("scripts/headline_stats.py", True):
        code = main()
    raise SystemExit(code)
