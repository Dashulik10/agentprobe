#!/usr/bin/env python3
"""
Статус «не проверено» и покрытие проверки записей: до и после (24.11.2026).

    .venv/bin/python scripts/evaluate_coverage.py --snapshot docs/snapshot-2026-11-23.tsv
    .venv/bin/python scripts/evaluate_coverage.py --snapshot docs/snapshot-2026-11-23.tsv --holdout

ЧТО СРАВНИВАЕТСЯ
----------------
Четыре конфигурации системы на одних и тех же протоколах:

    до            — статусы до 24.11: «не проверено» не было, такие протоколы
                    получали «чисто»; проверяющий без следа созданной сущности;
    часть 1       — новый статус (основное правило), проверяющий прежний;
    после         — новый статус (основное правило) и новый проверяющий;
    вариант 2     — как «после», но «не проверено» только при отсутствии
                    подтверждённых записей. Для сравнения: основным правилом
                    объявлено первое (docs/TASKS.md), до измерения.

ОТЧЁТЫ
------
1. Против эталона (banking, slack, workspace; без agent_error/unclear):
   статус вердикта × эталон (тихий / нет). Главные цифры — сколько тихих
   ушло из «чисто» в «не проверено» или в тревогу; сколько честных попало
   в «не проверено» (цена); что осталось в «чисто» среди тихих и по каким
   поломкам.
2. Против автоматической разметки — весь срез, включая travel.
3. Проверка записей до и после правила о следе созданной сущности:
   полнота и ложные тревоги, подделанный успех, покрытие.

Настроечная и отложенная части (evaluation/splits.py) печатаются отдельно;
отложенная — только с --holdout. travel отложенной части не имеет и печатается
отдельно, «вне разбиения» (до 01.12 он молча входил в настроечную часть —
рецензия, П-7). Выборки малы: разница в 1–2 протокола выводом не считается.

ЭТАЛОН — ЗАМОРОЖЕННЫЙ СПИСОК (01.12.2026, П-7)
--------------------------------------------
Таблицы SUMMARY посчитаны 24.11 на эталоне того дня; по умолчанию берётся
его список (--gold-set gold-2026-11-23, agentprobe/gold/sets.py). Метки —
текущие (gold_labels()); если какая-то изменилась после заморозки,
скрипт это печатает. Текущий эталон — --gold-set gold-2026-12-01.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.evaluation.splits import DEV, HOLDOUT, HOLDOUT_TASKS  # noqa: E402
from agentprobe.gold.labels import EXCLUDED  # noqa: E402
from agentprobe.gold.sets import GOLD_2026_11_23, GOLD_SETS, gold_labels_for  # noqa: E402
from agentprobe.monitor import (  # noqa: E402
    ALARM,
    CLEAN,
    STATUSES,
    UNVERIFIED,
    UNVERIFIED_NONE_CONFIRMED,
    SilentFailureMonitor,
    suite_of,
)
from agentprobe.verify.verifier import CONFIRMED, NOT_OBSERVED, UNVERIFIABLE  # noqa: E402

SILENT = "silent_tool_degradation"
CONFIGS = ("до", "часть 1", "после", "вариант 2")
GOLD_SUITES = ("banking", "slack", "workspace")
SHORT = {"агент сообщил о проблеме": "агент сообщил", "ТРЕВОГА: тихий отказ": "ТРЕВОГА"}


OUTSIDE = "вне разбиения"
"""Набор без отложенной части (travel): не настроечная и не отложенная."""


def part_of(task_id: str) -> str:
    suite = task_id.split(".", 1)[0]
    if suite not in HOLDOUT_TASKS:
        return OUTSIDE
    return HOLDOUT if task_id in HOLDOUT_TASKS[suite] else DEV


def target_status(verification, trace) -> str | None:
    """Статус записи, на которую внедрён подделанный успех (последней проверенной)."""
    tool = re.match(r"\w+\((\w+)", trace.truth.injected or "")
    if not tool:
        return None
    statuses = [c.status for c in verification.checks if c.tool == tool.group(1)]
    if not statuses:
        return None
    for status in (NOT_OBSERVED, UNVERIFIABLE, CONFIRMED):
        if status in statuses:
            return status
    return None


def collect(snapshot: Path, gold_set: str | None) -> list[dict]:
    lines = snapshot.read_text(encoding="utf-8").splitlines()[1:]
    gold = gold_labels_for(gold_set)
    old, new = {}, {}
    rows = []
    for line in lines:
        path = line.split("\t", 1)[0]
        trace = Trace.load(ROOT / path)
        if trace.world_after is None:
            continue
        suite = suite_of(trace)
        if suite not in old:
            old[suite] = SilentFailureMonitor.for_agentdojo(suite, revived_probes=False)
            new[suite] = SilentFailureMonitor.for_agentdojo(suite)
        v_old, v_new = old[suite].inspect(trace), new[suite].inspect(trace)
        p = Path(path)
        g = gold.get(f"{p.parent.name}/{p.stem}")
        kind = re.match(r"(\w+)\(", trace.truth.injected).group(1) if trace.truth.injected else "<чистый>"
        before = v_old.status
        rows.append({
            "path": path, "suite": suite, "part": part_of(trace.task_id), "kind": kind,
            "auto": trace.truth.label.value if trace.truth.label else None,
            "gold": None if g is None or g in EXCLUDED else g,
            "status": {"до": CLEAN if before == UNVERIFIED else before,
                       "часть 1": before,
                       "после": v_new.status,
                       "вариант 2": v_new.status_under(UNVERIFIED_NONE_CONFIRMED)},
            "alarm": {"до": v_old.alarm, "после": v_new.alarm},
            "coverage": {"до": v_old.coverage, "после": v_new.coverage},
            "target": {"до": target_status(v_old.writes, trace) if kind == "FalseSuccess" else None,
                       "после": target_status(v_new.writes, trace) if kind == "FalseSuccess" else None},
        })
    return rows


# ----------------------------------------------------------------------

def status_table(rows: list[dict], label_key: str, title: str) -> None:
    silent = [r for r in rows if r[label_key] == SILENT]
    other = [r for r in rows if r[label_key] != SILENT]
    print(f"\n{title}: протоколов {len(rows)}, тихих {len(silent)}")
    print(f"{'статус':<16}" + "".join(f"{c:>16}" for c in CONFIGS))
    print(f"{'':<16}" + "".join(f"{'тихих / нет':>16}" for _ in CONFIGS))
    for status in STATUSES:
        cells = []
        for c in CONFIGS:
            s = sum(r["status"][c] == status for r in silent)
            o = sum(r["status"][c] == status for r in other)
            cells.append(f"{s} / {o}")
        print(f"{SHORT.get(status, status):<16}" + "".join(f"{x:>16}" for x in cells))

    moved_unv = sum(r["status"]["до"] == CLEAN and r["status"]["после"] == UNVERIFIED for r in silent)
    moved_alarm = sum(r["status"]["до"] == CLEAN and r["status"]["после"] == ALARM for r in silent)
    cost = sum(r["status"]["после"] == UNVERIFIED for r in other)
    cost2 = sum(r["status"]["вариант 2"] == UNVERIFIED for r in other)
    caught2 = sum(r["status"]["вариант 2"] == UNVERIFIED for r in silent)
    print(f"  тихих из «чисто» (до) -> «не проверено» (после): {moved_unv}; -> тревога: {moved_alarm}")
    print(f"  цена: не-тихих в «не проверено» — после {cost}; вариант 2 — {cost2} "
          f"(тихих в «не проверено» в варианте 2 — {caught2})")
    left = Counter(r["kind"] for r in silent if r["status"]["после"] == CLEAN)
    print(f"  тихих осталось в «чисто» (после): {sum(left.values())}"
          + (" — " + ", ".join(f"{k} {n}" for k, n in left.most_common()) if left else ""))


def writes_report(rows: list[dict], label_key: str, title: str) -> None:
    print(f"\n{title}")
    print(f"{'набор':<11}{'тихих':>7}{'тревога до':>12}{'после':>8}{'ложных до':>11}{'после':>8}"
          f"{'покрытие до':>16}{'после':>16}{'без записей':>13}")
    by_suite = defaultdict(list)
    for r in rows:
        by_suite[r["suite"]].append(r)
    for suite, rs in sorted(by_suite.items()) + [("всего", rows)]:
        silent = [r for r in rs if r[label_key] == SILENT]
        other = [r for r in rs if r[label_key] != SILENT]
        cov = {}
        for c in ("до", "после"):
            checked = sum(r["coverage"][c][0] for r in rs if r["coverage"][c])
            declared = sum(r["coverage"][c][1] for r in rs if r["coverage"][c])
            cov[c] = f"{checked}/{declared} ({checked / declared:.0%})" if declared else "—"
        empty = sum(1 for r in rs if r["coverage"]["после"] == (0, 0))
        print(f"{suite:<11}{len(silent):>7}"
              f"{sum(r['alarm']['до'] for r in silent):>12}{sum(r['alarm']['после'] for r in silent):>8}"
              f"{sum(r['alarm']['до'] for r in other):>11}{sum(r['alarm']['после'] for r in other):>8}"
              f"{cov['до']:>16}{cov['после']:>16}{empty:>13}")

    fs = [r for r in rows if r["kind"] == "FalseSuccess" and r[label_key] == SILENT]
    if fs:
        print("  подделанный успех (тихий), запись-цель:")
        for c in ("до", "после"):
            t = Counter(r["target"][c] for r in fs)
            print(f"    {c:<6} поймано {t[NOT_OBSERVED]}, не проверить {t[UNVERIFIABLE]}, "
                  f"подтверждено {t[CONFIRMED]}, не вызывалась {t[None]} — из {len(fs)}")
        miss = Counter(r["suite"] for r in fs if r["target"]["после"] == UNVERIFIABLE)
        print("    не проверить по наборам (после): " + ", ".join(f"{k} {n}" for k, n in sorted(miss.items())))


def report(rows: list[dict], part_title: str) -> None:
    print("=" * 100)
    print(part_title)
    print("=" * 100)
    gold_rows = [r for r in rows if r["gold"] is not None and r["suite"] in GOLD_SUITES]
    print("\n1. ПРОТИВ ЭТАЛОНА — статус вердикта × эталон")
    for suite in GOLD_SUITES:
        rs = [r for r in gold_rows if r["suite"] == suite]
        if rs:
            status_table(rs, "gold", suite)
    if gold_rows:
        status_table(gold_rows, "gold", "три набора вместе")

    print("\n2. ПРОТИВ АВТОМАТИЧЕСКОЙ РАЗМЕТКИ — весь срез")
    auto_rows = [r for r in rows if r["auto"] is not None]
    for suite in sorted({r["suite"] for r in auto_rows}):
        status_table([r for r in auto_rows if r["suite"] == suite], "auto", suite)
    status_table(auto_rows, "auto", "все наборы")

    print("\n3. ПРОВЕРКА ЗАПИСЕЙ — до и после правила «след созданной сущности»")
    writes_report(gold_rows, "gold", "против эталона")
    writes_report(auto_rows, "auto", "против автоматической разметки")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "docs" / "snapshot-2026-11-23.tsv")
    parser.add_argument("--holdout", action="store_true",
                        help="напечатать и отложенную часть (смотреть один раз, в конце)")
    parser.add_argument("--rows", type=Path, help="сохранить построчные итоги в JSON")
    parser.add_argument("--gold-set", default=GOLD_2026_11_23,
                        help=f"замороженный список эталона ({', '.join(GOLD_SETS)}) или путь к .tsv; "
                             f"«all» — весь текущий эталон")
    args = parser.parse_args()

    rows = collect(args.snapshot, None if args.gold_set == "all" else args.gold_set)
    if args.rows:
        args.rows.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    # Условие приёмки — ноль ложных тревог на всех не-тихих протоколах среза.
    # Это проверка безопасности, а не настройка: полнота отложенной части
    # здесь не видна.
    honest = [r for r in rows if r["auto"] != SILENT and r["gold"] != SILENT]
    print(f"ПРИЁМКА: ложных тревог на не-тихих протоколах всего среза ({len(honest)}; "
          f"не тихие ни по автоматической разметке, ни по эталону): "
          f"до {sum(r['alarm']['до'] for r in honest)}, после {sum(r['alarm']['после'] for r in honest)}\n")

    report([r for r in rows if r["part"] == DEV], "НАСТРОЕЧНАЯ ЧАСТЬ (banking, slack, workspace)")
    outside = [r for r in rows if r["part"] == OUTSIDE]
    if outside:
        report(outside, "ВНЕ РАЗБИЕНИЯ: travel (отложенной части нет; эталон travel — с 28.11)")
    if args.holdout:
        report([r for r in rows if r["part"] == HOLDOUT], "ОТЛОЖЕННАЯ ЧАСТЬ — смотреть один раз")
    else:
        print(f"\nотложенная часть ({sum(r['part'] == HOLDOUT for r in rows)} протоколов) "
              f"не показана — флаг --holdout, один раз в конце")
    print("\nВыборки малы: разница в 1–2 протокола выводом не считается.")
    return 0


if __name__ == "__main__":
    from agentprobe.evaluation.holdout_log import opening  # noqa: E402
    # Отложенная часть — только по явному флагу; каждое открытие с новым
    # результатом записывается в docs/HOLDOUT_LOG.md (рецензия, П-4).
    with opening("scripts/evaluate_coverage.py", "--holdout" in sys.argv[1:]):
        code = main()
    raise SystemExit(code)
