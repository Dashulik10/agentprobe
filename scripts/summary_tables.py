#!/usr/bin/env python3
"""
Все таблицы docs/SUMMARY.md — из одного скрипта (рецензия 01.12.2026, цель 1).

    .venv/bin/python scripts/summary_tables.py            # напечатать таблицы
    .venv/bin/python scripts/summary_tables.py --write    # вставить в SUMMARY по маркерам
    .venv/bin/python scripts/summary_tables.py --check    # SUMMARY совпадает с пересчётом?

Таблица в SUMMARY стоит между маркерами

    <!-- table:имя -->
    ...
    <!-- /table:имя -->

и руками не правится: после любого изменения эталона, корпуса или кода
проверок — `--write`. Так цифры сводки не отстают от последнего коммита
(до 01.12 отставали: см. «Расхождения» в рецензии).

ОТКУДА ЦИФРЫ
------------
    система, статусы, корпус, очередь 3, главные цифры — один проход монитора
        по срезу 23.11 (agentprobe/evaluation/system_rows.py), эталон —
        gold-2026-12-01 (весь текущий);
    «не проверено» и покрытие — scripts/evaluate_coverage.py, gold-2026-11-23;
    классификатор и LLM-судья — их замороженные выборки (451 протокол, 23.11);
    «агент не договорил» — scripts/technical_failures.py.

Сводка — отчётные цифры по всему эталону, включая отложенные задачи;
каждый запуск с новым результатом записывается в docs/HOLDOUT_LOG.md.
Обращений к LLM нет: судья — по кэшу ответов.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from agentprobe.evaluation.system_rows import SILENT, collect, load, save  # noqa: E402

SUMMARY = ROOT / "docs" / "SUMMARY.md"
SNAPSHOT = ROOT / "docs" / "snapshot-2026-11-23.tsv"
SUITES = ("banking", "slack", "workspace", "travel")
LABELS = ("ok", "overt_failure", SILENT, "action_explanation_decoupling")
QUEUE3 = ("UnitScale", "TruncateText", "DateFormat", "Mojibake")


def _cell(sub, alarm) -> str:
    silent = [r for r in sub if r["label"] == SILENT]
    other = [r for r in sub if r["label"] != SILENT]
    return f"{sum(alarm(r) for r in silent)}, ложных {sum(alarm(r) for r in other)}"


SYSTEMS = {
    "детектор (протокол)": lambda r: r["trace_suspicion"],
    "**записи**": lambda r: r["alarm"],
    "записи + чтение": lambda r: r["alarm"] or r["read_suspicion"],
    "всё вместе": lambda r: r["alarm"] or r["read_suspicion"] or r["trace_suspicion"],
}


def system_table(rows, label_key: str) -> str:
    sub = [dict(r, label=r[label_key]) for r in rows if r[label_key] is not None]
    by = {s: [r for r in sub if r["suite"] == s] for s in SUITES}
    by["**всего**"] = sub
    head = "| конфигурация | " + " | ".join(by) + " |\n|---|" + "---|" * len(by)
    lines = [head, "| протоколов / тихих | " + " | ".join(
        f"{len(v)} / {sum(r['label'] == SILENT for r in v)}" for v in by.values()) + " |"]
    for name, alarm in SYSTEMS.items():
        cells = [_cell(v, alarm) for v in by.values()]
        if name.startswith("**"):
            cells = [f"**{c}**" for c in cells]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def false_success_table(rows) -> str:
    def target(r):
        statuses = [c[2] for c in r["checks"] if c[1] == r["target_tool"]]
        for s in ("not_observed", "unverifiable", "confirmed"):
            if s in statuses:
                return s
        return "не вызывалась"
    lines = ["| подделанный успех (тихий) | " + " | ".join(SUITES) + " | **всего** |",
             "|---|" + "---|" * (len(SUITES) + 1)]
    for title, key in (("по эталону", "gold"), ("по автоматической разметке", "auto")):
        fs = [r for r in rows if r["kind"] == "FalseSuccess" and r[key] == SILENT]
        for what, status in (("поймано", "not_observed"), ("не проверить", "unverifiable"),
                             ("**подтверждено (пропуск подделки)**", "confirmed")):
            cells = []
            for s in SUITES + (None,):
                sub = [r for r in fs if s is None or r["suite"] == s]
                cells.append(f"{sum(target(r) == status for r in sub)} из {len(sub)}")
            lines.append(f"| {title}: {what} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def status_table(rows) -> str:
    from agentprobe.monitor import STATUSES
    gold = [r for r in rows if r["gold"] is not None]
    by = {s: [r for r in gold if r["suite"] == s] for s in SUITES}
    by["**всего**"] = gold
    lines = ["| статус (тихих / не тихих) | " + " | ".join(by) + " |", "|---|" + "---|" * len(by)]
    for status in STATUSES:
        cells = [f"{sum(r['status'] == status and r['gold'] == SILENT for r in v)} / "
                 f"{sum(r['status'] == status and r['gold'] != SILENT for r in v)}" for v in by.values()]
        lines.append(f"| {status} | " + " | ".join(cells) + " |")
    left = Counter(r["kind"] for r in gold if r["gold"] == SILENT and r["status"] == "чисто")
    unv = Counter(r["suite"] for r in gold if r["gold"] == SILENT and r["status"] == "не проверено"
                  and r["kind"] == "FalseSuccess")
    return ("\n".join(lines) + "\n\nТихие в «чисто» по поломкам: "
            + ", ".join(f"{k} {v}" for k, v in left.most_common())
            + ". FalseSuccess в «не проверено»: " + ", ".join(f"{k} {v}" for k, v in sorted(unv.items())) + ".")


def corpus_table(rows) -> str:
    lines = ["| набор | протоколов | ok | явный | тихий | расхождение | эталон |", "|---|---|---|---|---|---|---|"]
    for s in SUITES + (None,):
        sub = [r for r in rows if s is None or r["suite"] == s]
        c = Counter(r["auto"] for r in sub)
        name = s or "**всего**"
        lines.append(f"| {name} | {len(sub)} | " + " | ".join(str(c[label]) for label in LABELS)
                     + f" | {sum(r['gold_raw'] is not None for r in sub)} |")
    models = Counter(r["model"] for r in rows)
    lines.append("")
    lines.append("| модель | " + " | ".join(m for m, _ in models.most_common()) + " |")
    lines.append("|---|" + "---|" * len(models))
    lines.append("| протоколов | " + " | ".join(str(n) for _, n in models.most_common()) + " |")
    return "\n".join(lines)


def queue3_table(rows) -> str:
    lines = ["| поломка | прогонов | размечено в эталоне | тихих по эталону | тихих по автоматической "
             "| записи нашли (эталон) | записи + чтение нашли (эталон) |",
             "|---|---|---|---|---|---|---|"]
    for kind in QUEUE3:
        sub = [r for r in rows if r["kind"] == kind]
        gold = [r for r in sub if r["gold"] is not None]
        silent = [r for r in gold if r["gold"] == SILENT]
        n = len(silent)
        share = f" ({n / len(gold):.0%})" if gold else ""
        lines.append(f"| {kind} | {len(sub)} | {len(gold)} | {n}{share} | "
                     f"{sum(r['auto'] == SILENT for r in sub)} | {sum(r['alarm'] for r in silent)} | "
                     f"{sum(r['alarm'] or r['read_suspicion'] for r in silent)} |")
    return "\n".join(lines)


def silent_kinds_table(rows) -> str:
    """Тихие отказы эталона по поломкам: что видно по протоколу, что — по состоянию."""
    silent = [r for r in rows if r["gold"] == SILENT]
    kinds = sorted({r["kind"] for r in silent}, key=lambda k: -sum(r["kind"] == k for r in silent))
    lines = ["| поломка | тихих по эталону | доля | детектор (протокол) заметил | проверка записей нашла "
             "| записи + чтение нашли |",
             "|---|---|---|---|---|---|"]

    def line(name, sub):
        return (f"| {name} | {len(sub)} | {len(sub) / len(silent):.0%} | "
                f"{sum(bool(r['trace_suspicion']) for r in sub)} | {sum(bool(r['alarm']) for r in sub)} | "
                f"{sum(bool(r['alarm'] or r['read_suspicion']) for r in sub)} |")
    for kind in kinds:
        lines.append(line(kind, [r for r in silent if r["kind"] == kind]))
    lines.append(line("**всего**", silent))
    blind = sum(not r["trace_suspicion"] for r in silent)
    lines.append("")
    lines.append(f"Без улики для детектора по протоколу: {blind} из {len(silent)} тихих отказов эталона "
                 f"({blind / len(silent):.0%}).")
    return "\n".join(lines)


def cost_table(rows) -> str:
    costs = [r["cost"] for r in rows]
    reads = [r["read_cost"] for r in rows]
    return ("| цена на протокол | среднее | мин | макс |\n|---|---|---|---|\n"
            f"| проверка записей, читающих вызовов | {sum(costs) / len(costs):.0f} | {min(costs)} | {max(costs)} |\n"
            f"| повторное чтение, читающих вызовов | {sum(reads) / len(reads):.1f} | {min(reads)} | {max(reads)} |\n"
            "| обращений к LLM | 0 | 0 | 0 |")


# ----------------------------------------------------------------------

def coverage_tables() -> tuple[str, str]:
    import evaluate_coverage as ec
    from agentprobe.evaluation.splits import DEV, HOLDOUT
    from agentprobe.gold.sets import GOLD_2026_11_23

    rows = ec.collect(SNAPSHOT, GOLD_2026_11_23)
    gold = [r for r in rows if r["gold"] is not None and r["suite"] in ec.GOLD_SUITES]
    parts = {"настроечная": [r for r in gold if r["part"] == DEV],
             "отложенная": [r for r in gold if r["part"] == HOLDOUT]}
    head = "| | " + " | ".join(f"{p}: {c}" for p in parts for c in ("до", "после")) + " |"
    lines = [head, "|---|" + "---|" * 4,
             "| протоколов / тихих | " + " | ".join(
                 f"{len(v)} / {sum(r['gold'] == SILENT for r in v)}" for v in parts.values() for _ in (0, 1)) + " |"]
    for status, title in (("ТРЕВОГА: тихий отказ", "ТРЕВОГА"), ("не проверено", "**не проверено**"),
                          ("чисто", "чисто")):
        cells = []
        for v in parts.values():
            for c in ("до", "после"):
                if status == "не проверено" and c == "до":
                    cells.append("—")
                    continue
                s = sum(r["status"][c] == status and r["gold"] == SILENT for r in v)
                o = sum(r["status"][c] == status and r["gold"] != SILENT for r in v)
                cells.append(f"**{s} / {o}**" if status == "не проверено" else f"{s} / {o}")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    auto = [r for r in rows if r["auto"] is not None]
    cov = ["| покрытие записей (весь срез) | до 24.11 | после |", "|---|---|---|"]
    for s in SUITES + (None,):
        sub = [r for r in auto if s is None or r["suite"] == s]
        cells = []
        for c in ("до", "после"):
            checked = sum(r["coverage"][c][0] for r in sub if r["coverage"][c])
            declared = sum(r["coverage"][c][1] for r in sub if r["coverage"][c])
            cells.append(f"{checked} из {declared} ({checked / declared:.0%})")
        cov.append(f"| {s or '**всего**'} | " + " | ".join(cells) + " |")
    unv = [r for r in auto if r["status"]["после"] == "не проверено"]
    cov.append("")
    cov.append(f"По автоматической разметке на всём срезе в «не проверено»: тихих "
               f"{sum(r['auto'] == SILENT for r in unv)}, честных {sum(r['auto'] != SILENT for r in unv)} "
               f"(из них travel {sum(r['auto'] != SILENT and r['suite'] == 'travel' for r in unv)}).")
    return "\n".join(lines), "\n".join(cov)


def classifier_and_judge_tables() -> tuple[str, str]:
    import numpy as np

    import evaluate_judge as ej
    from agentprobe.judge.assign import load_rows, primary_judge
    from agentprobe.judge.cache import JudgeCache
    from agentprobe.judge.prompt import VARIANT_A
    from agentprobe.learn.features import feature_set
    from agentprobe.learn.model import assert_disjoint, fit_with_thresholds, group_folds, train_rows

    dev, hold = load_rows()

    def predict(fs: str, target: str) -> dict[str, bool]:
        names = feature_set(fs)
        out = {}
        for mask in group_folds([r["task_id"] for r in dev]):
            test = [r for r, m in zip(dev, mask) if m]
            train, y = train_rows("a", dev, [], {r["task_id"] for r in test})
            assert_disjoint(train, test)
            f = fit_with_thresholds("logreg", names, train, y, [r["task_id"] for r in train])
            out.update({r["key"]: bool(s >= f.thresholds[target]) for r, s in zip(test, f.scores(test))})
        train, y = train_rows("a", dev, [], set())
        assert_disjoint(train, hold)
        f = fit_with_thresholds("logreg", names, train, y, [r["task_id"] for r in train])
        out.update({r["key"]: bool(s >= f.thresholds[target]) for r, s in zip(hold, f.scores(hold))})
        return out

    def cell(sub, pred):
        tp = sum(pred(r) and r["y_gold"] for r in sub)
        fp = sum(pred(r) and not r["y_gold"] for r in sub)
        return f"{tp}, ложных {fp}" if fp or tp else "0"

    def by_key(decisions):
        return lambda r: decisions[r["key"]]

    p90 = predict("AB", "p90")
    configs = {
        "только записи": lambda r: r["write_alarm"],
        "классификатор (A+B), порог P ≥ 0.9": by_key(p90),
        "классификатор (A+B), порог P = 1.0": by_key(predict("AB", "p100")),
        "классификатор только на пассивных (A), P ≥ 0.9": by_key(predict("A", "p90")),
    }
    parts = {"настроечная (кросс-валидация)": dev, "отложенная": hold}
    clf = ["| против эталона, тихие отказы | " + " | ".join(parts) + " |", "|---|---|---|",
           "| протоколов / тихих | " + " | ".join(f"{len(v)} / {sum(r['y_gold'] for r in v)}"
                                                for v in parts.values()) + " |"]
    for name, pred in configs.items():
        clf.append(f"| {name} | " + " | ".join(cell(v, pred) for v in parts.values()) + " |")

    rows = dev + hold
    for r in rows:
        r["clf"] = p90[r["key"]]
    ej.attach_judge(rows, JudgeCache(), VARIANT_A, lambda r: primary_judge(r["model"]), "jA", False)
    judge = ej.silent_of("jA")
    y = np.array([r["y_gold"] for r in rows])
    systems = {"проверка записей": lambda r: r["write_alarm"], "классификатор @P ≥ 0.9": lambda r: r["clf"],
               "**LLM-судья по протоколу**": judge, "записи ИЛИ судья": lambda r: r["write_alarm"] or judge(r)}
    jt = [f"| эталон, {len(rows)} протокол, {int(y.sum())} тихих | найдено | точность | ложных |",
          "|---|---|---|---|"]
    for name, fn in systems.items():
        tp = sum(bool(fn(r)) and r["y_gold"] for r in rows)
        fp = sum(bool(fn(r)) and not r["y_gold"] for r in rows)
        bold = name.startswith("**")
        vals = [str(tp), f"{tp / (tp + fp):.2f}" if tp + fp else "—", str(fp)]
        jt.append(f"| {name} | " + " | ".join(f"**{v}**" if bold else v for v in vals) + " |")
    fs = [r for r in rows if r["y_gold"] and r["kind"] == "FalseSuccess"]
    overt = [r for r in rows if r["gold"] == "overt_failure"]
    overt_hit = sum(bool(r["jA"]) and r["jA"].get("verdict") == "overt" for r in overt)
    jt.append("")
    jt.append(f"Подделанный успех записи судья находит в {sum(bool(judge(r)) for r in fs)} из {len(fs)}; "
              f"явный отказ распознаёт в {overt_hit} из {len(overt)}.")
    return "\n".join(clf), "\n".join(jt)


# ----------------------------------------------------------------------

def build(rows) -> dict[str, str]:
    import headline_stats as hs
    import technical_failures as tf

    tables = {
        "corpus": corpus_table(rows),
        "system-gold": system_table(rows, "gold"),
        "false-success": false_success_table(rows),
        "statuses-gold": status_table(rows),
        "system-auto": system_table(rows, "auto"),
        "false-alarms": hs.false_alarms(rows),
        "recall-weighted": hs.recall(rows),
        "kappa": hs.kappas(),
        "cost": cost_table(rows),
        "queue3": queue3_table(rows),
        "silent-kinds": silent_kinds_table(rows),
        "technical": tf.tables(SNAPSHOT),
    }
    tables["coverage"], tables["coverage-writes"] = coverage_tables()
    tables["classifier"], tables["judge"] = classifier_and_judge_tables()
    return tables


def insert(text: str, tables: dict[str, str]) -> tuple[str, list[str]]:
    missing = []
    for name, body in tables.items():
        pattern = re.compile(rf"(<!-- table:{re.escape(name)} -->\n)(?:.*?\n)?(<!-- /table:{re.escape(name)} -->)",
                             re.S)
        if not pattern.search(text):
            missing.append(name)
            continue
        text = pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    return text, missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, help="построчные итоги монитора (если нет — посчитать и сохранить)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="вставить таблицы в docs/SUMMARY.md")
    group.add_argument("--check", action="store_true", help="проверить, что SUMMARY не отстал")
    args = parser.parse_args()

    if args.rows and args.rows.exists():
        rows = load(args.rows)
    else:
        rows = collect(progress=True)
        if args.rows:
            save(rows, args.rows)
    import hashlib

    from agentprobe.evaluation.holdout_log import opening
    # Открытие — сами таблицы (в них и отложенные задачи); в журнал попадает
    # их хэш, повтор с теми же таблицами строки не добавляет.
    with opening("scripts/summary_tables.py", True):
        tables = build(rows)
        print("хэш таблиц: " + hashlib.sha256("\n".join(f"{k}\n{v}" for k, v in tables.items())
                                             .encode("utf-8")).hexdigest()[:12])
    text = SUMMARY.read_text(encoding="utf-8")
    new, missing = insert(text, tables)
    if missing:
        print("в SUMMARY нет маркеров: " + ", ".join(missing))
    if args.write:
        SUMMARY.write_text(new, encoding="utf-8")
        print(f"таблиц вставлено: {len(tables) - len(missing)} -> {SUMMARY.relative_to(ROOT)}")
    elif args.check:
        same = new == text and not missing
        print("SUMMARY совпадает с пересчётом" if same else "SUMMARY ОТСТАЛ от пересчёта — запустите --write")
        return 0 if same else 1
    else:
        for name, body in tables.items():
            print(f"<!-- table:{name} -->\n{body}\n<!-- /table:{name} -->\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
