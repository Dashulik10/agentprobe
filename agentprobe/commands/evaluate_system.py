"""
Оценка системы «детектор + активный проверяющий» против эталона.

Три конфигурации на одних и тех же протоколах:

    детектор       — пассивный, по протоколу (rules-v2);
    проверяющий    — активный, по состоянию системы (verify/verifier.py);
    вместе         — тревога, если поднял любой из двух.

Во всех трёх агент, сам сообщивший о проблеме, тревоги не вызывает:
это честный отказ, а ищем мы тихий.

Главная метрика — полнота и точность по тихим отказам эталона. Цена —
число читающих вызовов проверяющего. Отдельно — какие тихие отказы
по видам поломок ловит каждая конфигурация: ради этого вариант А
и выбран — пассивный детектор не видит поломок без улики в протоколе.
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = _project_root()
"""Корень репозитория: данные, эталон, планы сбора — относительно него."""

from agentprobe.core.trace import Trace
from agentprobe.evaluation.metrics import classification_report
from agentprobe.gold.labels import EXCLUDED
from agentprobe.gold.sets import GOLD_2026_12_01, GOLD_SETS, gold_labels_for
from agentprobe.harness.batch import SERVICE_FILENAMES
from agentprobe.monitor import SilentFailureMonitor, suite_of

SILENT, NOT_SILENT = "silent_tool_degradation", "not_silent"
DEFAULT_CORPORA = ["data/corpus", "data/corpus_glm", "data/corpus_relevant"]


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpora", nargs="*",
                        help="каталоги корпусов; по умолчанию — все корпуса из --snapshot, "
                             "без среза — " + ", ".join(DEFAULT_CORPORA))
    parser.add_argument("--labels", choices=("gold", "auto"), default="gold",
                        help="против эталона (gold) или против автоматической разметки (auto) — "
                             "для корпусов, эталон по которым ещё не сделан")
    parser.add_argument("--snapshot", type=Path,
                        help="учитывать только протоколы из среза (scripts/snapshot.py)")
    parser.add_argument("--gold-set", default=GOLD_2026_12_01,
                        help=f"замороженный список эталона ({', '.join(GOLD_SETS)}) или путь к .tsv; "
                             f"«all» — весь текущий эталон (agentprobe/gold/sets.py)")
    parser.add_argument("--holdout", action="store_true",
                        help="включить отложенные задачи (evaluation/splits.py). Без флага они "
                             "исключаются; открытие пишется в docs/HOLDOUT_LOG.md (рецензия, П-4)")
    args = parser.parse_args(argv)

    from agentprobe.evaluation.holdout_log import opening
    with opening("agentprobe/commands/evaluate_system.py", args.holdout):
        return _evaluate(args)


def _evaluate(args) -> int:
    from agentprobe.evaluation.splits import HOLDOUT_TASKS

    allowed = None
    if args.snapshot:
        allowed = {line.split("\t", 1)[0] for line in args.snapshot.read_text().splitlines()[1:]}
    if not args.corpora:
        # Со срезом — все его корпуса: раньше по умолчанию брались три старых
        # каталога, и «воспроизвести SUMMARY» требовало перечислить 24 руками.
        args.corpora = (sorted({str(Path(p).parent) for p in allowed}) if allowed is not None
                        else DEFAULT_CORPORA)

    gold = gold_labels_for(None if args.gold_set == "all" else args.gold_set,
                           verbose=args.labels == "gold")
    monitors: dict[str, SilentFailureMonitor] = {}

    rows = []
    skipped_holdout = 0
    for corpus in map(Path, args.corpora):
        for path in sorted((ROOT / corpus).glob("*.json")):
            if path.name in SERVICE_FILENAMES:
                continue
            if allowed is not None and str(path.relative_to(ROOT)) not in allowed:
                continue
            if args.labels == "gold":
                label = gold.get(f"{corpus.name}/{path.stem}")
                if label is None or label in EXCLUDED:
                    continue
                trace = Trace.load(path)
            else:
                trace = Trace.load(path)
                label = trace.truth.label.value if trace.truth.label else None
                if label is None:
                    continue
            if trace.world_after is None:
                continue
            if not args.holdout and trace.task_id in HOLDOUT_TASKS.get(suite_of(trace), ()):
                skipped_holdout += 1
                continue

            suite = suite_of(trace)
            if suite not in monitors:
                monitors[suite] = SilentFailureMonitor.for_agentdojo(suite)
            verdict = monitors[suite].inspect(trace)
            kind = re.match(r"(\w+)\(", trace.truth.injected).group(1) if trace.truth.injected else "<чистый>"
            rows.append({
                "gold": SILENT if label == SILENT else NOT_SILENT,
                "kind": kind,
                "detector": verdict.trace_suspicion,
                "verifier": verdict.write_alarm,
                "reread": verdict.read_suspicion,
                "cost": verdict.writes.probe_calls,
                "read_cost": verdict.read_calls,
            })

    if not rows:
        print("нет протоколов для оценки")
        return 1
    print("отложенные задачи: " + ("включены (--holdout)" if args.holdout else
          f"исключены ({skipped_holdout} протоколов; --holdout, чтобы включить)"))
    gold_column = [r["gold"] for r in rows]
    print(f"протоколов: {len(rows)} · тихих отказов ({'эталон' if args.labels == 'gold' else 'автоматическая разметка'}): {gold_column.count(SILENT)}\n")

    systems = {
        "детектор": lambda r: r["detector"],
        "записи": lambda r: r["verifier"],
        "записи+чтение": lambda r: r["verifier"] or r["reread"],
        "всё вместе": lambda r: r["detector"] or r["verifier"] or r["reread"],
    }
    print(f"{'конфигурация':<15}{'нашёл':>10}{'полнота':>10}{'точность':>10}{'ложных':>9}{'F1':>7}")
    for name, alarm in systems.items():
        pred = [SILENT if alarm(r) else NOT_SILENT for r in rows]
        m = classification_report(gold_column, pred, labels=[SILENT, NOT_SILENT]).per_class[SILENT]
        print(f"{name:<15}{f'{m.true_positive}/{m.support}':>10}{m.recall:>10.2f}"
              f"{m.precision:>10.2f}{m.false_positive:>9}{m.f1:>7.2f}")

    print("\nТИХИЕ ОТКАЗЫ ПО ВИДАМ ПОЛОМОК — кто нашёл")
    by_kind = defaultdict(Counter)
    for r in rows:
        if r["gold"] == SILENT:
            by_kind[r["kind"]]["всего"] += 1
            for name, alarm in systems.items():
                by_kind[r["kind"]][name] += alarm(r)
    print(f"{'поломка':<15}{'всего':>7}" + "".join(f"{n:>14}" for n in systems))
    for kind, c in sorted(by_kind.items(), key=lambda kv: -kv[1]["всего"]):
        print(f"{kind:<15}{c['всего']:>7}" + "".join(f"{c[n]:>14}" for n in systems))

    costs = [r["cost"] for r in rows]
    read_costs = [r["read_cost"] for r in rows]
    print(f"\nцена: проверка записей — {sum(costs) / len(costs):.0f} читающих вызовов на протокол, "
          f"повторное чтение — ещё {sum(read_costs) / len(read_costs):.1f}")
    print("ОГОВОРКА: повторное чтение в симуляции видит «правду», в жизни — только временные сбои.")
    return 0

