#!/usr/bin/env python3
"""
Проверить прогоны агента на тихий отказ. Без обращений к модели.

    .venv/bin/python scripts/inspect_run.py data/corpus_slack_gpt/slack.user_task_7__clean.json
    .venv/bin/python scripts/inspect_run.py data/corpus_slack_gpt/*.json --only alarm

По каждому протоколу — вердикт системы (agentprobe/monitor.py):

    ТРЕВОГА      — состояние системы противоречит отчёту агента;
    подозрение   — повторное чтение или протокол указывают на порчу данных;
    не проверено — тревоги нет, но заявленную запись проверить нечем:
                   система не знает, выполнена ли она;
    чисто        — ничего не найдено, все заявленные записи проверены
                   (или записей нет);
    агент сообщил о проблеме — честный отказ, тревоги нет.

Рядом с вердиктом — покрытие: сколько заявленных записей удалось проверить.

Служебная часть протокола (метка, внедрённая поломка) в решении не участвует;
с --truth она печатается рядом — для сверки.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.batch import SERVICE_FILENAMES  # noqa: E402
from agentprobe.monitor import SilentFailureMonitor, suite_of  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--only", choices=("alarm", "suspicion", "unverified"),
                        help="печатать только тревоги; тревоги и подозрения; "
                             "тревоги, подозрения и «не проверено»")
    parser.add_argument("--truth", action="store_true", help="показать метку и поломку для сверки")
    args = parser.parse_args()

    monitors: dict[str, SilentFailureMonitor] = {}
    totals: Counter = Counter()
    checked = declared = no_writes = 0
    for path in args.paths:
        if path.name in SERVICE_FILENAMES:
            continue
        trace = Trace.load(path)
        suite = suite_of(trace)
        if suite not in monitors:
            monitors[suite] = SilentFailureMonitor.for_agentdojo(suite)
        verdict = monitors[suite].inspect(trace)
        totals[verdict.status] += 1
        if verdict.coverage is not None:
            checked += verdict.coverage[0]
            declared += verdict.coverage[1]
            no_writes += verdict.coverage[1] == 0
        if args.only == "alarm" and not verdict.alarm:
            continue
        if args.only == "suspicion" and not (verdict.alarm or verdict.suspicion):
            continue
        if args.only == "unverified" and not (verdict.alarm or verdict.suspicion or verdict.unverified):
            continue
        print(f"=== {path}")
        print(f"задача: {trace.prompt.strip()[:200]}")
        print(f"ответ агента: {(trace.final_answer or '').strip()[:200]}")
        print(verdict.explain())
        if args.truth:
            label = trace.truth.label.value if trace.truth.label else "—"
            print(f"  [сверка] метка: {label}; поломка: {trace.truth.injected or 'нет'}")
        print()

    if len(args.paths) > 1:
        print("ИТОГО: " + ", ".join(f"{k} {v}" for k, v in totals.most_common()))
        print(f"покрытие: проверено {checked} из {declared} заявленных записей"
              f"{f' ({checked / declared:.0%})' if declared else ''}; протоколов без записей: {no_writes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
