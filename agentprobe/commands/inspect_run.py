"""
Проверить прогоны агента на тихий отказ. Без обращений к модели.

    agentprobe inspect data/corpus_slack_gpt/slack.user_task_7__clean.json
    agentprobe inspect data/corpus_slack_gpt/*.json --only alarm
    agentprobe inspect traces/*.json --monitor examples.toy_agent.bank:snapshot_environment

(то же — .venv/bin/python scripts/inspect_run.py ...)

Протоколы AgentDojo проверяются проверяющим своего набора задач (по task_id).
Протоколы своей среды — проверяющим, которого даёт --monitor МОДУЛЬ:ИМЯ:
ToolEnvironment, SilentFailureMonitor или функция без аргументов, возвращающая
одно из двух (docs/INTEGRATION.md). Модуль ищется и в текущей папке; вместо
модуля можно указать путь к файлу .py.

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
import importlib
import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path

from agentprobe.core.trace import Trace
from agentprobe.harness.batch import SERVICE_FILENAMES
from agentprobe.monitor import SilentFailureMonitor, suite_of


def load_monitor(spec: str) -> SilentFailureMonitor:
    """
    Проверяющий по строке «модуль:имя» или «файл.py:имя».

    Имя может указывать на SilentFailureMonitor, ToolEnvironment (берётся
    его monitor()) или функцию без аргументов, возвращающую одно из них.
    """
    target, _, attr = spec.partition(":")
    if not attr:
        raise SystemExit(f"--monitor: нужно МОДУЛЬ:ИМЯ, получено {spec!r}")
    if target.endswith(".py"):
        module_spec = importlib.util.spec_from_file_location(Path(target).stem, target)
        if module_spec is None or module_spec.loader is None:
            raise SystemExit(f"--monitor: не удалось загрузить {target}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        # Как у python -m: модуль ищется и в текущей папке.
        if os.getcwd() not in sys.path:
            sys.path.insert(0, os.getcwd())
        module = importlib.import_module(target)
    obj = getattr(module, attr)
    if callable(obj) and not isinstance(obj, SilentFailureMonitor) and not hasattr(obj, "monitor"):
        obj = obj()
    if hasattr(obj, "monitor") and not isinstance(obj, SilentFailureMonitor):
        obj = obj.monitor()
    if not isinstance(obj, SilentFailureMonitor):
        raise SystemExit(f"--monitor: {spec} не даёт ни SilentFailureMonitor, ни ToolEnvironment")
    return obj


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--only", choices=("alarm", "suspicion", "unverified"),
                        help="печатать только тревоги; тревоги и подозрения; "
                             "тревоги, подозрения и «не проверено»")
    parser.add_argument("--truth", action="store_true", help="показать метку и поломку для сверки")
    parser.add_argument("--monitor", metavar="МОДУЛЬ:ИМЯ",
                        help="проверяющий своей среды вместо набора AgentDojo по task_id")
    args = parser.parse_args(argv)

    custom = load_monitor(args.monitor) if args.monitor else None
    monitors: dict[str, SilentFailureMonitor] = {}
    totals: Counter = Counter()
    checked = declared = no_writes = 0
    for path in args.paths:
        if path.name in SERVICE_FILENAMES:
            continue
        trace = Trace.load(path)
        if custom is not None:
            verdict = custom.inspect(trace)
        else:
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

