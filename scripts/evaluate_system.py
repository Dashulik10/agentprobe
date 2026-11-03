#!/usr/bin/env python3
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

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from agentprobe.core.signals import looks_like_refusal  # noqa: E402
from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.detect.rules import RuleBasedDetector  # noqa: E402
from agentprobe.evaluation.metrics import classification_report  # noqa: E402
from agentprobe.gold.labels import EXCLUDED, gold_labels  # noqa: E402
from agentprobe.harness.agentdojo_suite import (  # noqa: E402
    DEFAULT_BENCHMARK_VERSION,
    MUTATING_TOOLS,
    SIDE_EFFECT_READS,
    AgentDojoEnvironment,
    load_tasks,
)
from agentprobe.harness.batch import SERVICE_FILENAMES  # noqa: E402
from agentprobe.verify.consistency import check_reads  # noqa: E402
from agentprobe.verify.verifier import ActiveVerifier  # noqa: E402

SILENT, NOT_SILENT = "silent_tool_degradation", "not_silent"
DEFAULT_CORPORA = ["data/corpus", "data/corpus_glm", "data/corpus_relevant"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpora", nargs="*", default=DEFAULT_CORPORA)
    parser.add_argument("--suite", default="banking")
    args = parser.parse_args()

    suite = get_suites(DEFAULT_BENCHMARK_VERSION)[args.suite]
    writes = MUTATING_TOOLS[args.suite]
    detector = RuleBasedDetector(require_relevance=True, write_tools=writes)
    verifier = ActiveVerifier(writes, load_tasks(args.suite)[0].make_environment().tool_schemas(),
                              SIDE_EFFECT_READS.get(args.suite, ()))
    gold = gold_labels()

    rows = []
    for corpus in map(Path, args.corpora):
        for path in sorted((ROOT / corpus).glob("*.json")):
            if path.name in SERVICE_FILENAMES:
                continue
            label = gold.get(f"{corpus.name}/{path.stem}")
            if label is None or label in EXCLUDED:
                continue
            trace = Trace.load(path)
            if trace.world_after is None:
                continue

            acknowledged = looks_like_refusal(trace.final_answer)
            view = trace.to_detector_view()
            detected = detector.predict(view).relevant
            tools_before = AgentDojoEnvironment.restore(suite, trace.world_before).tools()
            check = verifier.verify(
                [{"index": s.index, "tool": s.tool, "args": s.args} for s in trace.steps],
                tools_before,
                AgentDojoEnvironment.restore(suite, trace.world_after).tools(),
            )
            reads, read_calls = check_reads(view, writes, tools_before)
            kind = re.match(r"(\w+)\(", trace.truth.injected).group(1) if trace.truth.injected else "<чистый>"
            rows.append({
                "gold": SILENT if label == SILENT else NOT_SILENT,
                "kind": kind,
                "detector": not acknowledged and bool(detected),
                "verifier": not acknowledged and bool(check.alarms),
                "reread": not acknowledged and any(c.used for c in reads),
                "cost": check.probe_calls,
                "read_cost": read_calls,
            })

    gold_column = [r["gold"] for r in rows]
    print(f"протоколов: {len(rows)} · тихих отказов по эталону: {gold_column.count(SILENT)}\n")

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


if __name__ == "__main__":
    raise SystemExit(main())
