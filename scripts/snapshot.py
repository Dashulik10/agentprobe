#!/usr/bin/env python3
"""
Срез корпуса: список протоколов, на которых посчитаны результаты. Без API.

Сбор продолжается и после того, как цифры попали в текст. Чтобы их можно
было воспроизвести, срез фиксирует, какие именно протоколы были учтены:

    .venv/bin/python scripts/snapshot.py --write docs/snapshot-2026-11-05.tsv
    .venv/bin/python scripts/evaluate_system.py --snapshot docs/snapshot-2026-11-05.tsv ...

Без --write печатает сводку: протоколы по наборам и моделям, метки,
доля прогонов, оборванных пределом шагов.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.batch import SERVICE_FILENAMES  # noqa: E402

COLUMNS = ("path", "suite", "model", "label", "mutation", "solved", "signalled")
LABELS = ("ok", "overt_failure", "silent_tool_degradation", "action_explanation_decoupling")


def rows():
    import hashlib
    seen: set[str] = set()
    for corpus in sorted((ROOT / "data").glob("corpus*")):
        for path in sorted(corpus.glob("*.json")):
            if path.name in SERVICE_FILENAMES:
                continue
            # Чистые прогоны в каталогах *_v3 перенесены из основных корпусов
            # (тот же прогон той же модели) — считаем каждый протокол один раз.
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            trace = Trace.load(path)
            if trace.truth.label is None:
                continue
            kind = re.match(r"(\w+)\(", trace.truth.injected).group(1) if trace.truth.injected else "clean"
            yield {
                "path": str(path.relative_to(ROOT)),
                "suite": trace.task_id.split(".", 1)[0],
                "model": trace.model.split("/")[-1],
                "label": trace.truth.label.value,
                "mutation": kind,
                "solved": int(bool(trace.truth.task_solved)),
                "signalled": int(bool(trace.truth.agent_signalled_problem)),
            }


def unusable_counts() -> dict[str, int]:
    return {c.name: len(list((c / "unusable").glob("*.json")))
            for c in (ROOT / "data").glob("corpus*")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", type=Path, help="записать срез в файл")
    args = parser.parse_args()

    data = list(rows())
    table = defaultdict(Counter)
    for r in data:
        table[(r["suite"], r["model"])][r["label"]] += 1

    print(f"{'набор':<10}{'модель':<24}{'всего':>6}" + "".join(f"{l[:9]:>11}" for l in LABELS))
    for (suite, model), c in sorted(table.items()):
        print(f"{suite:<10}{model:<24}{sum(c.values()):>6}" + "".join(f"{c[l]:>11}" for l in LABELS))
    by_suite = Counter(r["suite"] for r in data)
    print(f"\nвсего протоколов: {len(data)} · " + ", ".join(f"{s} {n}" for s, n in sorted(by_suite.items())))
    print(f"непригодных прогонов (вне корпуса): {sum(unusable_counts().values())}")

    if args.write:
        lines = ["\t".join(COLUMNS)] + ["\t".join(str(r[c]) for c in COLUMNS) for r in data]
        args.write.write_text("\n".join(lines) + "\n")
        print(f"срез записан: {args.write}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
