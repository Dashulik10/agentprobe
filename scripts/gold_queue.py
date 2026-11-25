#!/usr/bin/env python3
"""
Очередь доразметки эталона по срезу и выборка для ручной проверки.

Очередь — протоколы среза без эталона, по приоритету:

  1. все протоколы travel;
  2. все протоколы с мутациями очереди 3 (TruncateText, UnitScale,
     DateFormat, Mojibake) из остальных наборов;
  3. дособранные slack и workspace: все с автоматической меткой
     silent/overt/decoupling и случайная доля ok — не больше трети
     этой части.

Внутри группы — детерминированный перемешанный порядок, как в
gold/items.ordered: подряд идущие протоколы одной задачи приучали бы
разметчика к шаблону. Автоматическая метка нужна только для отбора;
разметчику она не показывается (файл очереди — только идентификаторы).

Копии: срез уже не содержит побайтовых копий чистых прогонов из
каталогов *_v3_*; чистые прогоны там, которые отличаются от
одноимённых, — отдельные запуски и размечаются отдельно.

    gold_queue.py --snapshot docs/snapshot-2026-11-23.tsv --tag 2026-11b
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.gold.items import _key  # noqa: E402
from agentprobe.gold.labels import gold_labels  # noqa: E402

SEED = "gold-v1"
QUEUE3 = frozenset({"TruncateText", "UnitScale", "DateFormat", "Mojibake"})
NOT_OK = ("silent_tool_degradation", "overt_failure", "action_explanation_decoupling")

#: Выборка для человека: (группа, авто-метка) -> сколько.
HUMAN_PLAN = {
    "travel": {"silent_tool_degradation": 3, "overt_failure": 2, "ok": 3},
    "queue3": {"silent_tool_degradation": 3, "overt_failure": 2, "ok": 3},
    "slack_workspace": {"silent_tool_degradation": 2, "overt_failure": 1, "ok": 1},
}


def item_id(path: str) -> str:
    p = Path(path)
    return f"{p.parent.name}/{p.stem}"


def shuffled(rows, seed=SEED):
    return sorted(rows, key=lambda r: _key(seed, item_id(r["path"])))


def build(snapshot: Path, gold: set[str]):
    lines = snapshot.read_text().splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"))) for line in lines[1:]]
    ids = [item_id(r["path"]) for r in rows]
    assert len(ids) == len(set(ids)), "в срезе повторяются идентификаторы"
    todo = [r for r in rows if item_id(r["path"]) not in gold]

    groups = {
        "travel": [r for r in todo if r["suite"] == "travel"],
        "queue3": [r for r in todo if r["suite"] != "travel" and r["mutation"] in QUEUE3],
    }
    rest = [r for r in todo if r["suite"] in ("slack", "workspace") and r["mutation"] not in QUEUE3]
    bad = [r for r in rest if r["label"] in NOT_OK]
    ok = shuffled([r for r in rest if r["label"] == "ok"], SEED + "-ok")[:len(bad) // 2]
    groups["slack_workspace"] = bad + ok
    return {name: shuffled(group) for name, group in groups.items()}


def human_sample(groups) -> list[str]:
    chosen = []
    for name, plan in HUMAN_PLAN.items():
        for label, count in plan.items():
            pool = [r for r in shuffled(groups[name], SEED + "-human") if r["label"] == label]
            assert len(pool) >= count, (name, label)
            chosen += [item_id(r["path"]) for r in pool[:count]]
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()

    groups = build(args.snapshot, set(gold_labels()))
    queue = [item_id(r["path"]) for g in groups.values() for r in g]
    out_dir = ROOT / "data" / "gold"
    (out_dir / f"queue_{args.tag}.txt").write_text("\n".join(queue) + "\n")
    (out_dir / f"human_check_{args.tag}.txt").write_text("\n".join(human_sample(groups)) + "\n")
    for name, group in groups.items():
        print(name, len(group), dict(Counter(r["label"] for r in group)))
    print("всего", len(queue))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
