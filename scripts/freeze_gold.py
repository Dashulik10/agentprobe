#!/usr/bin/env python3
"""
Заморозить список эталона на дату результата (agentprobe/gold/sets.py).

    # эталон на 23.11 — файлы разметки на коммите ff5d6c0 (последний до пополнения)
    .venv/bin/python scripts/freeze_gold.py --rev ff5d6c0 --name gold-2026-11-23
    # текущий эталон
    .venv/bin/python scripts/freeze_gold.py --rev HEAD --name gold-2026-12-01

Метки на дату вычисляются тем же gold_labels(), что и в оценке, — из файлов
разметки, взятых из git на указанном коммите (человек важнее модели).
В список входят все размеченные протоколы, включая agent_error/unclear:
исключать их — дело скрипта оценки.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.gold.labels import DEFAULT_SOURCES, gold_labels  # noqa: E402
from agentprobe.gold.sets import set_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rev", required=True, help="коммит, на котором берутся файлы разметки")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        sources = []
        for source in DEFAULT_SOURCES:
            rel = Path(source).relative_to(ROOT)
            target = Path(tmp) / rel.name
            target.write_bytes(subprocess.run(["git", "show", f"{args.rev}:{rel}"], cwd=ROOT,
                                              check=True, capture_output=True).stdout)
            sources.append(target)
        labels = gold_labels(sources)

    commit = subprocess.run(["git", "rev-parse", "--short", args.rev], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    out = set_path(args.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write(f"key\tlabel_at_freeze\t# разметка на коммите {commit}\n")
        for key in sorted(labels):
            handle.write(f"{key}\t{labels[key]}\n")
    print(f"{out.relative_to(ROOT)}: {len(labels)} протоколов (разметка на {commit})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
