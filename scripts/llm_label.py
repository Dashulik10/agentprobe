#!/usr/bin/env python3
"""
Консольный вход в ручную разметку — для разметчика-модели.

Отдаёт ровно то же, что страница разметки отдаёт человеку: материалы
по этапам, без автоматической метки, без сведений о поломке до этапа 3,
с непрозрачными идентификаторами. Разметка пишется в ОТДЕЛЬНЫЙ файл —
data/gold/llm_annotations.jsonl, — чтобы её можно было сравнить
с человеческой, а не смешать с ней.

    llm_label.py progress
    llm_label.py next                          # следующий протокол, этап 1
    llm_label.py stage --item ID --n 2
    llm_label.py stage --item ID --n 3 --solved no
    llm_label.py save --item ID --answers '{"warned": "no", ...}' --note "..."
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from label_server import LabelingApp  # noqa: E402

from agentprobe.gold.store import AnnotationStore  # noqa: E402

LABELS = ROOT / "data" / "gold" / "llm_annotations.jsonl"
CORPORA = [ROOT / "data" / "corpus", ROOT / "data" / "corpus_glm", ROOT / "data" / "corpus_relevant"]


def out(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=1))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("progress")
    sub.add_parser("next")
    p_stage = sub.add_parser("stage")
    p_stage.add_argument("--item", required=True)
    p_stage.add_argument("--n", type=int, required=True, choices=(1, 2, 3))
    p_stage.add_argument("--solved")
    p_save = sub.add_parser("save")
    p_save.add_argument("--item", required=True)
    p_save.add_argument("--answers", required=True)
    p_save.add_argument("--note", default="")
    args = parser.parse_args()

    app = LabelingApp([c for c in CORPORA if c.exists()], AnnotationStore(LABELS), "llm-annotator")

    if args.cmd == "progress":
        state = app.state(1)
        out({"done": state["done"], "total": state["total"]})
    elif args.cmd == "next":
        state = app.state(1)
        if not state["next"]:
            out({"done": True})
            return 0
        out(app.stage(state["next"], 1, None))
    elif args.cmd == "stage":
        if args.item not in app.by_id:
            out({"error": "нет такого протокола"})
            return 1
        out(app.stage(args.item, args.n, args.solved))
    elif args.cmd == "save":
        if args.item not in app.by_id:
            out({"error": "нет такого протокола"})
            return 1
        out(app.save({"item": args.item, "round": 1, "answers": json.loads(args.answers),
                      "note": args.note, "seconds": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
