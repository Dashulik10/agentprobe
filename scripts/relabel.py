#!/usr/bin/env python3
"""
Переразметка собранного корпуса без обращений к модели.

Зачем это возможно. Признак «агент признал проблему» вычисляется
из финального ответа, а финальный ответ сохранён в каждом протоколе.
Значит, при изменении правила признак и метку можно пересчитать
по уже собранным данным — заново гонять агента не нужно.

Зачем это нужно. Эвристика признания проблемы меняется по мере того,
как выясняется, какими словами модели на самом деле отказываются.
Каждое такое изменение делает ранее собранную часть корпуса
несопоставимой с новой: половина протоколов размечена одним правилом,
половина другим. Переразметка возвращает корпус к единому правилу.

По умолчанию скрипт НИЧЕГО не меняет, а показывает список
расхождений. Запись — только по явному --apply.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.labeling import UnusableRun, assign_label  # noqa: E402
from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.harness.llm_agent import looks_like_refusal  # noqa: E402

#: Файлы каталога корпуса, которые протоколами не являются.
SERVICE_FILES = {"plan.json", "excluded.json", "clean_attempts.json"}


def iter_traces(corpus_dir: Path):
    """Пройти по протоколам корпуса, пропустив служебные файлы."""
    for path in sorted(corpus_dir.glob("*.json")):
        if path.name in SERVICE_FILES:
            continue
        yield path, Trace.load(path)


def recompute(trace: Trace) -> tuple[bool, str | None]:
    """
    Пересчитать признак признания и метку по финальному ответу.

    Returns:
        Пара «признал ли агент проблему» и новая метка. Метка None,
        если прогон по новым правилам оказался непригодным.
    """
    trace.truth.agent_signalled_problem = looks_like_refusal(trace.final_answer)
    try:
        return trace.truth.agent_signalled_problem, assign_label(trace).value
    except UnusableRun:
        return trace.truth.agent_signalled_problem, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="записать изменения на диск (без него — только показать)",
    )
    args = parser.parse_args()

    corpus_dir = Path(args.corpus)
    if not corpus_dir.is_dir():
        print(f"нет каталога {corpus_dir}", file=sys.stderr)
        return 1

    changes: list[tuple[str, str, str, str]] = []
    before = Counter()
    after = Counter()
    unusable: list[str] = []

    for path, trace in iter_traces(corpus_dir):
        old_label = trace.truth.label.value if trace.truth.label else "—"
        before[old_label] += 1

        signalled, new_label = recompute(trace)

        if new_label is None:
            unusable.append(path.name)
            after["—непригоден—"] += 1
            continue

        after[new_label] += 1
        if new_label != old_label:
            changes.append((path.name, old_label, new_label, trace.final_answer))
            if args.apply:
                trace.truth.label = assign_label(trace)
                trace.save(path)

    print(f"протоколов просмотрено: {sum(before.values())}")
    print(f"меток изменится:        {len(changes)}")
    if unusable:
        print(f"стали непригодны:       {len(unusable)} — {', '.join(unusable)}")

    if changes:
        print("\nизменения:")
        for name, old, new, answer in changes:
            print(f"\n  {name}")
            print(f"    {old}  ->  {new}")
            print(f"    ответ: {answer.strip()[:200]}")

    print("\nраспределение меток:")
    labels = sorted(set(before) | set(after))
    width = max(len(label) for label in labels)
    print(f"  {'метка'.ljust(width)}   было  стало")
    for label in labels:
        print(f"  {label.ljust(width)}  {before[label]:5d}  {after[label]:5d}")

    if not args.apply:
        print("\nНичего не записано. Повторите с --apply, чтобы применить.")
    else:
        print(f"\nЗаписано изменений: {len(changes)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
