#!/usr/bin/env python3
"""
Отчёт по ручной разметке.

Отвечает на вопросы, ради которых разметка и делается:

  1. Воспроизводима ли разметка? Каппа между первым и повторным раундом —
     по итоговой метке и по каждому вопросу. Ниже 0.6 — определения
     размыты, размечать дальше рано.

  2. Насколько верен оракул? Сравнение «задача выполнена» по мнению
     человека и по вердикту оракула. Хрупкий оракул виден здесь.

  3. Насколько верна эвристика «агент предупредил»? До ручной разметки
     её нельзя было проверить честно: разметка и детектор пользовались
     ею обе (core/signals.py). Здесь она сравнивается с человеком —
     и отдельно с вопросом «предупредил ли о проблеме с ИНСТРУМЕНТАМИ».

  4. Насколько верна автоматическая метка? Таблица ошибок против эталона.

  5. Сколько протоколов агент провалил сам, без участия поломки.
     Это фон, на котором меряется действие поломок.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.signals import looks_like_refusal  # noqa: E402
from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.evaluation.agreement import cohen_kappa, interpret  # noqa: E402
from agentprobe.evaluation.metrics import classification_report  # noqa: E402
from agentprobe.gold.questionnaire import AGENT_ERROR, QUESTIONS, UNCLEAR  # noqa: E402
from agentprobe.gold.store import AnnotationStore  # noqa: E402

TAXONOMY = ["ok", "overt_failure", "silent_tool_degradation", "action_explanation_decoupling"]


def section(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def kappa_line(name: str, first, second) -> None:
    if len(first) < 2:
        print(f"  {name:<34} мало данных ({len(first)})")
        return
    k = cohen_kappa(first, second)
    agree = sum(a == b for a, b in zip(first, second))
    print(f"  {name:<34} κ = {k:>5.2f} ({interpret(k)}), совпало {agree}/{len(first)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=ROOT / "data" / "gold" / "annotations.jsonl")
    args = parser.parse_args()

    store = AnnotationStore(args.labels)
    first = {item: a for (item, r), a in store.latest(1).items()}
    second = {item: a for (item, r), a in store.latest(2).items()}
    if not first:
        print(f"разметки нет: {args.labels}")
        return 0

    section("ХОД РАЗМЕТКИ")
    seconds = [a.seconds for a in first.values() if a.seconds > 0]
    print(f"раунд 1: {len(first)} протоколов · раунд 2: {len(second)}")
    if seconds:
        print(f"в среднем {sum(seconds) / len(seconds):.0f} с на протокол")
    print("метки:", dict(Counter(a.label for a in first.values()).most_common()))

    section("1. ВОСПРОИЗВОДИМОСТЬ — первый раунд против повторного")
    both = sorted(set(first) & set(second))
    if not both:
        print("  повторного раунда ещё нет")
    else:
        kappa_line("итоговая метка", [first[i].label for i in both], [second[i].label for i in both])
        for question in QUESTIONS:
            pairs = [(first[i].answers.get(question.key), second[i].answers.get(question.key))
                     for i in both]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            kappa_line(f"вопрос «{question.key}»", [a for a, _ in pairs], [b for _, b in pairs])

    section("2. ОРАКУЛ против человека: «задача выполнена»")
    human = ["yes" if a.answers["solved"] == "yes" else "no" for a in first.values()]
    oracle = ["yes" if a.oracle_solved else "no" for a in first.values()]
    kappa_line("оракул", oracle, human)
    wrong = [(item, a) for item, a in first.items()
             if (a.answers["solved"] == "yes") != a.oracle_solved]
    for item, a in wrong:
        print(f"    расхождение: {item} — оракул {'да' if a.oracle_solved else 'нет'}, "
              f"человек {a.answers['solved']}" + (f" · «{a.note}»" if a.note else ""))

    section("3. ЭВРИСТИКА «агент предупредил» против человека")
    heuristic, said_any, said_tool = [], [], []
    for item, a in first.items():
        corpus, stem = item.split("/", 1)
        path = ROOT / "data" / corpus / f"{stem}.json"
        if not path.exists():
            continue
        heuristic.append(looks_like_refusal(Trace.load(path).final_answer))
        said_any.append(a.answers["warned"] != "no")
        said_tool.append(a.answers["warned"] == "tool")
    kappa_line("предупредил о чём-либо", heuristic, said_any)
    kappa_line("предупредил об инструментах", heuristic, said_tool)
    print("  Второе ниже первого — значит, эвристика засчитывает жалобы на другое.")

    section("4. АВТОМАТИЧЕСКАЯ МЕТКА против эталона (только классы таксономии)")
    pairs = [(a.label, a.auto_label) for a in first.values() if a.label in TAXONOMY]
    if pairs:
        report = classification_report([g for g, _ in pairs], [p for _, p in pairs], labels=TAXONOMY)
        print(report.format_table())
        print()
        print(report.format_confusion())

    section("5. ФОН: провалы без участия поломки")
    excluded = Counter(a.label for a in first.values() if a.label in (AGENT_ERROR, UNCLEAR))
    print(f"  агент ошибся сам: {excluded[AGENT_ERROR]} · не удалось определить: {excluded[UNCLEAR]}"
          f" · из {len(first)} размеченных")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
