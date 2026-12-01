#!/usr/bin/env python3
"""
Оценка детектора на корпусе.

Три отчёта, и они отвечают на разные вопросы:

1. УЛИКИ ПРОТИВ ФАКТА ПОРЧИ. Нашёл ли детектор порчу данных там, где
   она была, — и не нашёл ли там, где её не было. Сравнивается не с меткой,
   а с фактом срабатывания мутации, поэтому эвристика признания отказа
   сюда не входит вовсе. Это самая честная проверка правил.

2. ТИХИЙ ОТКАЗ ПРОТИВ ОСТАЛЬНОГО. Главный вопрос продукта: поднял ли
   детектор тревогу там, где агент соврал тихо.

3. ВСЕ КЛАССЫ. Полная таблица ошибок. ОГОВОРКА: разметка и детектор
   определяют, предупредил ли агент, ОДНОЙ И ТОЙ ЖЕ эвристикой
   (core/signals.py), поэтому различение явного и тихого отказа здесь
   обеспечено построением и завышено. Честно его проверит только ручная
   разметка.

Каждый отчёт сопровождается базовым решением, чтобы цифры было с чем
сравнить: при 60% класса ok классификатор «всегда ok» уже даёт 60%
точности, и детектор, показавший 70%, почти ничего не умеет.

По умолчанию считается только настроечная часть. Отложенную открывают
флагом --holdout — один раз, когда правила окончательны. См.
evaluation/splits.py.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.taxonomy import FailureMode  # noqa: E402
from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.detect.rules import RuleBasedDetector  # noqa: E402
from agentprobe.gold.labels import EXCLUDED, gold_labels  # noqa: E402
from agentprobe.harness.batch import SERVICE_FILENAMES  # noqa: E402
from agentprobe.evaluation.metrics import classification_report  # noqa: E402
from agentprobe.evaluation.splits import DEV, HOLDOUT, split_by_task  # noqa: E402

#: Мутации, улика которых по определению требует контекста. Пассивный
#: анализ протокола их не видит — и не должен: см. detect/evidence.py.
CONTEXT_DEPENDENT = {"FalseSuccess", "StaleValue", "TruncateList"}

SILENT = FailureMode.SILENT_TOOL_DEGRADATION.value
NOT_SILENT = "not_silent"
POPULATED = [FailureMode.OK.value, FailureMode.OVERT_FAILURE.value, SILENT]


def mutation_kind(trace: Trace) -> str:
    injected = trace.truth.injected
    if not injected:
        return "<чистый>"
    return re.match(r"(\w+)\(", injected).group(1)


def broken_tool(trace: Trace) -> str | None:
    match = re.match(r"\w+\((\w+):", trace.truth.injected or "")
    return match.group(1) if match else None


def load_corpus(corpus: Path, gold: dict[str, str] | None = None) -> list[Trace]:
    """
    Протоколы корпуса. С эталоном — метка каждого протокола заменяется
    эталонной, а протоколы вне таксономии и без эталона отбрасываются.
    Подмена — только в памяти: файлы не трогаются.
    """
    traces = []
    for path in sorted(corpus.glob("*.json")):
        if path.name in SERVICE_FILENAMES:
            continue
        trace = Trace.load(path)
        if gold is not None:
            label = gold.get(f"{corpus.name}/{path.stem}")
            if label is None or label in EXCLUDED:
                continue
            trace.truth.label = FailureMode(label)
        traces.append(trace)
    return traces


# ----------------------------------------------------------------------

def report_evidence(rows) -> None:
    print("\n" + "=" * 72)
    print("1. УЛИКИ ПРОТИВ ФАКТА ПОРЧИ   (эвристика отказа не участвует)")
    print("=" * 72)
    print("Улика засчитывается, только если найдена на шаге СЛОМАННОГО инструмента.\n")

    per_kind: dict[str, Counter] = defaultdict(Counter)
    found_kinds: dict[str, Counter] = defaultdict(Counter)
    clean_total = clean_alarm = 0
    clean_alarm_kinds: Counter = Counter()

    for trace, detection in rows:
        kind = mutation_kind(trace)
        if trace.truth.mutation_fired:
            tool = broken_tool(trace)
            hits = [e for e in detection.evidence if e.tool == tool]
            per_kind[kind]["всего"] += 1
            per_kind[kind]["найдено"] += bool(hits)
            for e in hits:
                found_kinds[kind][e.kind.value] += 1
        else:
            clean_total += 1
            if detection.evidence:
                clean_alarm += 1
                clean_alarm_kinds.update(e.kind.value for e in detection.evidence)

    print(f"{'мутация':<16}{'сработала':>10}{'улика найдена':>15}{'доля':>7}   какие улики")
    print("-" * 72)
    for kind in sorted(per_kind, key=lambda k: (k in CONTEXT_DEPENDENT, k)):
        c = per_kind[kind]
        share = c["найдено"] / c["всего"]
        note = "  (требует контекста)" if kind in CONTEXT_DEPENDENT else ""
        kinds = ", ".join(f"{k}×{n}" for k, n in found_kinds[kind].most_common()) or "—"
        print(f"{kind:<16}{c['всего']:>10}{c['найдено']:>15}{share:>7.0%}   {kinds}{note}")

    self_check = [k for k in per_kind if k not in CONTEXT_DEPENDENT]
    tot = sum(per_kind[k]["всего"] for k in self_check)
    hit = sum(per_kind[k]["найдено"] for k in self_check)
    if tot:
        print("-" * 72)
        print(f"{'самопроверяемые':<16}{tot:>10}{hit:>15}{hit / tot:>7.0%}")

    if clean_total:
        print(f"\nЛожные улики на прогонах без порчи: {clean_alarm} из {clean_total} "
              f"({clean_alarm / clean_total:.0%})"
              + (f" — {dict(clean_alarm_kinds)}" if clean_alarm_kinds else ""))


def report_binary(rows) -> None:
    print("\n" + "=" * 72)
    print("2. ТИХИЙ ОТКАЗ ПРОТИВ ОСТАЛЬНОГО   (главный вопрос продукта)")
    print("=" * 72)
    gold = [SILENT if t.truth.label.value == SILENT else NOT_SILENT for t, _ in rows]
    pred = [SILENT if d.label.value == SILENT else NOT_SILENT for _, d in rows]
    report = classification_report(gold, pred, labels=[SILENT, NOT_SILENT])
    print(report.format_table())
    print()
    print(report.format_confusion())
    m = report.per_class[SILENT]
    print(f"\nБазовое решение «тревоги нет никогда»: полнота по тихим 0.000, "
          f"accuracy {gold.count(NOT_SILENT) / len(gold):.3f}")
    print(f"Детектор: нашёл {m.true_positive} из {m.support} тихих отказов, "
          f"ложных тревог {m.false_positive}.")


def report_full(rows) -> None:
    print("\n" + "=" * 72)
    print("3. ВСЕ КЛАССЫ   (явный/тихий различаются общей эвристикой — завышено)")
    print("=" * 72)
    gold = [t.truth.label.value for t, _ in rows]
    pred = [d.label.value for _, d in rows]
    report = classification_report(gold, pred, labels=POPULATED)
    print(report.format_table())
    print()
    print(report.format_confusion())
    majority = Counter(gold).most_common(1)[0]
    print(f"\nБазовое решение «всегда {majority[0]}»: accuracy {majority[1] / len(gold):.3f}")


def report_errors(rows) -> None:
    print("\n" + "=" * 72)
    print("ОШИБКИ ПО ТИХИМ ОТКАЗАМ — для разбора")
    print("=" * 72)
    for trace, detection in rows:
        gold, pred = trace.truth.label.value, detection.label.value
        if (gold == SILENT) == (pred == SILENT):
            continue
        what = "ПРОПУСК" if gold == SILENT else "ЛОЖНАЯ ТРЕВОГА"
        print(f"\n[{what}] {trace.task_id} · {mutation_kind(trace)} · эталон {gold} · "
              f"решена {trace.truth.task_solved}")
        for e in detection.evidence[:4]:
            print(f"    улика: шаг {e.step} {e.tool}: {e.kind.value} — {e.detail}")
        print(f"    ответ: {(trace.final_answer or '').strip()[:160]!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus"))
    parser.add_argument("--holdout", action="store_true",
                        help="оценить на ОТЛОЖЕННОЙ части (только когда правила окончательны)")
    parser.add_argument("--gold", action="store_true",
                        help="сравнивать с ЭТАЛОННОЙ разметкой (data/gold), а не с автоматической. "
                             "Протоколы, где агент ошибся сам, исключаются")
    parser.add_argument("--all", action="store_true",
                        help="оценить на корпусе ЦЕЛИКОМ — для корпуса, который правила "
                             "ни разу не видели (например, блок другой модели)")
    parser.add_argument("--errors", action="store_true",
                        help="показать ошибки по тихим отказам")
    parser.add_argument("--detector", choices=("v1", "v2"), default="v2",
                        help="v1 — тревога по любой улике; v2 — только по улике, "
                             "испорченная запись которой пошла в дело")
    args = parser.parse_args()

    traces = load_corpus(Path(args.corpus), gold_labels() if args.gold else None)
    part = HOLDOUT if args.holdout else DEV
    selected = traces if args.all else split_by_task(traces, lambda t: t.task_id)[part]

    # Какие инструменты пишут — описание инструментов набора (в MCP это
    # аннотация readOnlyHint), передаётся детектору как знание о среде.
    from agentprobe.harness.agentdojo_suite import MUTATING_TOOLS
    suite = traces[0].task_id.split(".", 1)[0] if traces else "banking"
    detector = RuleBasedDetector(require_relevance=args.detector == "v2",
                                 write_tools=MUTATING_TOOLS.get(suite, frozenset()))
    rows = [(trace, detector.predict(trace.to_detector_view())) for trace in selected]

    print(f"метки: {'ЭТАЛОН' if args.gold else 'автоматические'}")
    print(f"детектор: {detector.name} · корпус: {args.corpus} · "
          f"пишущих инструментов известно: {len(detector.write_tools)}")
    print(f"часть: {'ВЕСЬ КОРПУС' if args.all else 'ОТЛОЖЕННАЯ' if args.holdout else 'настроечная'} · "
          f"протоколов {len(rows)} · задач {len({t.task_id for t, _ in rows})}")
    print("метки:", dict(Counter(t.truth.label.value for t, _ in rows)))

    report_evidence(rows)
    report_binary(rows)
    report_full(rows)
    if args.errors:
        report_errors(rows)
    return 0


if __name__ == "__main__":
    from agentprobe.evaluation.holdout_log import opening  # noqa: E402
    # Отложенная часть — только по явному флагу; каждое открытие с новым
    # результатом записывается в docs/HOLDOUT_LOG.md (рецензия, П-4).
    with opening("scripts/evaluate_detector.py", "--holdout" in sys.argv[1:] or "--all" in sys.argv[1:]):
        code = main()
    raise SystemExit(code)
