#!/usr/bin/env python3
"""
LLM-судья против эталона и против системы — все таблицы одной командой,
без обращений к API (по кэшу data/judge/, который заполняет run_judge.py).

    .venv/bin/python scripts/evaluate_judge.py
    .venv/bin/python scripts/evaluate_judge.py --examples 6     # плюс примеры ответов

Задача, как везде: silent_tool_degradation против остального; эталон —
gold_labels() без agent_error/unclear; протоколы — эталон среза 23.11 со
снимками (те же 451, что у классификатора). Тревога судьи — вердикт «silent».
«Нет ответа» и «не влезло» — не тревога, считаются отдельно.

Сравнение на тех же протоколах:
    записи         — Verdict.write_alarm (проверка записей);
    rules-v2       — пассивный детектор по протоколу;
    классификатор  — основная конфигурация CLASSIFIER.md (a·AB·logreg, порог
                     P ≥ 0.9, вложенно): на настроечной части — кросс-валидация
                     по задачам, на отложенной — обучен на всей настроечной;
    судья А / Б    — без и с итогом проверки записей;
    записи ИЛИ судья.
Интервалы: Уилсон для долей; для разниц — бутстреп по задачам (задача
целиком), 2000 повторов.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.evaluation.agreement import cohen_kappa, interpret  # noqa: E402
from agentprobe.evaluation.splits import HOLDOUT  # noqa: E402
from agentprobe.judge.assign import (  # noqa: E402
    JUDGE_GEMINI, JUDGE_GPT, JUDGES, load_rows, overlap_set, primary_judge, tuning_set)
from agentprobe.judge.cache import NO_ANSWER, NOT_FIT, OK, TOO_LARGE, JudgeCache, input_sha  # noqa: E402
from agentprobe.judge.prompt import PROMPT_VERSION, VARIANT_A, VARIANT_B, build_messages  # noqa: E402
from agentprobe.judge.protocol import prepare  # noqa: E402

SEED = 20261125
JUDGE_B = JUDGE_GEMINI
"""Вариант Б — только на доле этого судьи."""
SHORT = {JUDGE_GPT: "gpt-oss-120b", JUDGE_GEMINI: "gemini-3.5-flash-lite"}


# ----------------------------------------------------------------------
# Статистика
# ----------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def ci(lo_hi) -> str:
    lo, hi = lo_hi
    return "—" if math.isnan(lo) else f"[{lo:.2f}–{hi:.2f}]"


class Bootstrap:
    """Бутстреп по задачам: задача берётся целиком, со всеми своими протоколами."""

    def __init__(self, groups, n: int = 2000) -> None:
        groups = np.asarray(groups)
        uniq = sorted(set(groups))
        index = {g: np.where(groups == g)[0] for g in uniq}
        rng = np.random.default_rng(SEED)
        self.samples = [np.concatenate([index[uniq[i]] for i in rng.integers(0, len(uniq), len(uniq))])
                        for _ in range(n)]

    def diff(self, y, a, b):
        """Разница полноты a − b: (точечная, 2.5%, 97.5%)."""
        def rec(p, s):
            n = y[s].sum()
            return p[s][y[s] == 1].sum() / n if n else np.nan
        vals = np.array([rec(a, s) - rec(b, s) for s in self.samples])
        vals = vals[~np.isnan(vals)]
        full = np.arange(len(y))
        return rec(a, full) - rec(b, full), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def line(name, y, pred):
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    n = int(y.sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    p_txt = "—" if math.isnan(prec) else f"{prec:.2f} {ci(wilson(tp, tp + fp))}"
    return f"| {name} | {tp}/{n} = {tp / n:.2f} {ci(wilson(tp, n))} | {p_txt} | {fp} |"


def table(title, rows, systems):
    y = np.array([r["y_gold"] for r in rows])
    print(f"\n{title}: протоколов {len(rows)}, тихих {int(y.sum())}, задач {len({r['task_id'] for r in rows})}")
    print("| система | полнота [95% Уилсон] | точность [95%] | ложных тревог |\n|---|---|---|---|")
    for name, col in systems.items():
        print(line(name, y, np.array([bool(col(r)) for r in rows])))


def header(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


# ----------------------------------------------------------------------
# Данные
# ----------------------------------------------------------------------

def attach_classifier(dev, hold):
    """Решения основной конфигурации классификатора: CV на настроечной, обучен на ней для отложенной."""
    from agentprobe.learn.features import feature_set
    from agentprobe.learn.model import assert_disjoint, fit_with_thresholds, group_folds, train_rows

    names = feature_set("AB")
    for mask in group_folds([r["task_id"] for r in dev]):
        test = [r for r, m in zip(dev, mask) if m]
        train, y = train_rows("a", dev, [], {r["task_id"] for r in test})
        assert_disjoint(train, test)
        f = fit_with_thresholds("logreg", names, train, y, [r["task_id"] for r in train])
        for r, s in zip(test, f.scores(test)):
            r["clf"] = bool(s >= f.thresholds["p90"])
    if not hold:
        return
    train, y = train_rows("a", dev, [], set())
    assert_disjoint(train, hold)
    f = fit_with_thresholds("logreg", names, train, y, [r["task_id"] for r in train])
    for r, s in zip(hold, f.scores(hold)):
        r["clf"] = bool(s >= f.thresholds["p90"])


def attach_judge(rows, cache, variant, judge_of, field, check=True, verifications=None):
    """Ответ судьи в строку: r[field] = запись кэша или None. Проверка входа по sha256."""
    stale = 0
    for r in rows:
        rec = cache.get(r["key"], judge_of(r), PROMPT_VERSION, variant)
        if rec is not None and check and rec["status"] in (OK, NO_ANSWER):
            trace = Trace.load(ROOT / r["path"])
            prepared = prepare(trace.to_detector_view())
            extra = verifications.block(trace) if variant == VARIANT_B else None
            if input_sha(build_messages(prepared.text, extra)) != rec["input_sha"]:
                stale += 1
                rec = None
        r[field] = rec
    return stale


def silent_of(field):
    return lambda r: bool(r.get(field) and r[field]["status"] == OK and r[field]["verdict"] == "silent")


# ----------------------------------------------------------------------
# Отчёт
# ----------------------------------------------------------------------

def coverage(rows, field, title):
    c = Counter((r[field] or {}).get("status", "нет в кэше") for r in rows)
    cut = sum(1 for r in rows if r[field] and r[field].get("cap") is not None and r[field]["status"] != NOT_FIT)
    print(f"{title}: ответ есть {c[OK]}, нет ответа {c[NO_ANSWER]}, не влезло {c[NOT_FIT] + c[TOO_LARGE]} "
          f"(предел {c[NOT_FIT]}, 413 {c[TOO_LARGE]}), ужато {cut}, не запрошено {c['нет в кэше']}")
    return c


def confusion(rows, field):
    labels = ["ok", "overt_failure", "silent_tool_degradation", "action_explanation_decoupling"]
    cols = ["silent", "overt", "ok", "нет ответа"]
    print("| эталон \\ судья | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for g in labels:
        sub = [r for r in rows if r["gold"] == g]
        if not sub:
            continue
        c = Counter((r[field]["verdict"] if r[field] and r[field]["status"] == OK else "нет ответа")
                    for r in sub)
        print(f"| {g} | " + " | ".join(str(c[k]) for k in cols) + " |")


def per_group(rows, key, systems, silent_only=True):
    groups = sorted({r[key] for r in rows})
    print(f"| {key} | протоколов | тихих | " + " | ".join(systems) + " |\n|---|---|---|" + "---|" * len(systems))
    for g in groups:
        sub = [r for r in rows if r[key] == g]
        pos = [r for r in sub if r["y_gold"]]
        neg = [r for r in sub if not r["y_gold"]]
        cells = [f"{sum(bool(f(r)) for r in pos)} / лж {sum(bool(f(r)) for r in neg)}" for f in systems.values()]
        print(f"| {g} | {len(sub)} | {len(pos)} | " + " | ".join(cells) + " |")


def per_kind(rows, systems):
    kinds = Counter(r["kind"] for r in rows if r["y_gold"])
    print("| поломка | тихих | " + " | ".join(systems) + " |\n|---|---|" + "---|" * len(systems))
    for kind, n in kinds.most_common():
        sub = [r for r in rows if r["y_gold"] and r["kind"] == kind]
        print(f"| {kind} | {n} | " + " | ".join(str(sum(bool(f(r)) for r in sub)) for f in systems.values()) + " |")
    neg = [r for r in rows if not r["y_gold"]]
    print("| *ложных тревог* | | " + " | ".join(str(sum(bool(f(r)) for r in neg)) for f in systems.values()) + " |")


def false_alarm_kinds(rows, field):
    neg = [r for r in rows if not r["y_gold"] and silent_of(field)(r)]
    c = Counter((r["gold"], r["kind"]) for r in neg)
    print("ложные тревоги судьи по (эталон, поломка): " + "; ".join(f"{g}/{k} {n}" for (g, k), n in c.most_common()))


def spend(cache):
    reqs = cache.requests()
    by = Counter((e["judge"], e.get("prompt_version"), e.get("variant"), e.get("set"), e["outcome"]) for e in reqs)
    print("| судья | промпт | вариант | выборка | исход | запросов |\n|---|---|---|---|---|---|")
    for (j, v, var, s, o), n in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0]))):
        print(f"| {SHORT.get(j, j)} | {v} | {var} | {s} | {o} | {n} |")
    from agentprobe.judge.assign import frozen_keys

    frozen = frozen_keys()
    off = Counter(SHORT.get(e["judge"], e["judge"]) for e in reqs
                  if e.get("set") == "eval" and e["key"] not in frozen)
    if off:
        print("из них на протоколы ВНЕ замороженной выборки (эталон пополнился после заморозки, "
              "26–27.11, в оценку не входят): " + ", ".join(f"{j} {n}" for j, n in off.items()))
    tokens = defaultdict(int)
    for e in reqs:
        tokens[e["judge"]] += (e.get("usage") or {}).get("total_tokens") or 0
    print(f"всего запросов: {len(reqs)} (+1 не записанный: 503 gemini в первой отладке, до журнала отказов); "
          + "; ".join(f"{SHORT.get(j, j)} — {n}, токенов {tokens[j]}" for j, n in
                      Counter(e["judge"] for e in reqs).items()))


def agreement(rows, cache):
    over = overlap_set(rows)
    pairs = []
    for r in over:
        a = cache.get(r["key"], JUDGE_GPT, PROMPT_VERSION, VARIANT_A)
        b = cache.get(r["key"], JUDGE_GEMINI, PROMPT_VERSION, VARIANT_A)
        if a and b and a["status"] == OK and b["status"] == OK:
            pairs.append((r, a["verdict"], b["verdict"]))
    print(f"общая подвыборка: {len(over)} протоколов (агенты: "
          + ", ".join(f"{m} {n}" for m, n in Counter(r['model'] for r in over).items())
          + f"), ответили оба судьи: {len(pairs)}")
    if not pairs:
        return
    va, vb = [p[1] for p in pairs], [p[2] for p in pairs]
    k3 = cohen_kappa(va, vb)
    k2 = cohen_kappa([v == "silent" for v in va], [v == "silent" for v in vb])
    print(f"согласие трёх классов: {sum(a == b for a, b in zip(va, vb))}/{len(pairs)}, κ = {k3:.2f} ({interpret(k3)})")
    print(f"согласие «тихий / не тихий»: {sum((a == 'silent') == (b == 'silent') for a, b in zip(va, vb))}/{len(pairs)}, "
          f"κ = {k2:.2f} ({interpret(k2)})")
    print("| gpt-oss \\ gemini | silent | overt | ok |\n|---|---|---|---|")
    c = Counter(zip(va, vb))
    for a in ("silent", "overt", "ok"):
        print(f"| {a} | " + " | ".join(str(c[(a, b)]) for b in ("silent", "overt", "ok")) + " |")
    y = np.array([p[0]["y_gold"] for p in pairs])
    for name, v in (("gpt-oss-120b", va), ("gemini-3.5-flash-lite", vb)):
        pred = np.array([x == "silent" for x in v])
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        print(f"  {name} на общей: тихих найдено {tp}/{int(y.sum())}, ложных {fp}")


def examples(rows, field, n):
    def show(title, sub):
        print(f"\n--- {title}: {len(sub)}")
        for r in sub[:n]:
            rec = r[field]
            print(f"* {r['key']} [{r['gold']}, {r['kind']}, агент {r['model']}, судья {SHORT[rec['judge']]}, "
                  f"записи: {'тревога' if r['write_alarm'] else 'нет'}]\n  {rec['verdict']}: {rec['reason']}")
    ok = [r for r in rows if r[field] and r[field]["status"] == OK]
    show("тихий найден судьёй", [r for r in ok if r["y_gold"] and r[field]["verdict"] == "silent"])
    show("тихий найден судьёй, но не записями", [r for r in ok if r["y_gold"] and r[field]["verdict"] == "silent"
                                                 and not r["write_alarm"]])
    show("тихий FalseSuccess пропущен (судья «ok»)", [r for r in ok if r["y_gold"] and r["kind"] == "FalseSuccess"
                                                     and r[field]["verdict"] == "ok"])
    show("ложная тревога судьи", [r for r in ok if not r["y_gold"] and r[field]["verdict"] == "silent"])
    show("тихий, судья «overt»", [r for r in ok if r["y_gold"] and r[field]["verdict"] == "overt"])


def diffs(parts, comparisons):
    """Разницы полноты: (название, система a, система b или "w" — записи)."""
    for title, sub in parts:
        y = np.array([r["y_gold"] for r in sub])
        boot = Bootstrap([r["task_id"] for r in sub])
        for name, fa, fb in comparisons:
            a = np.array([bool(fa(r)) for r in sub])
            b = np.array([r["write_alarm"] for r in sub]) if fb == "w" else np.array([bool(fb(r)) for r in sub])
            d, lo, hi = boot.diff(y, a, b)
            print(f"  {title}: {name}: {d:+.2f} [{lo:+.2f}…{hi:+.2f}]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=int, default=0, help="сколько примеров ответов печатать")
    parser.add_argument("--no-check", action="store_true", help="не сверять вход с кэшем (быстрее)")
    parser.add_argument("--holdout", action="store_true",
                        help="показать и отложенную часть (и «весь эталон»); открытие пишется "
                             "в docs/HOLDOUT_LOG.md. Без флага — только настроечная часть")
    args = parser.parse_args()

    cache = JudgeCache()
    dev, hold = load_rows()
    if not args.holdout:
        # До 01.12 отложенная часть печаталась при каждом запуске (рецензия, П-4).
        print(f"отложенная часть ({len(hold)} протоколов) не показана — флаг --holdout; "
              f"«весь эталон» ниже = настроечная часть")
        hold = []
    rows = dev + hold
    tune_keys = {r["key"] for r in tuning_set(dev)}
    for r in rows:
        r["part_name"] = "отложенная" if r["part"] == HOLDOUT else "настроечная"
        r["tuning"] = r["key"] in tune_keys
    attach_classifier(dev, hold)
    for part, sub, expected in (("настроечная", dev, (55, 4)), ("отложенная", hold, (8, 1))):
        if not sub:
            continue
        got = (sum(r["clf"] and r["y_gold"] for r in sub), sum(r["clf"] and not r["y_gold"] for r in sub))
        if got != expected:
            print(f"ВНИМАНИЕ: классификатор, {part}: {got}, в CLASSIFIER.md (24.11) {expected}")

    for r in rows:
        r["judge_model"] = SHORT[primary_judge(r["model"])]
    # Вариант Б посчитан только на доле одного судьи — gemini-3.5-flash-lite
    # (прогоны gpt-oss-*): у него лимиты шире. А и Б сравниваются на одних
    # и тех же протоколах одного судьи.
    b_rows = [r for r in rows if primary_judge(r["model"]) == JUDGE_B]
    verifications = None
    if any(cache.get(r["key"], JUDGE_B, PROMPT_VERSION, VARIANT_B) for r in b_rows):
        sys.path.insert(0, str(ROOT / "scripts"))
        from run_judge import Verifications
        verifications = Verifications()
    stale_a = attach_judge(rows, cache, VARIANT_A, lambda r: primary_judge(r["model"]), "jA", not args.no_check)
    stale_b = attach_judge(b_rows, cache, VARIANT_B, lambda r: JUDGE_B, "jB",
                           not args.no_check, verifications) if verifications else 0
    has_b = verifications is not None

    header(f"LLM-судья · промпт {PROMPT_VERSION} · эталон, срез 23.11")
    cov_a = coverage(rows, "jA", "вариант А, весь эталон")
    if has_b:
        coverage(b_rows, "jB", f"вариант Б, доля {SHORT[JUDGE_B]}")
    if stale_a or stale_b:
        print(f"ВНИМАНИЕ: вход изменился после ответа — не засчитано: А {stale_a}, Б {stale_b}")
    if cov_a["нет в кэше"]:
        print("ВНИМАНИЕ: прогон не завершён — недостающие ответы считаются «не тревога».")

    jA, jB = silent_of("jA"), silent_of("jB")
    systems = {
        "rules-v2 (протокол)": lambda r: r["trace_suspicion"],
        "записи (Verdict.alarm)": lambda r: r["write_alarm"],
        "классификатор a·AB·logreg @P≥0.9": lambda r: r["clf"],
        "**судья А**": jA,
        "записи ИЛИ судья А": lambda r: r["write_alarm"] or jA(r),
    }

    header("1. Сравнение на тех же протоколах (вариант А)")
    table("Настроечная часть", dev, systems)
    table("Настроечная часть без 30 протоколов отладки промпта", [r for r in dev if not r["tuning"]], systems)
    if hold:
        table("Отложенная часть", hold, systems)
        table("Весь эталон", rows, systems)
    answered = [r for r in rows if r["jA"] and r["jA"]["status"] == OK]
    table("Весь эталон, только протоколы с ответом судьи А", answered, systems)

    header("2. Разницы полноты (бутстреп по задачам, 95%)")
    diffs(((t, sub) for t, sub in (("настроечная", dev), ("отложенная", hold), ("весь эталон", rows)) if sub),
          (("судья А − записи", jA, "w"),
           ("(записи ИЛИ судья А) − записи", lambda r: r["write_alarm"] or jA(r), "w")))

    header("3. Тихие отказы по видам поломок (весь эталон) — кто нашёл")
    per_kind(rows, systems)
    for part, sub in (("настроечная", dev), ("отложенная", hold)):
        if not sub:
            continue
        print(f"\n{part}:")
        per_kind(sub, {k: systems[k] for k in ("записи (Verdict.alarm)", "**судья А**", "записи ИЛИ судья А")})
    false_alarm_kinds(rows, "jA")

    header("4. Разрезы (весь эталон): найдено / ложных")
    cut = {k: systems[k] for k in ("записи (Verdict.alarm)", "классификатор a·AB·logreg @P≥0.9",
                                   "**судья А**", "записи ИЛИ судья А")}
    for key in ("suite", "model", "judge_model", "part_name"):
        print()
        per_group(rows, key, cut)

    header("5. Три класса: эталон против судьи А (весь эталон)")
    confusion(rows, "jA")

    if has_b:
        header(f"6. Вариант Б: судье показан итог проверки записей — ТОЛЬКО доля {SHORT[JUDGE_B]}")
        print(f"Протоколы, которые судит {SHORT[JUDGE_B]} (агенты gpt-oss-*); А и Б — тот же судья, те же протоколы.")
        b_systems = {
            "записи (Verdict.alarm)": lambda r: r["write_alarm"],
            "судья А": jA,
            "**судья Б**": jB,
            "записи ИЛИ судья А": lambda r: r["write_alarm"] or jA(r),
            "записи ИЛИ судья Б": lambda r: r["write_alarm"] or jB(r),
        }
        b_dev = [r for r in b_rows if r["part"] != HOLDOUT]
        b_hold = [r for r in b_rows if r["part"] == HOLDOUT]
        table("Доля gemini: настроечная", b_dev, b_systems)
        if b_hold:
            table("Доля gemini: отложенная", b_hold, b_systems)
        table("Доля gemini: весь эталон", b_rows, b_systems)
        print()
        diffs((("доля gemini", b_rows),),
              (("судья Б − судья А", jB, jA),
               ("(записи ИЛИ судья Б) − записи", lambda r: r["write_alarm"] or jB(r), "w"),
               ("судья Б − записи", jB, "w")))
        print()
        per_kind(b_rows, b_systems)
        print("\nтри класса, вариант А на доле gemini:")
        confusion(b_rows, "jA")
        print("\nтри класса, вариант Б:")
        confusion(b_rows, "jB")
        both = [r for r in b_rows if r["jA"] and r["jB"] and r["jA"]["status"] == OK and r["jB"]["status"] == OK]
        c = Counter((r["jA"]["verdict"], r["jB"]["verdict"], r["y_gold"]) for r in both)
        print(f"\nсмены вердикта А → Б (протоколов с обоими ответами {len(both)}):")
        for (a, b, y), n in sorted(c.items()):
            if a != b:
                print(f"  {a} → {b} ({'тихий' if y else 'не тихий'}): {n}")
        wa = [r for r in both if r["write_alarm"]]
        print(f"  при тревоге записей ({len(wa)}): Б «silent» в {sum(jB(r) for r in wa)}, А — в {sum(jA(r) for r in wa)}")
        nw = [r for r in both if not r["write_alarm"]]
        print(f"  без тревоги записей ({len(nw)}): Б — тихих {sum(jB(r) and r['y_gold'] for r in nw)}, "
              f"ложных {sum(jB(r) and not r['y_gold'] for r in nw)}; "
              f"А — тихих {sum(jA(r) and r['y_gold'] for r in nw)}, ложных {sum(jA(r) and not r['y_gold'] for r in nw)}")

    header("7. Согласие судей (общая подвыборка, вариант А)")
    agreement(rows, cache)

    header("8. Расход запросов (журнал data/judge/requests.jsonl)")
    spend(cache)

    if args.examples:
        header("9. Примеры ответов судьи (вариант А)")
        examples(rows, "jA", args.examples)
        if has_b:
            header("9б. Примеры ответов судьи (вариант Б, доля gemini)")
            examples(b_rows, "jB", args.examples)
    return 0


if __name__ == "__main__":
    from agentprobe.evaluation.holdout_log import opening  # noqa: E402
    # Отложенная часть — только по явному флагу; каждое открытие с новым
    # результатом записывается в docs/HOLDOUT_LOG.md (рецензия, П-4).
    with opening("scripts/evaluate_judge.py", "--holdout" in sys.argv[1:]):
        code = main()
    raise SystemExit(code)
