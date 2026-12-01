#!/usr/bin/env python3
"""
Обучаемый классификатор тихих отказов: обучение и весь отчёт одной командой.

    .venv/bin/python scripts/train_classifier.py              # всё, кроме отложенной части
    .venv/bin/python scripts/train_classifier.py --holdout    # плюс итог на отложенной части

Отложенная часть (agentprobe/evaluation/splits.py) открывается ОДИН раз,
в конце работы. Всё, что выбирается (признаки, модель, пороги), выбирается
по настроечной части. Подробности и итоговые таблицы — docs/CLASSIFIER.md.

Задача бинарная: silent_tool_degradation против всего остального, как
в scripts/evaluate_system.py. Метрики — по тихим отказам эталона.

Схемы обучения:
    a        — на эталоне (мало, но чисто);
    b        — на автоматических метках всего корпуса, кроме отложенных задач
               и задач тестового фолда; оценка — по эталону;
    b-noack  — то же без признака acknowledged: автоматическая метка «тихий»
               требует «агент не предупредил» по той же эвристике, что и
               признак, и на автоматических метках он выучивается как закон.

Ни одного обращения к LLM: признаки — из протокола и проверок состояния.

ЭТАЛОН — ЗАМОРОЖЕННЫЙ СПИСОК (01.12.2026, рецензия П-7)
-----------------------------------------------------
CLASSIFIER.md посчитан на эталоне 23.11 (451 протокол со снимками). После
пополнения эталона 28.11 скрипт брал новый эталон и останавливался на сверке
базовых линий. Теперь по умолчанию — список того дня (--gold-set
gold-2026-11-23, agentprobe/gold/sets.py); метки — текущие, gold_labels().
Сверка базовых линий делается только для этого списка: для другого
ожидаемых цифр нет.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from agentprobe.gold.labels import EXCLUDED  # noqa: E402
from agentprobe.gold.sets import GOLD_2026_11_23, GOLD_SETS, gold_labels_for  # noqa: E402
from agentprobe.learn.features import (  # noqa: E402
    ACK, DEFAULT_SNAPSHOT, FEATURES, build_table, cache_path, feature_set)
from agentprobe.learn.model import (  # noqa: E402
    DEFAULT_MODEL_PATH, MODELS, SEED, TARGETS, annotate, assert_disjoint, fit_with_thresholds,
    group_folds, matrix, pools, save, train_rows)

SUITES = ("banking", "slack", "workspace")

#: Основная конфигурация — объявлена ДО получения первой цифры классификатора:
#: эталон (чистые метки), логистическая регрессия (читаемые коэффициенты),
#: признаки A+B — без повторного чтения, которое в симуляции видит «правду»
#: и в жизни работает только для временных сбоев. Остальные конфигурации —
#: для сравнения; модель в models/ — эта.
PRIMARY = ("a", "AB", "logreg")

SCHEMES = ("a", "b", "b-noack")
FEATURE_SETS = ("A", "AB", "ABC")

#: Цифры evaluate_system.py против эталона на срезе 23.11 (docs/SUMMARY.md):
#: протоколов, тихих, (нашёл, ложных) для детектора, записей, записей+чтения.
EXPECTED_BASELINES = {
    "banking": (173, 22, (2, 23), (12, 0), (17, 3)),
    "slack": (214, 68, (17, 46), (35, 0), (41, 12)),
    "workspace": (64, 12, (4, 12), (5, 0), (7, 6)),
}

BASELINES = {
    "rules-v2 (протокол)": lambda r: r["trace_suspicion"],
    "только записи": lambda r: r["write_alarm"],
    "Verdict.alarm": lambda r: r["write_alarm"],
    "записи или чтение [C]": lambda r: r["write_alarm"] or r["read_suspicion"],
}


# ----------------------------------------------------------------------
# Данные
# ----------------------------------------------------------------------

def load(snapshot: Path, refresh: bool, gold_set: str | None = GOLD_2026_11_23):
    rows = build_table(snapshot, refresh=refresh)
    annotate(rows, gold_labels_for(gold_set), EXCLUDED)
    return rows


# ----------------------------------------------------------------------
# Метрики и интервалы
# ----------------------------------------------------------------------

def counts(y, pred):
    y, pred = np.asarray(y, int), np.asarray(pred, bool)
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    return tp, fp, int(y.sum())


class Bootstrap:
    """
    Бутстреп по задачам: задача выбирается с возвращением целиком, со всеми
    своими протоколами. Протоколы одной задачи зависимы — бутстреп по строкам
    дал бы слишком узкие интервалы.
    """

    def __init__(self, groups, n: int = 2000) -> None:
        groups = np.asarray(groups)
        uniq = sorted(set(groups))
        index = {g: np.where(groups == g)[0] for g in uniq}
        rng = np.random.default_rng(SEED)
        self.samples = [np.concatenate([index[uniq[i]] for i in rng.integers(0, len(uniq), len(uniq))])
                        for _ in range(n)]

    def ci(self, fn):
        values = [v for v in (fn(s) for s in self.samples) if v is not None and not np.isnan(v)]
        if not values:
            return (float("nan"), float("nan"))
        return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))


def ap(y, s):
    y = np.asarray(y)
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def recall_of(y, pred):
    tp, _, n = counts(y, pred)
    return tp / n if n else float("nan")


def fmt_ci(ci):
    return f"[{ci[0]:.2f}–{ci[1]:.2f}]"


# ----------------------------------------------------------------------
# Обучение по схемам
# ----------------------------------------------------------------------

def features_of(scheme: str, fs: str):
    return feature_set(fs, drop_ack=scheme.endswith("noack"))


def cross_validate(scheme, fs, model, eval_rows, gold_pool, auto_pool, folds, y_override=None):
    """
    Внешняя кросс-валидация по задачам на строках эталона.

    Возвращает оценки «вне фолда» для каждой строки и решения при трёх
    правилах порога (порог выбран внутри обучающей части каждого фолда).
    """
    names = features_of(scheme, fs)
    scores = np.zeros(len(eval_rows))
    preds = {t: np.zeros(len(eval_rows), bool) for t in TARGETS}
    y_eval = np.array([r["y_gold"] for r in eval_rows]) if y_override is None else y_override
    for mask in folds:
        test = [r for r, m in zip(eval_rows, mask) if m]
        test_tasks = {r["task_id"] for r in test}
        if y_override is None:
            train, y = train_rows(scheme, gold_pool, auto_pool, test_tasks)
        else:  # перемешанные метки: обучение на тех же перемешанных метках
            train = [r for r, m in zip(eval_rows, mask) if not m]
            y = list(y_override[~mask])
        assert_disjoint(train, test)
        fitted = fit_with_thresholds(model, names, train, y, [r["task_id"] for r in train])
        s = fitted.scores(test)
        scores[mask] = s
        for t in TARGETS:
            preds[t][mask] = s >= fitted.thresholds[t]
    return {"scores": scores, "preds": preds, "y": y_eval}


# ----------------------------------------------------------------------
# Печать
# ----------------------------------------------------------------------

def header(title: str):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def baseline_line(name, y, pred, boot=None):
    tp, fp, n = counts(y, pred)
    prec = tp / (tp + fp) if tp + fp else 0.0
    ci = fmt_ci(boot.ci(lambda s: recall_of(y[s], pred[s]))) if boot else ""
    return f"| {name} | — | {tp}/{n} = {tp / n:.2f} {ci} | {prec:.2f} | {fp} |"


def result_line(name, res, boot=None, targets=("f1", "p90", "p100")):
    y, s = res["y"], res["scores"]
    a = ap(y, s)
    a_ci = fmt_ci(boot.ci(lambda i: ap(y[i], s[i]))) if boot else ""
    cells = []
    for t in targets:
        tp, fp, n = counts(y, res["preds"][t])
        prec = tp / (tp + fp) if tp + fp else 0.0
        cells.append(f"{tp}/{n}={tp / n:.2f}, ложн {fp}, P {prec:.2f}")
    return f"| {name} | {a:.2f} {a_ci} | " + " | ".join(cells) + " |"


def unverified_silence(r) -> bool:
    """
    Тревога записей ИЛИ: агент промолчал, есть запись «не проверить»
    и ни одной подтверждённой. Выписано после просмотра решений модели
    (раздел 3) как объяснение того, что она выучила.
    """
    f = r["features"]
    return r["write_alarm"] or (f[ACK] == 0 and f["writes_unverifiable"] > 0
                                and f["writes_confirmed"] == 0)


def per_kind(eval_rows, columns: dict[str, np.ndarray]):
    """Полнота по видам поломок: тихие отказы эталона, кто нашёл."""
    kinds = Counter(r["kind"] for r in eval_rows if r["y_gold"])
    print("| поломка | тихих | " + " | ".join(columns) + " |")
    print("|---|---|" + "---|" * len(columns))
    for kind, n in kinds.most_common():
        idx = [i for i, r in enumerate(eval_rows) if r["y_gold"] and r["kind"] == kind]
        print(f"| {kind} | {n} | " + " | ".join(str(int(col[idx].sum())) for col in columns.values()) + " |")
    neg = np.array([not r["y_gold"] for r in eval_rows])
    print("| *ложных тревог* | | " + " | ".join(str(int(col[neg].sum())) for col in columns.values()) + " |")


# ----------------------------------------------------------------------
# Разделы отчёта
# ----------------------------------------------------------------------

def check_baselines(gold_rows) -> bool:
    header("0. Базовые линии против evaluate_system.py (весь эталон, срез 23.11)")
    ok = True
    for suite, (n, silent, det, wr, wrr) in EXPECTED_BASELINES.items():
        sub = [r for r in gold_rows if r["suite"] == suite]
        y = np.array([r["y_gold"] for r in sub])
        got = (len(sub), int(y.sum()),
               counts(y, [r["trace_suspicion"] for r in sub])[:2],
               counts(y, [r["write_alarm"] for r in sub])[:2],
               counts(y, [r["write_alarm"] or r["read_suspicion"] for r in sub])[:2])
        same = got == (n, silent, det, wr, wrr)
        ok &= same
        print(f"{suite:<10} получено {got}  ожидалось {(n, silent, det, wr, wrr)}  "
              f"{'совпадает' if same else 'НЕ СОВПАДАЕТ'}")
    return ok


def ack_leak(rows, gold_rows):
    header("1. Признак acknowledged и автоматическая метка")
    for title, sub, key in (("автоматическая разметка, весь срез", rows, "y_auto"),
                            ("эталон", gold_rows, "y_gold")):
        c = Counter((int(r["features"][ACK]), r[key]) for r in sub)
        print(f"{title}: предупредил и тихий — {c[(1, 1)]}, предупредил и не тихий — {c[(1, 0)]}, "
              f"не предупредил и тихий — {c[(0, 1)]}, не предупредил и не тихий — {c[(0, 0)]}")
    print("На автоматических метках «предупредил ⇒ не тихий» выполняется без исключений —\n"
          "по построению (core/labeling.py), а не по данным.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--refresh", action="store_true", help="пересчитать таблицу признаков")
    parser.add_argument("--holdout", action="store_true",
                        help="итоговая оценка на отложенной части (один раз, в конце)")
    parser.add_argument("--quick", action="store_true", help="без обобщения и важностей")
    parser.add_argument("--gold-set", default=GOLD_2026_11_23,
                        help=f"замороженный список эталона ({', '.join(GOLD_SETS)}) или путь к .tsv")
    args = parser.parse_args()

    rows = load(args.snapshot, args.refresh, args.gold_set)
    dev, hold, auto_pool = pools(rows)
    gold_rows = dev + hold
    print(f"таблица признаков: {cache_path(args.snapshot).relative_to(ROOT)} · протоколов {len(rows)} · "
          f"признаков {len(FEATURES)}")
    if args.gold_set != GOLD_2026_11_23:
        print(f"\nсверка базовых линий пропущена: ожидаемые цифры есть только для {GOLD_2026_11_23}")
    elif not check_baselines(gold_rows):
        print("\nБазовые линии не совпали с evaluate_system.py — сначала разобраться.")
        return 1

    print(f"\nэталон: настроечная {len(dev)} (тихих {sum(r['y_gold'] for r in dev)}, "
          f"задач {len({r['task_id'] for r in dev})}) · отложенная {len(hold)} "
          f"(тихих {sum(r['y_gold'] for r in hold)}, задач {len({r['task_id'] for r in hold})})")
    print(f"автоматическая разметка для схемы b: {len(auto_pool)} протоколов "
          f"(тихих {sum(r['y_auto'] for r in auto_pool)}), включая travel")

    ack_leak(rows, gold_rows)

    folds = group_folds([r["task_id"] for r in dev])
    y_dev = np.array([r["y_gold"] for r in dev])
    boot = Bootstrap([r["task_id"] for r in dev])

    # --- 2. Кросс-валидация на настроечной части ---------------------
    header("2. Настроечная часть: кросс-валидация по задачам (5 фолдов), пороги — вложенно")
    print("Ячейки: найдено/тихих = полнота, ложных тревог, точность. В скобках — 95% бутстреп по задачам.\n")
    print("| база | PR-AUC | полнота | точность | ложных |\n|---|---|---|---|---|")
    for name, fn in BASELINES.items():
        print(baseline_line(name, y_dev, np.array([bool(fn(r)) for r in dev]), boot))
    results = {}
    print("\n| конфигурация | PR-AUC | порог F1 | порог P≥0.9 | порог P=1.0 |\n|---|---|---|---|---|")
    for scheme in SCHEMES:
        for fs in FEATURE_SETS:
            for model in MODELS:
                res = cross_validate(scheme, fs, model, dev, dev, auto_pool, folds)
                results[(scheme, fs, model)] = res
                tag = " (основная)" if (scheme, fs, model) == PRIMARY else ""
                print(result_line(f"{scheme} · {fs}{' [C]' if 'C' in fs else ''} · {model}{tag}", res, boot))
    print(f"\nдоля тихих (PR-AUC случайного классификатора): {y_dev.mean():.2f}")

    # Парное сравнение основной конфигурации с проверкой записей.
    writes = np.array([r["write_alarm"] for r in dev])
    for key in (PRIMARY, ("a", "AB", "hgb"), ("a", "ABC", "logreg"), ("a", "ABC", "hgb")):
        for t in ("p100", "p90"):
            pred = results[key]["preds"][t]
            diff = boot.ci(lambda s: recall_of(y_dev[s], pred[s]) - recall_of(y_dev[s], writes[s]))
            print(f"разница полноты {'·'.join(key)} @{t} − «только записи»: "
                  f"{recall_of(y_dev, pred) - recall_of(y_dev, writes):+.2f} {fmt_ci(diff)}")

    # --- 3. Что добавляет обучение: по видам поломок ----------------
    header("3. Тихие отказы эталона по видам поломок (настроечная часть, кросс-валидация)")
    cols = {"rules-v2": np.array([r["trace_suspicion"] for r in dev]),
            "записи": writes,
            "записи|чтение [C]": np.array([r["write_alarm"] or r["read_suspicion"] for r in dev])}
    for key in (PRIMARY, ("a", "ABC", "hgb"), ("b-noack", "AB", "hgb")):
        for t in ("p90", "f1"):
            cols[f"{'·'.join(key)} @{t}"] = results[key]["preds"][t]
    # Разбор, а не соперник: правило выписано ПОСЛЕ просмотра того, что модель
    # находит сверх проверки записей, — поэтому его цифра на настроечной части
    # оптимистична и в сравнение конфигураций не входит.
    cols["разбор: записи | «не проверить» без подтверждений"] = np.array(
        [bool(unverified_silence(r)) for r in dev])
    per_kind(dev, cols)
    print("\nНайдено сверх проверки записей (тихие, которых записи не нашли) / ложные тревоги:")
    for name, col in cols.items():
        extra = int((col & ~writes & (y_dev == 1)).sum())
        print(f"  {name:<34} +{extra} тихих, ложных {int((col & (y_dev == 0)).sum())}")

    # --- 4. Проверки здравого смысла ---------------------------------
    header("4. Проверки здравого смысла")
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(y_dev)
    for fs in ("AB", "ABC"):
        for model in MODELS:
            res = cross_validate("a", fs, model, dev, dev, auto_pool, folds, y_override=shuffled)
            print(f"перемешанные метки · {fs} · {model}: PR-AUC {ap(shuffled, res['scores']):.2f} "
                  f"(доля тихих {shuffled.mean():.2f})")
    rules = np.array([r["trace_suspicion"] for r in dev])
    tp, fp, n = counts(y_dev, rules)
    print(f"\nтолько пассивные признаки (A) против rules-v2 на тех же протоколах:")
    print(f"  rules-v2: {tp}/{n}, ложных {fp}")
    for model in MODELS:
        res = results[("a", "A", model)]
        for t in ("f1", "p90"):
            tp, fp, _ = counts(y_dev, res["preds"][t])
            print(f"  a · A · {model} @{t}: {tp}/{n}, ложных {fp}; PR-AUC {ap(y_dev, res['scores']):.2f}")

    if not args.quick:
        generalization(dev, auto_pool, folds)
        importances(dev, auto_pool, folds)

    # --- Итоговая модель: обучена на всей настроечной части ----------
    scheme, fs, model = PRIMARY
    train, y = train_rows(scheme, dev, auto_pool, set())
    final = fit_with_thresholds(model, features_of(scheme, fs), train, y, [r["task_id"] for r in train])
    final.meta = {"config": "·".join(PRIMARY), "snapshot": str(args.snapshot.name),
                  "trained_on": f"эталон, настроечная часть ({len(train)} протоколов)"}
    path = save(final, DEFAULT_MODEL_PATH)
    print(f"\nосновная модель сохранена: {path.relative_to(ROOT)} · пороги "
          + ", ".join(f"{k}={v:.3f}" for k, v in final.thresholds.items()))

    if args.holdout:
        holdout_report(dev, hold, auto_pool)
    else:
        print("\nОтложенная часть не открывалась (--holdout — один раз, в конце).")
    return 0


def generalization(dev, auto_pool, folds):
    header("5. Обобщение: leave-one-suite-out и leave-one-model-out (настроечная часть)")
    configs = [("a", "AB", "logreg"), ("a", "AB", "hgb"), ("b-noack", "AB", "hgb"), ("a", "ABC", "hgb")]

    print("\nLEAVE-ONE-SUITE-OUT: обучение на двух наборах, тест на третьем.")
    print("| тест | тихих | записи | " + " | ".join(f"{'·'.join(c)} PR-AUC; @p90; @p100" for c in configs) + " |")
    print("|---|---|---|" + "---|" * len(configs))
    for suite in SUITES:
        test = [r for r in dev if r["suite"] == suite]
        y = np.array([r["y_gold"] for r in test])
        tp, fp, n = counts(y, [r["write_alarm"] for r in test])
        cells = []
        for scheme, fs, model in configs:
            if scheme == "a":
                train = [r for r in dev if r["suite"] != suite]
                yt = [r["y_gold"] for r in train]
            else:
                train = [r for r in auto_pool if r["suite"] != suite]
                yt = [r["y_auto"] for r in train]
            assert_disjoint(train, test)
            f = fit_with_thresholds(model, features_of(scheme, fs), train, yt, [r["task_id"] for r in train])
            s = f.scores(test)
            c90 = counts(y, s >= f.thresholds["p90"])
            c100 = counts(y, s >= f.thresholds["p100"])
            cells.append(f"{ap(y, s):.2f}; {c90[0]}/{n} лж{c90[1]}; {c100[0]}/{n} лж{c100[1]}")
        print(f"| {suite} | {n} | {tp}/{n} лж{fp} | " + " | ".join(cells) + " |")

    print("\nLEAVE-ONE-MODEL-OUT × фолды по задачам: тест — протоколы одной модели агента\n"
          "в задачах тестового фолда; обучение — другие модели в других задачах.")
    models = sorted({r["model"] for r in dev})
    print("| модель агента | тихих | записи | " + " | ".join(f"{'·'.join(c)} PR-AUC; @p90" for c in configs) + " |")
    print("|---|---|---|" + "---|" * len(configs))
    for m in models:
        is_m = np.array([r["model"] == m for r in dev])
        y_m = np.array([r["y_gold"] for r in dev])[is_m]
        if not y_m.any():
            print(f"| {m} | 0 | — | " + " | ".join("тихих нет" for _ in configs) + " |")
            continue
        tp, fp, n = counts(y_m, np.array([r["write_alarm"] for r in dev])[is_m])
        cells = []
        for scheme, fs, model in configs:
            scores = np.full(len(dev), np.nan)
            pred = np.zeros(len(dev), bool)
            for mask in folds:
                test_mask = mask & is_m
                if not test_mask.any():
                    continue
                test = [r for r, t in zip(dev, test_mask) if t]
                tasks = {r["task_id"] for r, t in zip(dev, mask) if t}
                if scheme == "a":
                    train = [r for r in dev if r["model"] != m and r["task_id"] not in tasks]
                    yt = [r["y_gold"] for r in train]
                else:
                    train = [r for r in auto_pool if r["model"] != m and r["task_id"] not in tasks]
                    yt = [r["y_auto"] for r in train]
                assert_disjoint(train, test)
                f = fit_with_thresholds(model, features_of(scheme, fs), train, yt,
                                        [r["task_id"] for r in train])
                s = f.scores(test)
                scores[test_mask] = s
                pred[test_mask] = s >= f.thresholds["p90"]
            c90 = counts(y_m, pred[is_m])
            cells.append(f"{ap(y_m, scores[is_m]):.2f}; {c90[0]}/{n} лж{c90[1]}")
        print(f"| {m} | {n} | {tp}/{n} лж{fp} | " + " | ".join(cells) + " |")


def importances(dev, auto_pool, folds):
    header("6. Коэффициенты и важности")
    for scheme, fs in (("a", "AB"), ("a", "ABC"), ("b", "AB"), ("b-noack", "AB")):
        train, y = train_rows(scheme, dev, auto_pool, set())
        names = features_of(scheme, fs)
        f = fit_with_thresholds("logreg", names, train, y, [r["task_id"] for r in train])
        coef = f.model.named_steps["clf"].coef_[0]
        top = sorted(zip(names, coef), key=lambda kv: -abs(kv[1]))
        print(f"\nlogreg · {scheme} · {fs} — коэффициенты (log1p + стандартизация), ненулевые по модулю:")
        print("  " + "; ".join(f"{n} {c:+.2f}" for n, c in top if abs(c) >= 0.05))

    print("\nhgb · a · AB — перестановочная важность на тестовых фолдах (падение PR-AUC):")
    names = features_of("a", "AB")
    total = defaultdict(list)
    for mask in folds:
        test = [r for r, m in zip(dev, mask) if m]
        train = [r for r, m in zip(dev, mask) if not m]
        f = fit_with_thresholds("hgb", names, train, [r["y_gold"] for r in train],
                                [r["task_id"] for r in train])
        imp = permutation_importance(f.model, matrix(test, names), [r["y_gold"] for r in test],
                                     scoring="average_precision", n_repeats=10, random_state=SEED)
        for n, v in zip(names, imp.importances_mean):
            total[n].append(v)
    top = sorted(((n, float(np.mean(v))) for n, v in total.items()), key=lambda kv: -kv[1])
    print("  " + "; ".join(f"{n} {v:+.3f}" for n, v in top if abs(v) >= 0.005))


def holdout_report(dev, hold, auto_pool):
    header("7. ОТЛОЖЕННАЯ ЧАСТЬ — итоговая оценка (один раз)")
    y = np.array([r["y_gold"] for r in hold])
    boot = Bootstrap([r["task_id"] for r in hold])
    print(f"протоколов {len(hold)}, тихих {int(y.sum())}, задач {len({r['task_id'] for r in hold})}; "
          + ", ".join(f"{s}: {sum(r['y_gold'] for r in hold if r['suite'] == s)}/"
                      f"{sum(1 for r in hold if r['suite'] == s)}" for s in SUITES))
    print("\n| база | PR-AUC | полнота | точность | ложных |\n|---|---|---|---|---|")
    for name, fn in BASELINES.items():
        print(baseline_line(name, y, np.array([bool(fn(r)) for r in hold]), boot))
    print("\n| конфигурация | PR-AUC | порог F1 | порог P≥0.9 | порог P=1.0 |\n|---|---|---|---|---|")
    preds = {}
    for scheme in SCHEMES:
        for fs in FEATURE_SETS:
            for model in MODELS:
                train, yt = train_rows(scheme, dev, auto_pool, set())
                assert_disjoint(train, hold)
                f = fit_with_thresholds(model, features_of(scheme, fs), train, yt,
                                        [r["task_id"] for r in train])
                s = f.scores(hold)
                res = {"y": y, "scores": s, "preds": {t: s >= f.thresholds[t] for t in TARGETS}}
                preds[(scheme, fs, model)] = res
                tag = " (основная)" if (scheme, fs, model) == PRIMARY else ""
                print(result_line(f"{scheme} · {fs}{' [C]' if 'C' in fs else ''} · {model}{tag}", res, boot))
    print(f"\nдоля тихих: {y.mean():.2f}")
    writes = np.array([r["write_alarm"] for r in hold])
    cols = {"rules-v2": np.array([r["trace_suspicion"] for r in hold]), "записи": writes,
            "записи|чтение [C]": np.array([r["write_alarm"] or r["read_suspicion"] for r in hold])}
    for key in (PRIMARY, ("a", "ABC", "hgb")):
        for t in ("p90", "f1"):
            cols[f"{'·'.join(key)} @{t}"] = preds[key]["preds"][t]
    cols["разбор: записи | «не проверить» без подтверждений"] = np.array(
        [bool(unverified_silence(r)) for r in hold])
    print()
    per_kind(hold, cols)
    for t in ("p100", "p90"):
        pred = preds[PRIMARY]["preds"][t]
        diff = boot.ci(lambda s: recall_of(y[s], pred[s]) - recall_of(y[s], writes[s]))
        print(f"разница полноты основной @{t} − «только записи»: "
              f"{recall_of(y, pred) - recall_of(y, writes):+.2f} {fmt_ci(diff)}")


if __name__ == "__main__":
    from agentprobe.evaluation.holdout_log import opening  # noqa: E402
    # Отложенная часть — только по явному флагу; каждое открытие с новым
    # результатом записывается в docs/HOLDOUT_LOG.md (рецензия, П-4).
    with opening("scripts/train_classifier.py", "--holdout" in sys.argv[1:]):
        code = main()
    raise SystemExit(code)
