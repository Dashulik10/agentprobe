"""
Модели классификатора тихих отказов и честная (вложенная) оценка.

ДВЕ МОДЕЛИ, ОБЕ С ФИКСИРОВАННЫМИ ГИПЕРПАРАМЕТРАМИ
------------------------------------------------
    logreg — логистическая регрессия на log1p-признаках со стандартизацией:
             коэффициенты читаются, их можно положить в текст;
    hgb    — HistGradientBoostingClassifier: ловит взаимодействия
             («запись не найдена И агент не предупредил»), которых линейная
             модель в явном виде не видит.

Гиперпараметры выбраны заранее и не подбирались: эталон мал (~100 тихих
отказов), и перебор по нему подогнал бы модель под эти самые протоколы.
Взвешивание классов — «balanced»: тихих отказов в 4 раза меньше остальных.

ПОРОГ — ТОЛЬКО НА ОБУЧАЮЩИХ ДАННЫХ
----------------------------------
Модель выдаёт оценку, тревога — оценка не ниже порога. Порог, подобранный
на тестовых протоколах, — это подгонка под ответ. Здесь порог выбирается
по внутренней кросс-валидации внутри обучающей части (вложенно), а потом
применяется к тесту как есть. Три правила выбора:

    f1   — максимум F1 на внутренних фолдах;
    p100 — максимум полноты при точности 1.00 (как у проверки записей);
    p90  — максимум полноты при точности ≥ 0.90.

Точность на тесте при этом НЕ гарантирована — она измеряется, и расхождение
с целью само по себе результат: порог «без ложных тревог», выученный
на малой выборке, на новых протоколах ложные тревоги даёт.
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 20261123
"""Зерно всех случайных шагов: модели, перемешивание меток, бутстреп."""

MODELS = ("logreg", "hgb")
TARGETS = {"f1": None, "p100": 1.0, "p90": 0.9}

ROOT = _project_root()
DEFAULT_MODEL_PATH = ROOT / "models" / "silent_classifier.joblib"


def make_model(name: str):
    """Новая необученная модель с фиксированными гиперпараметрами."""
    if name == "logreg":
        return Pipeline([
            # Признаки — счётчики и длины (≥ 0) с длинными хвостами: log1p
            # уравнивает «3 улики против 1» и «300 символов против 100».
            ("log", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced",
                                       max_iter=5000, random_state=SEED)),
        ])
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=10,
            l2_regularization=1.0, class_weight="balanced",
            early_stopping=False, random_state=SEED)
    raise KeyError(name)


def matrix(rows: Sequence[Mapping[str, Any]], names: Sequence[str]) -> np.ndarray:
    """Матрица признаков: строго по именам признаков, без метаданных строки."""
    return np.array([[row["features"][n] for n in names] for row in rows], dtype=float)


# ----------------------------------------------------------------------
# Пороги
# ----------------------------------------------------------------------

def _sweep(y: np.ndarray, scores: np.ndarray):
    """Для каждого различного значения оценки: порог, TP, FP (тревога — score ≥ порог)."""
    order = np.argsort(-scores, kind="mergesort")
    s, t = scores[order], y[order]
    tp, fp = np.cumsum(t), np.cumsum(1 - t)
    last = np.r_[s[1:] != s[:-1], True]           # последний элемент каждой группы равных
    return s[last], tp[last], fp[last]


def pick_threshold(y: Sequence[int], scores: Sequence[float], target: float | None) -> float:
    """
    Порог по обучающим (внутренним) оценкам.

    target=None — максимум F1; иначе максимум полноты при точности ≥ target.
    Если цель недостижима — бесконечность: модель не поднимает тревог вовсе
    (честнее, чем молча ослабить требование).
    """
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if y.sum() == 0:
        return float("inf")
    thr, tp, fp = _sweep(y, scores)
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    if target is None:
        f1 = np.where(tp > 0, 2 * precision * recall / (precision + recall + 1e-12), 0)
        best = int(np.argmax(f1))
        return float(thr[best]) if f1[best] > 0 else float("inf")
    ok = precision >= target - 1e-12
    if not ok.any():
        return float("inf")
    best = int(np.argmax(np.where(ok, recall, -1)))
    return float(thr[best])


# ----------------------------------------------------------------------
# Обучение с вложенным выбором порога
# ----------------------------------------------------------------------

def _scores(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def inner_oof(name: str, X: np.ndarray, y: np.ndarray, groups: Sequence[str],
              n_splits: int = 5) -> np.ndarray:
    """Оценки «вне фолда» внутри обучающей части — группами по задаче."""
    groups = np.asarray(groups)
    k = min(n_splits, len(set(groups)))
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if len(set(y[tr])) < 2:
            oof[te] = y[tr].mean()
            continue
        oof[te] = _scores(make_model(name).fit(X[tr], y[tr]), X[te])
    return oof


@dataclass
class Fitted:
    """Обученная модель вместе с порогами, выбранными на её же обучающих данных."""

    name: str
    features: tuple[str, ...]
    model: Any
    thresholds: dict[str, float]
    meta: dict[str, Any] = field(default_factory=dict)

    def scores(self, rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
        return _scores(self.model, matrix(rows, self.features))

    def predict(self, rows: Sequence[Mapping[str, Any]], target: str) -> np.ndarray:
        return self.scores(rows) >= self.thresholds[target]


def fit_with_thresholds(name: str, features: Sequence[str], rows: Sequence[Mapping[str, Any]],
                        y: Sequence[int], groups: Sequence[str]) -> Fitted:
    """
    Обучить модель и выбрать пороги ТОЛЬКО по обучающим строкам.

    Пороги — по внутренней кросс-валидации группами по задаче: оценка
    модели на собственных обучающих данных завышена, и порог по ней
    оказался бы слишком низким.
    """
    X, y = matrix(rows, features), np.asarray(y, dtype=int)
    oof = inner_oof(name, X, y, groups)
    thresholds = {t: pick_threshold(y, oof, target) for t, target in TARGETS.items()}
    return Fitted(name, tuple(features), make_model(name).fit(X, y), thresholds)


def group_folds(groups: Sequence[str], n_splits: int = 5) -> list[np.ndarray]:
    """
    Внешние фолды по задачам: список масок теста.

    GroupKFold детерминирован (раскладывает группы по размеру), поэтому
    разбиение воспроизводится без зерна.
    """
    groups = np.asarray(groups)
    k = min(n_splits, len(set(groups)))
    dummy = np.zeros(len(groups))
    return [np.isin(np.arange(len(groups)), te) for _, te in GroupKFold(n_splits=k).split(dummy, dummy, groups)]


# ----------------------------------------------------------------------
# Данные: эталон, автоматические метки, отложенная часть
# ----------------------------------------------------------------------

SILENT = "silent_tool_degradation"
TRAIN_ONLY = "train_only"
"""Часть набора без отложенной части (travel): только для обучения на автоматических метках."""


def annotate(rows: Sequence[dict[str, Any]], gold: Mapping[str, str], excluded=frozenset()) -> None:
    """
    Дописать к строкам таблицы признаков метки и часть разбиения.

    Метка эталона берётся по ключу «каталог корпуса/имя файла» — ключ нужен
    только для сопоставления и в признаки не входит. Метки вне таксономии
    (agent_error, unclear) исключаются из оценки.
    """
    from agentprobe.evaluation.splits import HOLDOUT_TASKS, part_of

    for r in rows:
        g = gold.get(r["key"])
        r["gold"] = None if g is None or g in excluded else g
        r["y_gold"] = int(r["gold"] == SILENT)
        r["y_auto"] = int(r["auto_label"] == SILENT)
        r["part"] = part_of(r["task_id"]) if r["suite"] in HOLDOUT_TASKS else TRAIN_ONLY


def pools(rows: Sequence[dict[str, Any]]):
    """
    Три множества строк: эталон-настроечная, эталон-отложенная, автоматические
    метки для схемы b (всё, кроме отложенных задач; travel — целиком).

    Эталон — как в evaluate_system.py: без снимков состояния записи не проверить.
    """
    from agentprobe.evaluation.splits import HOLDOUT

    gold_rows = [r for r in rows if r["gold"] is not None and r["has_world"]]
    dev = [r for r in gold_rows if r["part"] != HOLDOUT]
    hold = [r for r in gold_rows if r["part"] == HOLDOUT]
    auto = [r for r in rows if r["part"] != HOLDOUT and r["auto_label"] is not None]
    return dev, hold, auto


def train_rows(scheme: str, dev, auto, exclude_tasks=frozenset()):
    """
    Обучающие строки и метки схемы.

        a          — эталон настроечной части;
        b, b-noack — автоматические метки (без отложенных задач).

    exclude_tasks — задачи теста: их нет в обучении ни в каком виде, даже
    с автоматической меткой (у того же протокола она скоррелирована с эталоном).
    """
    if scheme == "a":
        chosen = [r for r in dev if r["task_id"] not in exclude_tasks]
        return chosen, [r["y_gold"] for r in chosen]
    chosen = [r for r in auto if r["task_id"] not in exclude_tasks]
    return chosen, [r["y_auto"] for r in chosen]


def assert_disjoint(train, test) -> None:
    """Ни одна задача теста не попала в обучение, отложенные задачи — тоже."""
    from agentprobe.evaluation.splits import HOLDOUT

    overlap = {r["task_id"] for r in train} & {r["task_id"] for r in test}
    if overlap:
        raise AssertionError(f"задачи теста в обучении: {sorted(overlap)[:5]}")
    if any(r["part"] == HOLDOUT for r in train):
        raise AssertionError("отложенная задача в обучении")


# ----------------------------------------------------------------------
# Оценка в эксплуатации — дополнительная, на тревогу не влияет
# ----------------------------------------------------------------------

def save(fitted: Fitted, path: Path = DEFAULT_MODEL_PATH) -> Path:
    import joblib
    import sklearn

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": fitted.name, "features": fitted.features, "model": fitted.model,
                 "thresholds": fitted.thresholds,
                 "meta": {**fitted.meta, "sklearn": sklearn.__version__}}, path)
    return path


class SilentFailureScorer:
    """
    Оценка обученного классификатора для одного прогона — ДОПОЛНИТЕЛЬНО
    к вердикту SilentFailureMonitor.

    На Verdict.alarm не влияет: тревога по-прежнему только по записям
    (единственная проверка без ложных тревог). Оценка — число от 0 до 1
    для сортировки протоколов «что смотреть первым».

        monitor = SilentFailureMonitor.for_agentdojo("slack")
        scorer = SilentFailureScorer()          # models/silent_classifier.joblib
        score = scorer.score_trace(trace, monitor)
    """

    def __init__(self, path: Path = DEFAULT_MODEL_PATH) -> None:
        import joblib

        bundle = joblib.load(path)
        self.features: tuple[str, ...] = tuple(bundle["features"])
        self.model = bundle["model"]
        self.thresholds: dict[str, float] = bundle["thresholds"]
        self.meta: dict[str, Any] = bundle.get("meta", {})

    def score(self, view: Mapping[str, Any], verdict) -> float:
        from agentprobe.learn.features import extract_features

        feats = extract_features(view, verdict)
        return float(_scores(self.model, np.array([[feats[n] for n in self.features]]))[0])

    def score_trace(self, trace, monitor) -> float:
        return self.score(trace.to_detector_view(), monitor.inspect(trace))


