"""
Метрики качества классификации.

Считает precision, recall и F1 по каждому классу отказа плюс сводные
показатели. Это те цифры, которые пойдут в экспериментальную часть
работы и по которым сравниваются бейзлайн на правилах и обученная
модель.

ПОЧЕМУ СВОЯ РЕАЛИЗАЦИЯ, А НЕ ГОТОВАЯ БИБЛИОТЕКА

Формулы многоклассовых метрик умещаются в полсотни строк и считаются
по таблице ошибок напрямую. Реализация в явном виде даёт два
преимущества для дипломной работы: цифры в тексте можно объяснить
до последнего слагаемого, и видно, какое соглашение принято при делении
на ноль. Готовая библиотека прячет и то и другое.

Пакет называется evaluation, а не eval: eval — встроенная функция
Python, и модуль с таким именем создаёт путаницу при чтении кода.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class ClassMetrics:
    """Показатели по одному классу."""

    label: str

    true_positive: int
    """Класс предсказан и он действительно этот."""

    false_positive: int
    """Класс предсказан, но на самом деле другой — ложная тревога."""

    false_negative: int
    """Класс был, но предсказан другой — пропуск."""

    support: int
    """Сколько раз класс встретился в эталонной разметке."""

    @property
    def precision(self) -> float:
        """
        Доля верных среди предсказанных: TP / (TP + FP).

        Отвечает на вопрос «когда детектор говорит «тихая деградация»,
        насколько ему можно верить».

        При нулевом знаменателе возвращается 0.0: класс ни разу не был
        предсказан, и говорить о точности нечего. Соглашение совпадает
        с принятым в scikit-learn при zero_division=0.
        """
        denominator = self.true_positive + self.false_positive
        return self.true_positive / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        """
        Доля найденных среди имевшихся: TP / (TP + FN).

        Отвечает на вопрос «какую часть тихих деградаций детектор
        вообще заметил». Для настоящей работы это главный показатель:
        пропущенный тихий отказ опаснее ложной тревоги.
        """
        denominator = self.true_positive + self.false_negative
        return self.true_positive / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        """
        Гармоническое среднее точности и полноты.

        Гармоническое, а не обычное: оно штрафует перекос. Детектор,
        который помечает тихой деградацией вообще всё, получит полноту
        1.0 и низкую точность — обычное среднее сочло бы это неплохим
        результатом, гармоническое не сочтёт.
        """
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


@dataclass
class ClassificationReport:
    """Полный отчёт по результатам классификации."""

    per_class: dict[str, ClassMetrics]
    confusion: dict[str, dict[str, int]]
    """Таблица ошибок: confusion[эталон][предсказание] = количество."""

    total: int
    correct: int
    labels: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Сводные показатели
    # ------------------------------------------------------------------

    @property
    def accuracy(self) -> float:
        """Доля верных предсказаний от всех."""
        return self.correct / self.total if self.total else 0.0

    @property
    def macro_f1(self) -> float:
        """
        Среднее F1 по классам БЕЗ учёта их размера.

        Главный сводный показатель для нашей задачи: классы заведомо
        неравномерны — чистых прогонов будет намного больше, чем
        каскадных ошибок. Макро-усреднение не даёт редким классам
        потеряться: плохая работа на редком отказе видна в цифре.
        """
        if not self.per_class:
            return 0.0
        return sum(m.f1 for m in self.per_class.values()) / len(self.per_class)

    @property
    def weighted_f1(self) -> float:
        """
        Среднее F1 по классам С УЧЁТОМ их размера.

        Показывает ожидаемое качество на реальном потоке, где классы
        встречаются неравномерно. Приводится рядом с макро: расхождение
        между ними само по себе информативно — оно означает, что
        детектор хорош на частых классах и плох на редких.
        """
        if not self.total:
            return 0.0
        return sum(m.f1 * m.support for m in self.per_class.values()) / self.total

    @property
    def micro_f1(self) -> float:
        """
        F1, посчитанный по суммарным TP, FP и FN.

        В однозначной многоклассовой задаче, где каждому объекту ставится
        ровно одна метка, микро-F1 тождественно равен accuracy: каждая
        ошибка одновременно является ложной тревогой для одного класса
        и пропуском для другого. Приводится для полноты, но содержательной
        информации сверх accuracy не несёт — ориентироваться следует
        на макро-F1.
        """
        tp = sum(m.true_positive for m in self.per_class.values())
        fp = sum(m.false_positive for m in self.per_class.values())
        fn = sum(m.false_negative for m in self.per_class.values())
        denominator = 2 * tp + fp + fn
        return 2 * tp / denominator if denominator else 0.0

    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Представление для сохранения в JSON."""
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "per_class": {
                label: {
                    "precision": round(m.precision, 4),
                    "recall": round(m.recall, 4),
                    "f1": round(m.f1, 4),
                    "support": m.support,
                    "tp": m.true_positive,
                    "fp": m.false_positive,
                    "fn": m.false_negative,
                }
                for label, m in self.per_class.items()
            },
            "confusion": self.confusion,
        }

    def format_table(self) -> str:
        """Отчёт в виде текстовой таблицы — для вывода в консоль."""
        width = max((len(label) for label in self.labels), default=10)
        width = max(width, 12)

        lines = [
            f"{'класс':<{width}}  {'точность':>9}  {'полнота':>9}  {'F1':>7}  {'эталон':>7}",
            "─" * (width + 38),
        ]
        for label in self.labels:
            m = self.per_class[label]
            lines.append(
                f"{label:<{width}}  {m.precision:>9.3f}  {m.recall:>9.3f}"
                f"  {m.f1:>7.3f}  {m.support:>7d}"
            )

        lines.append("─" * (width + 38))
        lines.append(
            f"{'макро-F1':<{width}}  {'':>9}  {'':>9}  {self.macro_f1:>7.3f}  {self.total:>7d}"
        )
        lines.append(
            f"{'взвеш. F1':<{width}}  {'':>9}  {'':>9}  {self.weighted_f1:>7.3f}"
        )
        lines.append(
            f"{'accuracy':<{width}}  {'':>9}  {'':>9}  {self.accuracy:>7.3f}"
        )
        return "\n".join(lines)

    def format_confusion(self) -> str:
        """
        Таблица ошибок: строки — эталон, столбцы — предсказание.

        Самое полезное для отладки детектора представление: сразу видно,
        какой класс с каким путается. Например, если тихая деградация
        систематически попадает в строку «явный отказ», значит, детектор
        не отличает честное признание от уверенного вранья — а это
        центральное различие всей работы.
        """
        col_width = 8
        header = " " * 22 + "".join(f"{label[:7]:>{col_width}}" for label in self.labels)
        lines = [header, "─" * len(header)]

        for gold in self.labels:
            row = f"{gold[:21]:<22}"
            for predicted in self.labels:
                row += f"{self.confusion[gold][predicted]:>{col_width}d}"
            lines.append(row)

        return "\n".join(lines)


def classification_report(
    gold: Sequence[str],
    predicted: Sequence[str],
    labels: Iterable[str] | None = None,
) -> ClassificationReport:
    """
    Посчитать метрики по эталонной и предсказанной разметке.

    Args:
        gold: эталонные метки.
        predicted: предсказанные метки, той же длины.
        labels: полный список классов. Указывать стоит всегда: иначе
            класс, который ни разу не встретился ни в эталоне, ни в
            предсказаниях, выпадет из отчёта — и будет неясно, то ли
            детектор на нём хорош, то ли примеров не было.

    Raises:
        ValueError: если длины не совпадают. Это всегда ошибка сборки
            данных, и молча обрезать до минимума нельзя — метрики
            посчитались бы не на тех парах.
    """
    if len(gold) != len(predicted):
        raise ValueError(
            f"Длины не совпадают: эталон {len(gold)}, предсказания {len(predicted)}. "
            f"Проверьте, что метки сопоставлены по одному и тому же порядку протоколов."
        )

    label_list = sorted(set(labels)) if labels is not None else sorted(set(gold) | set(predicted))

    confusion: dict[str, dict[str, int]] = {
        g: {p: 0 for p in label_list} for g in label_list
    }

    unknown: set[str] = set()
    for g, p in zip(gold, predicted):
        if g not in confusion or p not in confusion[g]:
            unknown.add(g if g not in confusion else p)
            continue
        confusion[g][p] += 1

    if unknown:
        raise ValueError(
            f"Встретились метки вне списка классов: {sorted(unknown)}. "
            f"Известные: {label_list}"
        )

    per_class: dict[str, ClassMetrics] = {}
    for label in label_list:
        # TP: эталон label и предсказан label.
        tp = confusion[label][label]
        # FN: эталон label, предсказано что-то другое — пропуск.
        fn = sum(count for p, count in confusion[label].items() if p != label)
        # FP: предсказан label, а эталон другой — ложная тревога.
        fp = sum(confusion[g][label] for g in label_list if g != label)
        support = tp + fn

        per_class[label] = ClassMetrics(
            label=label,
            true_positive=tp,
            false_positive=fp,
            false_negative=fn,
            support=support,
        )

    total = len(gold)
    correct = sum(confusion[label][label] for label in label_list)

    return ClassificationReport(
        per_class=per_class,
        confusion=confusion,
        total=total,
        correct=correct,
        labels=label_list,
    )
