"""
Хранилище ручной разметки.

Разметка — самые дорогие данные проекта: каждая строка стоит минут
внимательного чтения протокола, и восстановить её нельзя. Поэтому:

  * файл только дописывается, ничего не перезаписывается. Исправление
    ответа — новая строка; в расчётах берётся последняя по времени.
    Так видна вся история, и случайная ошибка не уничтожает прежнее;
  * каждая запись сбрасывается на диск сразу (fsync): падение сервера
    или выключение ноутбука не теряют сделанное;
  * файл хранится в репозитории (исключение в .gitignore), в отличие
    от протоколов: протоколы можно собрать заново, разметку — нет.

Формат — JSON Lines, по записи на строку.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Annotation:
    item: str
    """Идентификатор протокола: «каталог корпуса/имя файла без .json»."""

    round: int
    """1 — основная разметка; 2 — повторная, для оценки самосогласованности."""

    labeler: str
    answers: dict[str, str]
    label: str
    """Метка, выведенная из ответов (questionnaire.derive_label)."""

    oracle_solved: bool
    """Вердикт оракула на момент разметки — для оценки самого оракула."""

    auto_label: str
    """Автоматическая метка. Хранится для сравнения, разметчику НЕ показывается."""

    note: str = ""
    seconds: float = 0.0
    """Сколько времени ушло на протокол — для планирования объёма разметки."""

    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AnnotationStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, annotation: Annotation) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(annotation), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def all(self) -> list[Annotation]:
        if not self.path.exists():
            return []
        result = []
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                result.append(Annotation(**json.loads(line)))
            except (json.JSONDecodeError, TypeError) as exc:
                # Повреждённая строка не должна прятать остальную разметку,
                # но и молча пропускаться не должна.
                raise ValueError(f"{self.path}:{number}: повреждённая запись — {exc}") from exc
        return result

    def latest(self, round_: int | None = None) -> dict[tuple[str, int], Annotation]:
        """Последняя запись по каждой паре (протокол, раунд)."""
        result: dict[tuple[str, int], Annotation] = {}
        for annotation in self.all():
            if round_ is not None and annotation.round != round_:
                continue
            result[(annotation.item, annotation.round)] = annotation
        return result

    def labelled(self, round_: int) -> set[str]:
        return {item for item, r in self.latest(round_) if r == round_}

