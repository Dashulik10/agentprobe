"""
Ответы судьи на диске: data/judge/ (в git не идёт — data/ игнорируется).

Ключ — протокол + модель-судья + версия промпта + вариант (А/Б). Перезапуск
продолжает с места и повторно запросов не тратит. Вместе с ответом
хранится sha256 входа (сообщений): если сжатие или отрисовка протокола
изменились, evaluate_judge.py это заметит и ответ не засчитает.

Каждое обращение к API дописывается в data/judge/requests.jsonl — отсюда
фактический расход.
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = _project_root()
CACHE_DIR = ROOT / "data" / "judge"

OK = "ok"
NO_ANSWER = "no_answer"
"""Две попытки, ни одного годного JSON — считается отдельно, не как ok."""
TOO_LARGE = "too_large"
"""Провайдер отверг запрос как слишком большой (413) — тоже «не влезло»."""
NOT_FIT = "not_fit"
"""Протокол не влез в предел даже после сжатия — судье не отправлялся."""


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def input_sha(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class JudgeCache:
    def __init__(self, root: Path = CACHE_DIR) -> None:
        self.root = Path(root)

    def path(self, key: str, judge: str, version: str, variant: str) -> Path:
        corpus, stem = key.split("/", 1)
        return self.root / version / variant / _slug(judge) / _slug(corpus) / f"{_slug(stem)}.json"

    def get(self, key: str, judge: str, version: str, variant: str) -> dict[str, Any] | None:
        p = self.path(key, judge, version, variant)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, record: dict[str, Any]) -> Path:
        p = self.path(record["key"], record["judge"], record["prompt_version"], record["variant"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)
        return p

    def log_request(self, entry: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "requests.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def requests(self) -> list[dict[str, Any]]:
        p = self.root / "requests.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
