"""
Корень проекта — где лежат data/, docs/, models/.

До 01.12.2026 каждый модуль считал его как Path(__file__).parents[2]:
это верно, только пока пакет установлен с -e (из исходников). После
обычной установки (pip install .) пакет лежит в site-packages, и корень
указывал бы туда (рецензия, П-9).

Теперь по порядку:
    1. переменная окружения AGENTPROBE_ROOT;
    2. каталог исходников, если пакет запущен из них (рядом pyproject.toml);
    3. текущий каталог или ближайший родитель, где есть docs/ и data/
       (запуск из корня репозитория при обычной установке);
    4. текущий каталог.
Ядру (перехват, протокол, проверяющий) корень не нужен — только скриптам
оценки, которым нужны данные репозитория.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def project_root() -> Path:
    env = os.environ.get("AGENTPROBE_ROOT")
    if env:
        return Path(env).resolve()
    source = Path(__file__).resolve().parent.parent
    if (source / "pyproject.toml").exists():
        return source
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "docs").is_dir() and (candidate / "data").is_dir():
            return candidate
    return cwd
