"""
Журнал открытий отложенной части (рецензия 01.12.2026, П-4).

Отложенную часть открывали не один раз, а записи об этом были разбросаны
по документам («открыта один раз» в одном месте и два открытия в другом).
Теперь скрипты оценки показывают её только по явному флагу --holdout,
и каждый такой запуск с НОВЫМ результатом дописывает строку в
docs/HOLDOUT_LOG.md: дата, кто, коммит, команда, хэш напечатанного.

Повторный запуск с тем же результатом (тот же скрипт, тот же хэш вывода)
новой строки не добавляет: те же цифры ничего нового не открывают.
Что решалось после открытия — дописывается в журнал руками, это не
вычисляется.
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

import contextlib
import hashlib
import io
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = _project_root()
LOG = ROOT / "docs" / "HOLDOUT_LOG.md"
MARK = "<!-- автоматические записи: agentprobe/evaluation/holdout_log.py -->"


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


def _shown(arg: str) -> str:
    """Путь вне проекта (временный файл) — только имя: журнал лежит в репозитории."""
    path = Path(arg)
    if path.is_absolute() and not path.resolve().is_relative_to(ROOT):
        return path.name
    return arg


def record(script: str, argv: list[str], output: str, log: Path = LOG) -> bool:
    """Дописать открытие, если такого результата ещё не было. True — дописано."""
    digest = hashlib.sha256(output.encode("utf-8")).hexdigest()[:12]
    text = log.read_text(encoding="utf-8") if log.exists() else f"# Журнал отложенной части\n\n{MARK}\n"
    if f"`{script}`" in text and digest in text:
        return False
    dirty = " (+ незакоммиченные правки)" if _git("status", "--porcelain", "--untracked-files=no") else ""
    line = (f"| {date.today().isoformat()} | {_git('config', 'user.name')} | `{_git('rev-parse', '--short', 'HEAD')}`"
            f"{dirty} | `{script}` {' '.join(_shown(a) for a in argv)} | `{digest}` |\n")
    if MARK not in text:
        text += f"\n{MARK}\n"
    head, tail = text.split(MARK, 1)
    if "| дата |" not in tail:
        tail = "\n\n| дата | кто | коммит | команда | хэш вывода |\n|---|---|---|---|---|\n" + tail.lstrip("\n")
    log.write_text(head + MARK + tail.rstrip("\n") + "\n" + line, encoding="utf-8")
    return True


class _Tee(io.TextIOBase):
    def __init__(self, stream) -> None:
        self.stream, self.buffer = stream, io.StringIO()

    def write(self, text: str) -> int:
        self.stream.write(text)
        return self.buffer.write(text)

    def flush(self) -> None:
        self.stream.flush()


@contextlib.contextmanager
def opening(script: str, enabled: bool = True):
    """
    Всё, что напечатано внутри, — результат открытия: по выходе из блока
    он записывается в журнал. enabled=False — ничего не делает (запуск без
    --holdout).
    """
    if not enabled:
        yield
        return
    tee = _Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        yield
    if record(script, sys.argv[1:], tee.buffer.getvalue()):
        print(f"\nоткрытие отложенной части записано в {LOG.relative_to(ROOT)} — "
              f"допишите туда, что решалось после")
