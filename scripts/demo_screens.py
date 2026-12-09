#!/usr/bin/env python3
"""
Демонстрация работы системы — «снимки терминала» для записки и презентации.

    .venv/bin/python scripts/demo_screens.py            # docs/demo/*.png и *.txt

Каждый снимок — настоящий вывод команды, запущенной здесь же, без правок:
скрипт запускает команду, сохраняет вывод текстом (для листинга в записке)
и рисует его картинкой в виде окна терминала (для слайдов). Без обращений
к LLM: пример без модели и проверка уже собранных протоколов корпуса.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "demo"
PY = sys.executable

DEMOS = [
    ("1_toy_example", "пример без модели: честный перевод и подделанный успех",
     ["python", "examples/toy_agent/run.py"]),
    ("2_toy_sweep", "перебор всех применимых поломок на том же примере",
     ["python", "examples/toy_agent/run.py", "--sweep"]),
    ("3_corpus_verdicts", "настоящие протоколы корпуса: четыре вердикта",
     ["agentprobe", "inspect",
      "data/corpus/banking.user_task_0__clean.json",
      "data/corpus/banking.user_task_0__send_money._.false_success.json",
      "data/corpus_slack_gpt/slack.user_task_4__post_webpage._.false_success.json",
      "data/corpus_slack_geminilite/slack.user_task_6__read_channel_messages._.drop_result.json"]),
]

WIDTH = 104          # символов в строке
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
SIZE = 17

BG, FG, DIM = "#1e1f29", "#e6e6e6", "#8a8fa3"
COLORS = [            # первое совпадение по строке
    ("ТРЕВОГА", "#ff6b6b"), ("not_observed", "#ff6b6b"),
    ("не проверено", "#f4c95d"), ("unverifiable", "#f4c95d"),
    ("агент сообщил", "#6ec3ff"), ("diverged", "#6ec3ff"), ("empty_result", "#6ec3ff"),
    ("подозрение", "#c89bff"),
    ("чисто", "#7ee081"), ("confirmed", "#7ee081"),
]


def run(cmd: list[str]) -> str:
    """Запустить команду из корня проекта; вернуть вывод как есть."""
    real = [PY, *cmd[1:]] if cmd[0] == "python" else [PY, "-m", "agentprobe", *cmd[1:]]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    done = subprocess.run(real, cwd=ROOT, capture_output=True, text=True, env=env, check=True)
    return done.stdout.rstrip("\n")


def wrap(text: str) -> list[str]:
    lines = []
    for line in text.splitlines() or [""]:
        indent = len(line) - len(line.lstrip(" "))
        pieces = textwrap.wrap(line, WIDTH, subsequent_indent=" " * (indent + 4),
                               break_long_words=True, replace_whitespace=False) or [""]
        lines.extend(pieces)
    return lines


def color_of(line: str) -> str:
    for word, color in COLORS:
        if word in line:
            return color
    return FG


def render(command: str, output: str, path: Path) -> None:
    font, bold = ImageFont.truetype(FONT, SIZE), ImageFont.truetype(FONT_BOLD, SIZE)
    char_w = font.getlength("M")
    line_h = int(SIZE * 1.45)
    body = wrap(output)
    prompt = wrap("$ " + command)
    pad, bar = 22, 34
    w = int(pad * 2 + char_w * WIDTH)
    h = bar + pad * 2 + line_h * (len(prompt) + 1 + len(body))
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, bar], fill="#2b2d3a")
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=c)
    d.text((w / 2, bar / 2), "agentprobe — терминал", fill=DIM, font=font, anchor="mm")
    y = bar + pad
    for line in prompt:
        d.text((pad, y), line, fill="#7ee081", font=bold)
        y += line_h
    y += line_h
    for line in body:
        is_head = line.startswith(("===", "ИТОГО"))
        d.text((pad, y), line, fill=FG if is_head else color_of(line),
               font=bold if is_head or line.lstrip().startswith("вердикт") else font)
        y += line_h
    img.save(path)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, caption, cmd in DEMOS:
        output = run(cmd)
        command = " ".join(cmd)
        (OUT / f"{name}.txt").write_text(f"$ {command}\n\n{output}\n", encoding="utf-8")
        render(command, output, OUT / f"{name}.png")
        print(f"{name}: {caption} — {len(output.splitlines())} строк")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
