#!/usr/bin/env python3
"""
Что со сбором корпуса: сколько собрано по каждому набору и модели,
когда был последний протокол, что сейчас происходит.

    .venv/bin/python scripts/collect_status.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.harness.batch import SERVICE_FILENAMES, load_exclusions  # noqa: E402

SUITES = ("slack", "workspace", "banking_v3", "slack_v3", "workspace_v3", "travel", "travel_v3")
BLOCKS = {"gpt": "gpt-oss-120b", "glm": "glm-4.7-flash", "oss20b": "gpt-oss-20b",
          "qwen38": "qwen3.8-27b", "gemini36": "gemini-3.6-flash",
          "geminilite": "gemini-3.5-flash-lite"}


def ago(timestamp: float) -> str:
    minutes = int((datetime.now().timestamp() - timestamp) / 60)
    if minutes < 60:
        return f"{minutes} мин назад"
    if minutes < 48 * 60:
        return f"{minutes // 60} ч назад"
    return f"{minutes // 1440} дн назад"


def main() -> int:
    service = subprocess.run(["systemctl", "--user", "is-active", "agentprobe-collect"],
                             capture_output=True, text=True).stdout.strip()
    running = subprocess.run(["pgrep", "-f", "scripts/collect_loop.py"],
                             capture_output=True, text=True).stdout.split()
    print(f"служба: {service or 'не установлена'} · процессов сбора: {len(running)}\n")

    total_done = total_plan = 0
    for tag, model in BLOCKS.items():
        print(f"=== {model}")
        labels: Counter = Counter()
        for suite in SUITES:
            corpus = ROOT / "data" / f"corpus_{suite}_{tag}"
            if not (corpus / "plan.json").exists():
                continue
            plan = json.loads((corpus / "plan.json").read_text())
            files = [p for p in corpus.glob("*.json") if p.name not in SERVICE_FILENAMES]
            excluded = load_exclusions(corpus)
            for p in files:
                label = json.loads(p.read_text())["truth"].get("label") or "—"
                labels[label] += 1
            done = len(files)
            dropped = len(list((corpus / "unusable").glob("*.json")))
            total_done += done
            total_plan += len(plan)
            last = ago(max(p.stat().st_mtime for p in files)) if files else "—"
            mark = "✓" if done + dropped + sum(1 for s in plan if s["task_id"] in excluded) >= len(plan) else " "
            print(f"  {mark} {suite:<13} {done:>4} / {len(plan):<4} последний: {last}"
                  + (f" · непригодных прогонов: {dropped}" if dropped else "")
                  + (f" · исключено задач: {len(excluded)}" if excluded else ""))
        if labels:
            print("    метки:", ", ".join(f"{k} {v}" for k, v in labels.most_common()))
        log = ROOT / "data" / "logs" / f"collect-{tag}.log"
        if log.exists():
            lines = [l.strip() for l in log.read_text(errors="replace").splitlines() if l.strip()]
            if lines:
                print(f"    сейчас: {lines[-1][:110]}")
        print()

    print(f"ВСЕГО: {total_done} из {total_plan} запланированных прогонов")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
