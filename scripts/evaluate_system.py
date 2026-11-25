#!/usr/bin/env python3
"""
То же, что `agentprobe evaluate`: код живёт в agentprobe/commands/evaluate_system.py,
здесь — запуск без установки пакета, как раньше:

    .venv/bin/python scripts/evaluate_system.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentprobe.commands.evaluate_system import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
