#!/usr/bin/env python3
"""
То же, что `agentprobe inspect`: код живёт в agentprobe/commands/inspect_run.py,
здесь — запуск без установки пакета, как раньше:

    .venv/bin/python scripts/inspect_run.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentprobe.commands.inspect_run import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
