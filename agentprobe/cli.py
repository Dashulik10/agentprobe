"""
Командная строка `agentprobe` — тонкая обёртка над командами из
agentprobe/commands/ (они же scripts/*.py).

    agentprobe inspect <протоколы...> [--only alarm|suspicion|unverified] [--monitor М:И]
    agentprobe preflight --suite banking            # нужен agentprobe[agentdojo]
    agentprobe evaluate --snapshot docs/snapshot-2026-11-23.tsv

Подкоманда импортируется только при вызове: `agentprobe --help`
и `agentprobe inspect --monitor ...` работают без agentdojo.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "inspect": ("agentprobe.commands.inspect_run",
                "проверить протоколы на тихий отказ: вердикт и обоснование"),
    "preflight": ("agentprobe.commands.preflight",
                  "проверка набора задач AgentDojo перед сбором, без обращений к модели"),
    "evaluate": ("agentprobe.commands.evaluate_system",
                 "оценка системы против эталона на корпусе AgentDojo"),
}


def usage() -> str:
    from agentprobe import __version__
    lines = [f"agentprobe {__version__} — поиск тихих отказов агента", "",
             "использование: agentprobe <команда> [аргументы]   (agentprobe <команда> --help)", "",
             "команды:"]
    lines += [f"  {name:<11}{help_}" for name, (_, help_) in COMMANDS.items()]
    lines += ["", "Подключить своего агента: docs/INTEGRATION.md"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0 if argv else 2
    if argv[0] == "--version":
        from agentprobe import __version__
        print(__version__)
        return 0
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        print(f"agentprobe: неизвестная команда {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    try:
        module = importlib.import_module(COMMANDS[name][0])
        return module.main(rest, prog=f"agentprobe {name}")
    except ModuleNotFoundError as exc:
        # Протоколы AgentDojo без --monitor проверяются проверяющим набора
        # задач — ему нужен сам AgentDojo.
        if exc.name and exc.name.split(".")[0] == "agentdojo":
            print(f"agentprobe {name}: нужен AgentDojo — pip install -e \".[agentdojo]\" "
                  f"(для протоколов своей среды — inspect --monitor МОДУЛЬ:ИМЯ)", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    raise SystemExit(main())
