"""`python -m agentprobe …` — то же, что команда `agentprobe`, без установки точки входа."""

from agentprobe.cli import main

raise SystemExit(main())
