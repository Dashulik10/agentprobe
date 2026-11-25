"""
Командная строка `agentprobe` и старые scripts/*.py: те же команды,
одна реализация (agentprobe/commands/).
"""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from agentprobe import FalseSuccess
from agentprobe.cli import COMMANDS, main
from agentprobe.commands.inspect_run import load_monitor
from agentprobe.monitor import SilentFailureMonitor
from examples.toy_agent.agent import scripted_agent
from examples.toy_agent.bank import snapshot_environment

ROOT = Path(__file__).resolve().parent.parent


def run_cli(*argv):
    out = io.StringIO()
    with redirect_stdout(out):
        code = main(list(argv))
    return code, out.getvalue()


class CliTest(unittest.TestCase):
    def test_справка(self):
        code, out = run_cli("--help")
        self.assertEqual(code, 0)
        for name in COMMANDS:
            self.assertIn(name, out)

    def test_неизвестная_команда(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["нет-такой"]), 2)

    def test_inspect_своей_среды(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, mutation in (("clean", None), ("broken", FalseSuccess("send_money"))):
                snapshot_environment().run(scripted_agent, mutation).save(Path(tmp) / f"{name}.json")
            code, out = run_cli("inspect", *sorted(map(str, Path(tmp).glob("*.json"))),
                                "--monitor", "examples.toy_agent.bank:snapshot_environment",
                                "--only", "alarm")
        self.assertEqual(code, 0)
        self.assertIn("broken.json", out)
        self.assertNotIn("clean.json", out)
        self.assertIn("ИТОГО: ТРЕВОГА: тихий отказ 1, чисто 1", out)

    def test_load_monitor_варианты(self):
        for spec in ("examples.toy_agent.bank:snapshot_environment",
                     "examples/toy_agent/bank.py:readers_environment"):
            self.assertIsInstance(load_monitor(spec), SilentFailureMonitor)
        with self.assertRaises(SystemExit):
            load_monitor("examples.toy_agent.bank")

    def test_старые_скрипты_работают(self):
        for script in ("inspect_run", "preflight", "evaluate_system"):
            done = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{script}.py"), "--help"],
                                  capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f"usage: {script}.py", done.stdout)


if __name__ == "__main__":
    unittest.main()
