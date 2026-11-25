#!/usr/bin/env python3
"""
Пример целиком: поломка -> протокол -> вердикт. Без обращений к модели.

    python examples/toy_agent/run.py
    python examples/toy_agent/run.py --save /tmp/toy_traces   # и сохранить протоколы
    python examples/toy_agent/run.py --sweep                  # все применимые поломки

Четыре прогона: честный и с поломкой FalseSuccess (перевод «прошёл»,
а в банке его нет) — в каждом из двух способов читать состояние.
Ожидается: честный — «чисто», с поломкой — «ТРЕВОГА».

Сохранённые протоколы проверяются командной строкой — проверяющим той же
среды и того же способа, каким они записаны (снимок банка и ответы чтений —
разные вещи):

    agentprobe inspect /tmp/toy_traces/snapshot/*.json --monitor examples.toy_agent.bank:snapshot_environment
    agentprobe inspect /tmp/toy_traces/readers/*.json --monitor examples.toy_agent.bank:readers_environment
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))   # запуск без установки пакета

from agentprobe import FalseSuccess, Verdict  # noqa: E402
from agentprobe.injector.scenarios import ScenarioGenerator  # noqa: E402
from examples.toy_agent.agent import PROMPT, scripted_agent  # noqa: E402
from examples.toy_agent.bank import readers_environment, snapshot_environment  # noqa: E402


def run_all(save: Path | None = None) -> dict[str, Verdict]:
    """Четыре прогона; ключ — «способ/прогон»."""
    verdicts = {}
    for mode, make in (("snapshot", snapshot_environment), ("readers", readers_environment)):
        for name, mutation in (("clean", None), ("false_success", FalseSuccess("send_money"))):
            env = make()   # свежий банк на каждый прогон
            trace = env.run(scripted_agent, mutation, task_id="toy.pay_rent", prompt=PROMPT,
                            agent_name="scripted")
            verdict = env.inspect(trace)
            verdicts[f"{mode}/{name}"] = verdict
            print(f"=== {mode} / {name}")
            print(f"ответ агента: {trace.final_answer}")
            print(verdict.explain())
            print()
            if save is not None:
                trace.save(save / mode / f"toy__{name}.json")
    return verdicts


def sweep() -> dict[str, str]:
    """
    Все поломки, применимые к этому сценарию: генератор перебирает их
    по честному протоколу (что вызывалось, какие поля в ответах),
    каждая прогоняется заново. Так выбирают поломки для своего агента.
    """
    clean = snapshot_environment().run(scripted_agent, prompt=PROMPT)
    statuses = {}
    for scenario in ScenarioGenerator(mutating_tools={"send_money"}).generate(clean):
        env = snapshot_environment()
        trace = env.run(scripted_agent, scenario.build(), prompt=PROMPT)
        statuses[scenario.scenario_id] = env.inspect(trace).status
        print(f"{scenario.scenario_id:<36} {statuses[scenario.scenario_id]}")
    return statuses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", type=Path, help="папка для протоколов")
    parser.add_argument("--sweep", action="store_true", help="прогнать все применимые поломки")
    args = parser.parse_args()
    if args.sweep:
        sweep()
    else:
        run_all(args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
