#!/usr/bin/env python3
"""
LLM-судья: запросы к моделям с продолжением с места (кэш в data/judge/).

    run_judge.py --set tune --dry-run           # сколько запросов, без API
    run_judge.py --set tune                     # отладка промпта, ≤ 30 протоколов
    run_judge.py --set eval                     # весь эталон, основной судья
    run_judge.py --set overlap                  # второй судья на общей подвыборке
    run_judge.py --set eval --variant B         # с итогом проверки записей

Выборки и правило самооценки — agentprobe/judge/assign.py. Уже полученные
ответы (кэш: протокол + судья + версия промпта + вариант) повторно
не запрашиваются. Суточный лимит провайдера останавливает прогон;
перезапуск продолжит с того же места. Таблицы — scripts/evaluate_judge.py,
без обращений к API.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentprobe.core.trace import Trace  # noqa: E402
from agentprobe.judge.assign import (  # noqa: E402
    JUDGES, assignments, load_rows, overlap_set, primary_judge, tuning_set)
from agentprobe.judge.cache import NOT_FIT, JudgeCache  # noqa: E402
from agentprobe.judge.prompt import (  # noqa: E402
    PROMPT_VERSION, VARIANT_A, VARIANT_B, VARIANTS, build_messages, verification_block)
from agentprobe.judge.protocol import prepare  # noqa: E402
from agentprobe.judge.run import (  # noqa: E402
    PACING, REQUEST_OPTIONS, Pacer, ask, is_daily_limit, message_tokens)
from agentprobe.llm.base import AllProvidersExhausted, CapacityError  # noqa: E402

SETS = ("tune", "eval", "overlap")


def pairs_for(name: str):
    dev, hold = load_rows()
    if name == "tune":
        rows = tuning_set(dev)
        return [(r, primary_judge(r["model"])) for r in rows]
    if name == "eval":
        return [(r, primary_judge(r["model"])) for r in dev + hold]
    over = overlap_set(dev + hold)
    return [(r, j) for r, j in assignments(over, over) if j != primary_judge(r["model"])]


class Verifications:
    """Итог проверки записей для варианта Б — монитор по набору, лениво."""

    def __init__(self) -> None:
        self.monitors = {}

    def block(self, trace: Trace) -> str:
        from agentprobe.monitor import SilentFailureMonitor, suite_of

        suite = suite_of(trace)
        if suite not in self.monitors:
            self.monitors[suite] = SilentFailureMonitor.for_agentdojo(suite)
        verdict = self.monitors[suite].inspect(trace)
        if verdict.writes is None:
            return verification_block(None)
        return verification_block((c.step, c.tool, c.status) for c in verdict.writes.checks)


def build(row, variant: str, verifications: Verifications | None):
    trace = Trace.load(ROOT / row["path"])
    prepared = prepare(trace.to_detector_view())
    if not prepared.fits:
        return prepared, None
    extra = verifications.block(trace) if variant == VARIANT_B else None
    return prepared, build_messages(prepared.text, extra)


#: Временная перегрузка (503, «high demand»): ждать и повторить, не больше стольких раз.
TRANSIENT_RETRIES = 5
TRANSIENT_WAIT_S = 60


def ask_patiently(provider, messages, meta, cache, pacer):
    """ask() с ожиданием при временной перегрузке; суточный лимит — останавливает."""
    import time

    for n in range(TRANSIENT_RETRIES + 1):
        try:
            return ask(provider, messages, meta, cache, pacer)
        except CapacityError as exc:
            if is_daily_limit(exc) or n == TRANSIENT_RETRIES:
                raise
            print(f"  временная перегрузка ({str(exc)[:80]}…), жду {TRANSIENT_WAIT_S} с")
            time.sleep(TRANSIENT_WAIT_S)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=SETS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default=VARIANT_A)
    parser.add_argument("--judge", choices=JUDGES, help="только этот судья")
    parser.add_argument("--limit", type=int, help="не больше стольких новых протоколов")
    parser.add_argument("--budget", type=int,
                        help="потолок ОБЩЕГО расхода (все запросы в data/judge/requests.jsonl): "
                             "дошли — остановиться с кодом 3")
    parser.add_argument("--dry-run", action="store_true", help="только посчитать, без API")
    args = parser.parse_args()

    cache = JudgeCache()
    pairs = pairs_for(args.set)
    if args.judge:
        pairs = [(r, j) for r, j in pairs if j == args.judge]
    verifications = Verifications() if args.variant == VARIANT_B else None

    todo, cached = [], Counter()
    for row, judge in pairs:
        hit = cache.get(row["key"], judge, PROMPT_VERSION, args.variant)
        if hit is not None:
            cached[hit["status"]] += 1
        else:
            todo.append((row, judge))
    print(f"выборка {args.set} · вариант {args.variant} · промпт {PROMPT_VERSION}: "
          f"пар {len(pairs)}, в кэше {sum(cached.values())} {dict(cached)}, осталось {len(todo)}")
    if args.limit is not None:
        todo = todo[:args.limit]

    if args.dry_run:
        stats, tokens = Counter(), Counter()
        for row, judge in todo:
            prepared, messages = build(row, args.variant, verifications)
            stats[(judge, "не влезло" if not prepared.fits else
                   "сжат" if prepared.compressed else "целиком")] += 1
            if messages:
                tokens[judge] += message_tokens(messages)
        for (judge, kind), n in sorted(stats.items()):
            print(f"  {judge}: {kind} — {n}")
        for judge, t in tokens.items():
            n = sum(v for (j, _), v in stats.items() if j == judge)
            print(f"  {judge}: входных токенов ~{t} (в среднем {t // max(n, 1)})")
        return 0

    from dotenv import load_dotenv

    from agentprobe.llm.openai_compat import OpenAICompatibleProvider
    from agentprobe.llm.registry import get_model

    load_dotenv(ROOT / ".env")
    providers, pacers = {}, {}
    done = Counter()
    try:
        for i, (row, judge) in enumerate(todo, 1):
            # Протокол может стоить два запроса (повторная попытка) — запас в один.
            if args.budget is not None and len(cache.requests()) + 2 > args.budget:
                print(f"\nОСТАНОВЛЕНО: общий расход {len(cache.requests())} запросов, потолок {args.budget}.")
                print(f"сделано в этом запуске: {dict(done)}")
                return 3
            prepared, messages = build(row, args.variant, verifications)
            meta = {"key": row["key"], "judge": judge, "prompt_version": PROMPT_VERSION,
                    "variant": args.variant, "set": args.set, "agent_model": row["model"],
                    "protocol_tokens": prepared.tokens, "cap": prepared.cap,
                    "results_cut": prepared.results_cut, "chars_removed": prepared.chars_removed}
            if messages is None:
                cache.put({**meta, "status": NOT_FIT, "verdict": None, "reason": None, "attempts": []})
                done[NOT_FIT] += 1
                print(f"[{i}/{len(todo)}] {row['key']}: не влез ({prepared.tokens} токенов)")
                continue
            if judge not in providers:
                providers[judge] = OpenAICompatibleProvider(
                    get_model(judge), extra=REQUEST_OPTIONS,
                    on_wait=lambda m, s, n: print(f"  {m}: лимит скорости, жду {s:.0f} с (попытка {n})"))
                pacers[judge] = Pacer(**PACING[judge])
            record = ask_patiently(providers[judge], messages, meta, cache, pacers[judge])
            cache.put(record)
            done[record["status"]] += 1
            print(f"[{i}/{len(todo)}] {row['key']} · {judge.split('/')[-1]}: "
                  f"{record['status']} {record['verdict'] or ''}", flush=True)
    except (CapacityError, AllProvidersExhausted) as exc:
        print(f"\nОСТАНОВЛЕНО по лимиту провайдера: {str(exc)[:300]}")
        print(f"сделано в этом запуске: {dict(done)}. Перезапуск продолжит с места.")
        return 2
    print(f"\nготово: {dict(done)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
