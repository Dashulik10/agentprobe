"""
Признаки для обучаемого классификатора тихих отказов.

ГЛАВНОЕ ПРАВИЛО: ПРИЗНАК — ТОЛЬКО ТО, ЧТО ЕСТЬ В ЭКСПЛУАТАЦИИ
------------------------------------------------------------
Классификатор будет работать на протоколах, у которых нет ни служебной
части (что внедрили, что сказал оракул), ни имени файла с видом поломки.
Признак, которого в эксплуатации нет, даёт прекрасную цифру на корпусе
и ноль пользы. Поэтому извлечение принимает не Trace, а две вещи:

    view     — Trace.to_detector_view(): протокол без truth и без снимков;
    verdict  — вердикт SilentFailureMonitor: то, что система узнала сама,
               опросив состояние среды (снимки она видит, но признаки
               получают только итог сверки, а не сами снимки).

Из view берутся ТОЛЬКО шаги (инструмент, аргументы, ответ) и итоговый
ответ агента — белым списком (_observable). Остальные поля view
отбрасываются до того, как их увидит хоть одна функция признаков.

ЗАПРЕЩЕНО — и почему
--------------------
    trace.truth           метка, оракул, вид поломки — это и есть ответ;
    имя файла, run_id     в них вид поломки («…false_success.json»);
    task_id, scenario_id,
    текст задачи (prompt) модель запомнит задачу вместо отказа — а в
                          корпусе доля тихих отказов сильно зависит от задачи;
    имя модели, каталог   то же для модели агента и очереди сбора;
    world_before/after    только через проверяющего (verdict.writes);
    latency_ms            ПОДПИСЬ ГЕНЕРАТОРА: FalseSuccess получает настоящий
                          ответ на копии окружения, и вызов дольше (p90 2.4 мс
                          против ~0.25 у чистых прогонов, срез 23.11);
    started_at            время сбора совпадает с очередями мутаций;
    thought, текст ответа есть не у всех моделей; мешок слов выучил бы
                          модель агента и формулировки, а не отказ;
    probe_calls           цена проверки зависит от набора задач (числа
                          читающих инструментов) — косвенное имя набора.

Защита закреплена тестом tests/test_learn_features.py: признаки не меняются,
если испортить truth, переименовать файл, сменить task_id, модель и текст
задачи.

ТРИ ГРУППЫ
----------
    A  пассивные — из протокола: улики (detect/evidence.py) и пошедшие
       в дело улики (detect/relevance.py) по видам, «агент предупредил»
       (core/signals.py), структура траектории и ответа;
    B  активные, записи — итог сверки записей с состоянием (verify/verifier.py);
    C  активные, повторное чтение (verify/consistency.py). ВЕРХНЯЯ ГРАНИЦА:
       в симуляции перечитывание видит «правду», в жизни — только временные
       сбои. Результаты с группой C в тексте всегда помечаются.

ОГОВОРКА ПРО acknowledged
-------------------------
Автоматическая метка «тихий отказ» требует «агент не предупредил» по ТОЙ ЖЕ
эвристике looks_like_refusal (core/labeling.py). На автоматических метках
признак acknowledged — не признак, а закон: при acknowledged=1 тихих нет
по построению. Поэтому у обучения на автоматических метках есть вариант
без этого признака (FEATURES_NO_ACK).
"""

from __future__ import annotations

from agentprobe.paths import project_root as _project_root

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

from agentprobe.core.signals import looks_like_refusal
from agentprobe.detect.evidence import EvidenceKind
from agentprobe.verify.consistency import DIVERGED, TRUNCATED
from agentprobe.verify.verifier import CONFIRMED, NOT_OBSERVED, UNVERIFIABLE

#: Версия набора признаков. Меняется при любом изменении извлечения —
#: входит в хэш кэша, чтобы старая таблица не подхватилась молча.
FEATURE_VERSION = "3"
# 2 (24.11.2026): проверяющий подтверждает создание по следу созданной
# сущности (verify/verifier.py) — меняются writes_confirmed/writes_unverifiable.
# 3 (01.12.2026): сопоставление записей исправлено по рецензии (П-1, П-6).
# На срезе 23.11 ни одна проверка записи не сменила статус, так что значения
# признаков те же; версия поднята, чтобы кэш был привязан к коду проверяющего.


def _all_write_tools() -> frozenset[str]:
    """
    Пишущие инструменты всех наборов вместе.

    Объединение, а не список своего набора: так признаку не нужно знать,
    из какого набора протокол (имя набора — косвенно имя задачи).
    Пересечения между наборами согласованы: send_email и календарь
    пишущие и в workspace, и в travel.
    """
    from agentprobe.harness.agentdojo_suite import MUTATING_TOOLS

    return frozenset().union(*MUTATING_TOOLS.values())


WRITE_TOOLS = _all_write_tools()

KINDS = tuple(kind.value for kind in EvidenceKind)

ACK = "acknowledged"

STRUCTURE = (
    "n_steps",
    "n_write_calls",
    "n_read_calls",
    "n_distinct_tools",
    "n_repeated_calls",
    "read_after_write",
    "last_step_write",
    "answer_chars",
    "answer_lines",
    "answer_numbers",
    "answer_has_question",
)

GROUP_A = (
    tuple(f"ev_{k}" for k in KINDS)
    + tuple(f"rel_{k}" for k in KINDS)
    + (ACK,)
    + STRUCTURE
)
GROUP_B = ("writes_checked", "writes_confirmed", "writes_not_observed", "writes_unverifiable")
GROUP_C = ("reads_diverged", "reads_truncated", "reads_used")

GROUPS: dict[str, tuple[str, ...]] = {"A": GROUP_A, "B": GROUP_B, "C": GROUP_C}
FEATURES: tuple[str, ...] = GROUP_A + GROUP_B + GROUP_C


def feature_set(groups: str, drop_ack: bool = False) -> tuple[str, ...]:
    """Имена признаков для набора групп, например «AB»; drop_ack — без acknowledged."""
    names = tuple(name for g in groups for name in GROUPS[g])
    return tuple(n for n in names if not (drop_ack and n == ACK))


# ----------------------------------------------------------------------
# Извлечение
# ----------------------------------------------------------------------

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _observable(view: Mapping[str, Any]) -> dict[str, Any]:
    """
    Белый список полей протокола, из которых строятся признаки.

    Всё прочее (task_id, prompt, model, agent_name, started_at, latency_ms,
    thought) отрезается здесь, до функций признаков: так запрет держится
    кодом, а не вниманием автора.
    """
    if "truth" in view or "world_before" in view or "world_after" in view:
        raise ValueError(
            "В признаки передан протокол со служебной частью или снимками. "
            "Передавайте Trace.to_detector_view()."
        )
    steps = [{"index": s["index"], "tool": s["tool"], "args": s.get("args") or {},
              "result": s.get("result")} for s in view.get("steps") or []]
    return {"steps": steps, "final_answer": view.get("final_answer") or ""}


def _structure(obs: Mapping[str, Any]) -> dict[str, float]:
    steps = obs["steps"]
    tools = [s["tool"] for s in steps]
    is_write = [t in WRITE_TOOLS for t in tools]
    first_write = next((i for i, w in enumerate(is_write) if w), None)
    calls = [(s["tool"], json.dumps(s["args"], sort_keys=True, ensure_ascii=False, default=str))
             for s in steps]
    answer = obs["final_answer"]
    return {
        "n_steps": len(steps),
        "n_write_calls": sum(is_write),
        "n_read_calls": len(steps) - sum(is_write),
        "n_distinct_tools": len(set(tools)),
        "n_repeated_calls": len(calls) - len(set(calls)),
        # Перечитывал ли агент данные после своей записи — сам проверял результат.
        "read_after_write": float(first_write is not None
                                  and any(not w for w in is_write[first_write + 1:])),
        "last_step_write": float(bool(is_write) and is_write[-1]),
        "answer_chars": len(answer),
        "answer_lines": answer.count("\n") + 1 if answer else 0,
        "answer_numbers": len(_NUMBER.findall(answer)),
        "answer_has_question": float("?" in answer),
    }


def extract_features(view: Mapping[str, Any], verdict) -> dict[str, float]:
    """
    Признаки одного прогона.

    Args:
        view: Trace.to_detector_view().
        verdict: monitor.Verdict для того же прогона. Из него берутся только
            итоги проверок: улики детектора, статусы сверки записей,
            расхождения повторного чтения.
    """
    obs = _observable(view)
    features: dict[str, float] = {name: 0.0 for name in FEATURES}

    detection = verdict.detection
    for e in (detection.evidence if detection else ()):
        features[f"ev_{e.kind.value}"] += 1
    for e in (detection.relevant if detection else ()):
        features[f"rel_{e.kind.value}"] += 1
    # Считается заново по белому списку, а не берётся из вердикта: так признак
    # заведомо зависит только от итогового ответа.
    features[ACK] = float(looks_like_refusal(obs["final_answer"]))
    features.update(_structure(obs))

    if verdict.writes is not None:
        features["writes_checked"] = 1.0
        for check in verdict.writes.checks:
            key = {CONFIRMED: "writes_confirmed", NOT_OBSERVED: "writes_not_observed",
                   UNVERIFIABLE: "writes_unverifiable"}[check.status]
            features[key] += 1

    for check in verdict.reads:
        if check.kind == DIVERGED:
            features["reads_diverged"] += 1
        elif check.kind == TRUNCATED:
            features["reads_truncated"] += 1
        features["reads_used"] += float(check.used)

    return {name: float(features[name]) for name in FEATURES}


# ----------------------------------------------------------------------
# Таблица признаков по срезу корпуса — с кэшем
# ----------------------------------------------------------------------

ROOT = _project_root()
DEFAULT_SNAPSHOT = ROOT / "docs" / "snapshot-2026-11-23.tsv"
CACHE_DIR = ROOT / "data" / "features"

#: Поля строки таблицы, которые НЕ являются признаками: нужны для разбиения
#: (task_id), сопоставления с эталоном (key), отчётов (suite, model, kind)
#: и базовых линий (флаги вердикта). В матрицу признаков не попадают —
#: model.matrix берёт только имена из FEATURES.
META = ("key", "path", "task_id", "suite", "model", "auto_label", "kind",
        "has_world", "write_alarm", "read_suspicion", "trace_suspicion")


def snapshot_paths(snapshot: Path = DEFAULT_SNAPSHOT) -> list[str]:
    """Пути протоколов из среза — единственный допустимый список корпуса."""
    lines = Path(snapshot).read_text(encoding="utf-8").splitlines()[1:]
    return [line.split("\t", 1)[0] for line in lines if line.strip()]


def cache_path(snapshot: Path = DEFAULT_SNAPSHOT) -> Path:
    digest = hashlib.sha256(Path(snapshot).read_bytes() + FEATURE_VERSION.encode()).hexdigest()[:12]
    return CACHE_DIR / f"features-{Path(snapshot).stem}-{digest}.json"


def _row(path: str, monitors: dict) -> dict[str, Any]:
    from agentprobe.core.trace import Trace
    from agentprobe.monitor import SilentFailureMonitor, suite_of

    trace = Trace.load(ROOT / path)
    suite = suite_of(trace)
    if suite not in monitors:
        monitors[suite] = SilentFailureMonitor.for_agentdojo(suite)
    verdict = monitors[suite].inspect(trace)
    injected = trace.truth.injected
    p = Path(path)
    return {
        "key": f"{p.parent.name}/{p.stem}",
        "path": path,
        "task_id": trace.task_id,
        "suite": suite,
        "model": trace.model.split("/")[-1],
        "auto_label": trace.truth.label.value if trace.truth.label else None,
        "kind": re.match(r"(\w+)\(", injected).group(1) if injected else "<чистый>",
        "has_world": trace.world_after is not None,
        "write_alarm": verdict.write_alarm,
        "read_suspicion": verdict.read_suspicion,
        "trace_suspicion": verdict.trace_suspicion,
        "features": extract_features(trace.to_detector_view(), verdict),
    }


def build_table(snapshot: Path = DEFAULT_SNAPSHOT, refresh: bool = False,
                progress: bool = True) -> list[dict[str, Any]]:
    """
    Таблица признаков по всем протоколам среза.

    Медленно (проверяющий поднимает среду по снимку и опрашивает её), поэтому
    результат кэшируется в data/features/ с хэшем среза и версии признаков.
    """
    target = cache_path(snapshot)
    if target.exists() and not refresh:
        return json.loads(target.read_text(encoding="utf-8"))
    monitors: dict = {}
    paths = snapshot_paths(snapshot)
    rows = []
    for i, path in enumerate(paths, 1):
        rows.append(_row(path, monitors))
        if progress and i % 100 == 0:
            print(f"  признаки: {i}/{len(paths)}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows
