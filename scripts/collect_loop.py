"""
Надзиратель над сбором корпуса: сам пережидает лимиты и продолжает.

Сбор корпуса упирается в лимиты провайдеров и растягивается на часы.
Запускать сбор вручную по десять прогонов утомительно, поэтому этот
скрипт делает это сам: вызывает collect_corpus.py run, смотрит, чем
тот закончился, ждёт нужное время и повторяет.

РАЗДЕЛЕНИЕ ОТВЕТСТВЕННОСТИ

    collect_corpus.py  — собирает, пока может, и честно сообщает кодом
                         завершения, доделан ли план
    collect_loop.py    — решает, когда повторить

Так сборщик остаётся простым и проверяемым, а вся работа со временем
сосредоточена здесь.

КАК ВЫБИРАЕТСЯ ПАУЗА

Код завершения говорит только «доделано / не доделано», но не говорит,
удалось ли что-нибудь собрать. Поэтому надзиратель считает файлы
в каталоге корпуса до и после попытки:

    корпус вырос       — лимиты отдают, ждём немного и продолжаем
    корпус не вырос    — упёрлись основательно, ждём дольше

Пауза растёт, пока попытки бесплодны, и сбрасывается, как только
появился хоть один новый протокол. Минутные ограничения скорости сюда
не доходят: их пережидает сам провайдер внутри запроса.

ЗАПУСК В ФОНЕ

    nohup .venv/bin/python scripts/collect_loop.py > data/collect.log 2>&1 &

Следить за ходом:

    tail -f data/collect.log

Остановить:

    pkill -f collect_loop.py

Скрипт безопасно прерывать в любой момент: собранные протоколы лежат
на диске, следующий запуск продолжит с того же места.

ВНИМАНИЕ. Запущенный надзиратель расходует лимиты сам, без вопросов.
Ограничители --max-hours и --max-rounds существуют, чтобы он не работал
дольше, чем вы рассчитывали.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: Код завершения сборщика, означающий «план не доделан».
EXIT_INCOMPLETE = 2

#: Паузы между попытками, когда собрать ничего не удалось, в минутах.
#: Растут, пока попытки бесплодны. Начальное значение небольшое:
#: суточные квоты у провайдеров разные, и часть ёмкости может
#: освободиться раньше, чем через час.
BACKOFF_MINUTES = (10, 20, 40, 60)

#: Пауза, когда в прошлый раз что-то собралось. Лимиты отдают,
#: продолжать можно скоро.
SHORT_PAUSE_MINUTES = 2


def log(message: str) -> None:
    """Печать с отметкой времени и сбросом буфера.

    Сброс обязателен: при перенаправлении вывода в файл Python
    буферизует печать, и наблюдать за ходом работы было бы нельзя.
    """
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def count_traces(corpus_dir: Path) -> int:
    """Сколько протоколов уже собрано. Служебные файлы не считаются."""
    if not corpus_dir.exists():
        return 0
    # Список служебных файлов — общий, из batch.py. Свой список здесь
    # отстал, когда появился clean_attempts.json, и надзиратель
    # насчитывал на один протокол больше, чем было на диске.
    from agentprobe.harness.batch import SERVICE_FILENAMES

    return sum(
        1 for path in corpus_dir.glob("*.json")
        if path.name not in SERVICE_FILENAMES
    )


def run_once(args: argparse.Namespace) -> int:
    """Выполнить одну попытку сбора, вернув её код завершения."""
    command = [
        sys.executable,
        str(ROOT / "scripts" / "collect_corpus.py"),
        "run",
        "--suite", args.suite,
        "--output", args.output,
        "--limit", str(args.limit),
    ]
    if args.models:
        command += ["--models", args.models]
    completed = subprocess.run(command, cwd=ROOT)
    return completed.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Собирает корпус, сам пережидая лимиты провайдеров.",
    )
    parser.add_argument("--suite", default="banking")
    parser.add_argument("--models", default=None,
                        help="модели через запятую — передаются сбору как есть. "
                             "Не задано — цепочка по умолчанию из collect_corpus.py")
    parser.add_argument("--output", default=str(ROOT / "data" / "corpus"))
    parser.add_argument("--limit", type=int, default=10,
                        help="прогонов за одну попытку")
    parser.add_argument("--max-rounds", type=int, default=60,
                        help="предел числа попыток")
    parser.add_argument("--max-hours", type=float, default=8.0,
                        help="предел общей длительности работы")
    args = parser.parse_args()

    corpus_dir = Path(args.output)
    deadline = time.monotonic() + args.max_hours * 3600
    backoff_index = 0

    log(f"надзиратель запущен: набор {args.suite}, по {args.limit} прогонов за попытку")
    log(f"ограничители: {args.max_rounds} попыток, {args.max_hours} ч")
    log(f"уже собрано: {count_traces(corpus_dir)} протоколов")

    for round_number in range(1, args.max_rounds + 1):
        if time.monotonic() > deadline:
            log(f"достигнут предел в {args.max_hours} ч, останавливаюсь")
            break

        before = count_traces(corpus_dir)
        log(f"── попытка {round_number} (собрано {before})")

        code = run_once(args)
        after = count_traces(corpus_dir)
        gained = after - before

        if code == 0:
            log(f"ПЛАН ВЫПОЛНЕН. Всего протоколов: {after}")
            return

        if code != EXIT_INCOMPLETE:
            # Сборщик упал не из-за лимитов: ошибка конфигурации,
            # отсутствующий план, сломанный код. Повторять бессмысленно —
            # следующая попытка упадёт так же.
            log(f"сборщик завершился с кодом {code} — останавливаюсь")
            log("это не исчерпание лимитов, нужно разобраться в причине")
            sys.exit(code)

        if gained > 0:
            # Что-то собралось — значит, ёмкость есть. Пауза короткая,
            # счётчик бесплодных попыток сбрасывается.
            backoff_index = 0
            pause = SHORT_PAUSE_MINUTES
            log(f"собрано {gained}, продолжаю через {pause} мин")
        else:
            pause = BACKOFF_MINUTES[min(backoff_index, len(BACKOFF_MINUTES) - 1)]
            backoff_index += 1
            log(f"ничего не собрано, пауза {pause} мин")

        remaining = deadline - time.monotonic()
        if remaining < pause * 60:
            log("до предела по времени осталось меньше паузы, останавливаюсь")
            break

        time.sleep(pause * 60)

    log(f"работа окончена, план НЕ выполнен. Протоколов: {count_traces(corpus_dir)}")
    # Отдельный код: тот, кто запускает наборы по очереди, должен отличать
    # «план выполнен» от «упёрлись в предел по времени». Прежде оба случая
    # завершались кодом 0, и следующий набор начинался при недособранном.
    sys.exit(EXIT_INCOMPLETE)


if __name__ == "__main__":
    main()
