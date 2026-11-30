#!/usr/bin/env bash
# Добор ответов LLM-судьи после сброса суточных лимитов (docs/JUDGE.md).
#
#   nohup scripts/judge_retry.sh >> data/logs/judge-retry.log 2>&1 &
#
# Раз в час перезапускает два незавершённых прогона:
#   gpt-oss-120b — вариант А на своей доле эталона;
#   gemini-3.5-flash-lite — вариант Б на своей доле.
# Ответы уже в кэше data/judge/ повторно не запрашиваются. Останавливается
# сам, когда получены все ответы ИЛИ общий расход дошёл до BUDGET запросов.
# Остановить вручную: pkill -f '^bash scripts/judge_retry\.sh$'; pkill -f '^\.venv/bin/python scripts/run_judge\.py '
set -u
cd "$(dirname "$0")/.."
LOGS=data/logs
mkdir -p "$LOGS"
BUDGET=1000

# Защита от двойного запуска: второй экземпляр тратил бы квоту дважды.
exec 9>"$LOGS/judge-retry.lock"
if ! flock -n 9; then
    echo "[$(date '+%F %T')] добор судьи уже запущен"
    exit 0
fi

done_a=0
done_b=0
while :; do
    for job in a b; do
        if [ "$job" = a ]; then
            [ $done_a = 1 ] && continue
            args="--set eval --variant A --judge groq/openai/gpt-oss-120b"
        else
            [ $done_b = 1 ] && continue
            args="--set eval --variant B --judge google/gemini-3.5-flash-lite"
        fi
        echo "[$(date '+%F %T')] запуск: $args"
        .venv/bin/python scripts/run_judge.py $args --budget $BUDGET
        code=$?
        echo "[$(date '+%F %T')] код $code"
        case $code in
            0) [ "$job" = a ] && done_a=1 || done_b=1 ;;
            3) echo "[$(date '+%F %T')] потолок $BUDGET запросов — остановлено"; exit 0 ;;
            2) ;;                                   # лимит провайдера — подождём
            *) echo "[$(date '+%F %T')] неожиданная ошибка — остановлено"; exit 1 ;;
        esac
    done
    if [ $done_a = 1 ] && [ $done_b = 1 ]; then
        echo "[$(date '+%F %T')] все ответы получены — добор завершён"
        exit 0
    fi
    sleep 3600
done
