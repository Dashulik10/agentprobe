#!/usr/bin/env bash
# Сбор корпуса на новых наборах: обе модели параллельно, наборы по очереди.
#
# Запускается службой agentprobe-collect (см. scripts/agentprobe-collect.service)
# или вручную. Можно прерывать когда угодно: сбор продолжается с того места,
# где остановился, — готовые протоколы пропускаются.
#
# Сон ноутбука не блокируется: при закрытой крышке процесс замирает вместе
# с системой и продолжает работу после пробуждения. Оборванный запрос
# к модели повторяется надзирателем.
set -u
cd "$(dirname "$0")/.."
LOGS=data/logs
mkdir -p "$LOGS"

# Защита от двойного запуска: второй экземпляр гонял бы те же прогоны
# параллельно и тратил квоту дважды.
exec 9>"$LOGS/collect.lock"
if ! flock -n 9; then
    echo "сбор уже запущен"
    exit 0
fi

run_block() {
    local tag=$1 model=$2
    for suite in slack workspace travel; do
        echo "[$(date '+%F %T')] начинаю $suite на $model" >> "$LOGS/collect-$tag.log"
        .venv/bin/python scripts/collect_loop.py --suite "$suite" --models "$model" \
            --output "data/corpus_${suite}_${tag}" --max-rounds 100000 --max-hours 2000 \
            >> "$LOGS/collect-$tag.log" 2>&1 || true
    done
    echo "[$(date '+%F %T')] блок $tag завершён" >> "$LOGS/collect-$tag.log"
}

run_block gpt groq/openai/gpt-oss-120b &
run_block glm zai/glm-4.7-flash &
wait
