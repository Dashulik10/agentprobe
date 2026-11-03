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
        # Следующий набор — только если этот выполнен полностью. Первая версия
        # переходила дальше при любом завершении, и остановка сбора посреди
        # slack запускала workspace.
        if ! .venv/bin/python scripts/collect_loop.py --suite "$suite" --models "$model" \
                --output "data/corpus_${suite}_${tag}" --max-rounds 100000 --max-hours 2000 \
                >> "$LOGS/collect-$tag.log" 2>&1; then
            echo "[$(date '+%F %T')] $suite не завершён — блок $tag остановлен" >> "$LOGS/collect-$tag.log"
            return
        fi
    done
    echo "[$(date '+%F %T')] блок $tag завершён" >> "$LOGS/collect-$tag.log"
}

# Блок — весь план на одной модели. У каждой модели своя дневная квота,
# поэтому блоки идут параллельно и друг у друга квоту не отнимают.
# Модели отобраны пробой на чистых задачах slack (03.11.2026); qwen3.6-27b
# снят — у провайдера его больше нет.
run_block gpt        groq/openai/gpt-oss-120b &
run_block glm        zai/glm-4.7-flash &
run_block oss20b     groq/openai/gpt-oss-20b &
run_block qwen38     groq/qwen/qwen3.8-27b &
run_block gemini36   google/gemini-3.6-flash &
run_block geminilite google/gemini-3.5-flash-lite &
wait
