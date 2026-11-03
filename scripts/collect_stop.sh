#!/usr/bin/env bash
# Остановить сбор корпуса. Собранное не теряется: протоколы пишутся
# целиком или никак, и следующий запуск продолжит с того же места.
pkill -f "scripts/run_collection.sh" 2>/dev/null
pkill -f "scripts/collect_loop.py" 2>/dev/null
pkill -f "scripts/collect_corpus.py run" 2>/dev/null
sleep 1
if pgrep -f "scripts/collect_loop.py" >/dev/null; then echo "что-то ещё работает"; else echo "сбор остановлен"; fi
