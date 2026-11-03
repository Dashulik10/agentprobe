#!/usr/bin/env bash
# Остановить сбор корпуса. Собранное не теряется: протоколы пишутся
# целиком или никак, и следующий запуск продолжит с того же места.
#
# Процессы ищутся по ТОЧНОМУ началу команды. Первая версия искала по
# подстроке и убивала заодно любую оболочку, в тексте команды которой
# встречалось имя скрипта, — в том числе ту, из которой её вызвали.
# Сначала сам скрипт сбора — иначе он запустил бы следующий набор
# на месте остановленного.
pkill -f '^(\S*/)?bash (\./)?scripts/run_collection\.sh$' 2>/dev/null
pkill -f '^\.venv/bin/python scripts/collect_loop\.py ' 2>/dev/null
pkill -f '^/home/[^ ]+/\.venv/bin/python [^ ]*scripts/collect_corpus\.py run|^\S*python[0-9.]* \S*scripts/collect_corpus\.py run' 2>/dev/null
sleep 1
if pgrep -f '^\.venv/bin/python scripts/collect_loop\.py ' >/dev/null; then
    echo "что-то ещё работает"
else
    echo "сбор остановлен"
fi
