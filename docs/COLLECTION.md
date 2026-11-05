# Сбор корпуса в фоне — вручную

Шесть моделей параллельно (у каждой своя квота), наборы по очереди
(slack → workspace → travel).
Собранное не теряется никогда: протоколы пишутся целиком или никак,
и следующий запуск продолжит с того же места.

Сон ноутбука сбор не блокирует: закрыла крышку — сбор замер,
открыла — продолжился сам. Запускать заново нужно только после
выключения или перезагрузки.

## Запустить

```bash
cd ~/Documents/diploma/agentprobe && nohup scripts/run_collection.sh > /dev/null 2>&1 &
```

Повторный запуск безопасен: если сбор уже идёт, скрипт ответит «сбор уже запущен».

## Остановить

```bash
~/Documents/diploma/agentprobe/scripts/collect_stop.sh
```

## Что там

```bash
cd ~/Documents/diploma/agentprobe && .venv/bin/python scripts/collect_status.py
```

Подробный журнал — `data/logs/collect-<модель>.log`
(gpt, glm, oss20b, qwen38, gemini36, geminilite).
