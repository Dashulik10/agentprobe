# Сбор корпуса в фоне

Сбор идёт службой `agentprobe-collect`: обе модели параллельно, наборы
по очереди (slack → workspace → travel). Закрыла ноутбук — сбор замер,
открыла — продолжился сам. Выключился ноутбук — сбор запустится при
следующем входе в систему. Собранное не теряется никогда: готовые
протоколы пропускаются.

## Установить (один раз)

```bash
mkdir -p ~/.config/systemd/user && cp ~/Documents/diploma/agentprobe/scripts/agentprobe-collect.service ~/.config/systemd/user/ && systemctl --user daemon-reload && systemctl --user enable --now agentprobe-collect
```

## Что там

```bash
cd ~/Documents/diploma/agentprobe && .venv/bin/python scripts/collect_status.py
```

## Остановить / запустить / убрать

```bash
systemctl --user stop agentprobe-collect
systemctl --user start agentprobe-collect
systemctl --user disable --now agentprobe-collect
```

Подробный журнал — `data/logs/collect-gpt.log`, `data/logs/collect-glm.log`.
