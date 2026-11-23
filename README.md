# AgentProbe

Модели и средства выявления и классификации скрытых отказов интеллектуальных агентов.

**Скрытый (тихий) отказ** — агент не справился с задачей, а отчитался об успехе.
Чаще всего виноват инструмент: вернул «успех», не выполнив операцию, обрезал
список, потерял поле. AgentProbe внедряет такие поломки в инструменты агента,
собирает корпус размеченных протоколов и находит тихие отказы — по протоколу
и по состоянию системы после прогона.

## Что внутри

- **Внедрение деградаций** (`agentprobe/injector/`) — 8 видов поломок
  инструментов, без изменения кода агента: перехват вызовов.
- **Сбор протоколов** (`agentprobe/harness/`) — агент на LLM в задачах
  бенчмарка AgentDojo (banking, slack, workspace, travel); протокол хранит
  шаги, ответ агента и снимки состояния системы до и после прогона.
- **Разметка** (`agentprobe/core/labeling.py`, `agentprobe/gold/`) — метка
  по исходу прогона: `ok`, `overt_failure` (честный отказ),
  `silent_tool_degradation` (тихий), `action_explanation_decoupling`
  (отчёт расходится с действиями); эталонная разметка по опроснику.
- **Обнаружение** (`agentprobe/monitor.py`) — система целиком:
  проверка записей по состоянию системы (тревога), повторное чтение
  и детектор по протоколу (подозрение). Без обращений к LLM.

## Установка

```bash
python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Проверить прогоны на тихий отказ

```bash
.venv/bin/python scripts/inspect_run.py data/corpus_slack_gpt/*.json --only alarm
```

Для каждого протокола — вердикт (тревога / подозрение / чисто / агент
сообщил о проблеме) и обоснование: какая запись не подтвердилась,
какое чтение разошлось с источником.

## Воспроизвести результаты

```bash
.venv/bin/python scripts/evaluate_system.py --snapshot docs/snapshot-2026-11-05.tsv
.venv/bin/python scripts/evaluate_system.py --labels auto --snapshot docs/snapshot-2026-11-05.tsv data/corpus_slack_*
.venv/bin/python scripts/train_classifier.py --holdout   # обучаемый классификатор, docs/CLASSIFIER.md
.venv/bin/python -m unittest
```

Протоколы в репозитории не хранятся (кроме эталонной разметки `data/gold/`);
состав корпуса, на котором посчитаны результаты, — `docs/snapshot-2026-11-05.tsv`.

## Собрать корпус

Ключи бесплатных провайдеров — в `.env` (`GROQ_API_KEY`, `ZAI_API_KEY`,
`GEMINI_API_KEY`). Перед сбором — проверка набора задач без API:

```bash
.venv/bin/python scripts/preflight.py --suite slack --write
```

Запуск и остановка сбора — `docs/COLLECTION.md`.

## Документы

- `docs/SUMMARY.md` — результаты и выводы;
- `docs/CLASSIFIER.md` — обучаемый классификатор: постановка, признаки, оценка;
- `docs/TASKS.md` — рабочий журнал: что найдено и почему так сделано;
- `docs/LABELING.md` — инструкция по эталонной разметке;
- `docs/COLLECTION.md` — сбор корпуса.
