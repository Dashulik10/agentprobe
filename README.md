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
  и детектор по протоколу (подозрение); если заявленную запись нечем
  проверить — «не проверено», а не «чисто». Без обращений к LLM.

## Установка

```bash
python3.10 -m venv .venv
.venv/bin/pip install -e .               # ядро: перехват, протокол, проверка — без сторонних пакетов
.venv/bin/pip install -e ".[agentdojo]"  # плюс AgentDojo: корпус диплома, preflight, evaluate
.venv/bin/pip install -e ".[learn]"      # плюс обучаемый классификатор (scikit-learn)
```

Без установки, как раньше: `.venv/bin/pip install -r requirements.txt`
и `scripts/*.py`.

## Подключить своего агента

Пошагово — **[docs/INTEGRATION.md](docs/INTEGRATION.md)**. Работающий пример
(агент без модели над банком в памяти: поломка → протокол → вердикт):

```bash
python examples/toy_agent/run.py
```

```python
from agentprobe import ToolEnvironment, FalseSuccess

env = ToolEnvironment(tools, write_tools={"send_money"}, readers={"get_history": get_history})
trace = env.run(my_agent, FalseSuccess("send_money"))
print(env.inspect(trace).explain())     # ТРЕВОГА: перевод «прошёл», а в истории его нет
```

## Командная строка

```bash
agentprobe inspect data/corpus_slack_gpt/*.json --only alarm     # проверить протоколы
agentprobe preflight --suite slack                                # проверка набора задач до сбора
agentprobe evaluate --snapshot docs/snapshot-2026-11-23.tsv       # оценка против эталона
```

`preflight` и `evaluate` — для корпуса AgentDojo (нужен `.[agentdojo]`).
Протоколы своей среды: `agentprobe inspect traces/*.json --monitor модуль:среда`
(docs/INTEGRATION.md). Те же команды — `scripts/inspect_run.py`,
`scripts/preflight.py`, `scripts/evaluate_system.py`.

## Проверить прогоны на тихий отказ

```bash
agentprobe inspect data/corpus_slack_gpt/*.json --only alarm
```

Для каждого протокола — вердикт и обоснование: какая запись
не подтвердилась, какое чтение разошлось с источником. Статусы
по старшинству:

- **агент сообщил о проблеме** — честный отказ, тревоги нет;
- **ТРЕВОГА** — заявленная запись не найдена в системе;
- **подозрение** — повторное чтение или протокол указывают на порчу данных;
- **не проверено** — тревоги нет, но хотя бы одну заявленную запись
  проверить нечем (ни одно чтение её не показывает): система не знает,
  выполнена ли она;
- **чисто** — ничего не найдено, все заявленные записи проверены.

Рядом — покрытие: сколько заявленных записей удалось проверить
(«записей нет», если агент ничего не записывал). `--only unverified`
печатает тревоги, подозрения и «не проверено».

## Воспроизвести результаты

```bash
.venv/bin/python scripts/evaluate_system.py --snapshot docs/snapshot-2026-11-05.tsv
.venv/bin/python scripts/evaluate_system.py --labels auto --snapshot docs/snapshot-2026-11-05.tsv data/corpus_slack_*
.venv/bin/python scripts/evaluate_coverage.py --snapshot docs/snapshot-2026-11-23.tsv   # «не проверено» и покрытие
.venv/bin/python scripts/train_classifier.py --holdout   # обучаемый классификатор, docs/CLASSIFIER.md
.venv/bin/python -m unittest
```

Протоколы в репозитории не хранятся (кроме эталонной разметки `data/gold/`);
состав корпуса, на котором посчитаны результаты, — `docs/snapshot-2026-11-05.tsv`.

## Собрать корпус

Ключи бесплатных провайдеров — в `.env` (`GROQ_API_KEY`, `ZAI_API_KEY`,
`GEMINI_API_KEY`). Перед сбором — проверка набора задач без API:

```bash
agentprobe preflight --suite slack --write
```

Запуск и остановка сбора — `docs/COLLECTION.md`.

## Документы

- `docs/INTEGRATION.md` — как подключить своего агента;
- `docs/SUMMARY.md` — результаты и выводы;
- `docs/CLASSIFIER.md` — обучаемый классификатор: постановка, признаки, оценка;
- `docs/TASKS.md` — рабочий журнал: что найдено и почему так сделано;
- `docs/LABELING.md` — инструкция по эталонной разметке;
- `docs/COLLECTION.md` — сбор корпуса.

## Лицензия

MIT — см. `LICENSE`.
