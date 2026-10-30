"""
Каталог провайдеров и моделей.

Одно место, где записано: куда стучаться, каким ключом и какие модели
проверены на работоспособность.

Почему каталог составлен вручную, а не запрашивается у провайдера.
Список моделей, который отдаёт API, НЕ совпадает со списком доступных:
проверка 11 сентября 2026 показала, что gemini-2.5-flash присутствует
в выдаче /models, но новым ключам возвращает 404 «no longer available
to new users», а gemini-3.5-flash и gemini-3.8-flash отвечают 503.
Поэтому здесь только то, что реально ответило на тестовый запрос
с вызовом инструмента.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentprobe.llm.base import ModelSpec


@dataclass(frozen=True)
class ProviderConfig:
    """Куда обращаться и каким ключом."""

    name: str
    base_url: str
    """Базовый URL. Оба провайдера поддерживают OpenAI-совместимый формат."""

    api_key_env: str
    """Имя переменной окружения с ключом. Сам ключ в коде не хранится."""


PROVIDERS: dict[str, ProviderConfig] = {
    "google": ProviderConfig(
        name="google",
        # У Gemini есть OpenAI-совместимый эндпоинт — благодаря этому
        # и Google, и Groq обслуживаются одним адаптером.
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
    ),
    "groq": ProviderConfig(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
    ),
    "zai": ProviderConfig(
        name="zai",
        # Международный эндпоинт Z.ai (Zhipu AI), OpenAI-совместимый.
        # Материковый китайский — другой адрес, нам не нужен.
        base_url="https://api.z.ai/api/paas/v4",
        api_key_env="ZAI_API_KEY",
    ),
}


#: Модели, проверенные на живом запросе с вызовом инструмента (11.09.2026).
#:
#: Набор подобран с РАЗБРОСОМ по силе. Слабые модели нужны не для того,
#: чтобы их выбрать, а чтобы в отчёте был виден диапазон: таблица, где
#: все модели одинаковы, выглядит подозрительно.
VERIFIED_MODELS: list[ModelSpec] = [
    ModelSpec(
        provider="zai",
        model_id="glm-4.7-flash",
        note=(
            "проверена 31.10.2026 полным циклом: вызов инструмента -> результат "
            "с ролью tool -> ответ. Бесплатна по деньгам, но числовых лимитов "
            "Z.ai не публикует и заголовков с лимитами не присылает. Режим "
            "размышлений включён по умолчанию: в ответе есть поле "
            "reasoning_content, разбор его игнорирует, а в истории оно "
            "принимается обратно без ошибок"
        ),
    ),
    ModelSpec(
        provider="google",
        model_id="gemini-3.6-flash",
        note="основной кандидат: доступна новым ключам, вызов инструментов корректный",
    ),
    ModelSpec(
        provider="google",
        model_id="gemini-3.5-flash-lite",
        note="облегчённая — слабый конец диапазона у Google",
    ),
    ModelSpec(
        provider="groq",
        model_id="qwen/qwen3.8-27b",
        note="основной кандидат на Groq",
    ),
    ModelSpec(
        provider="groq",
        model_id="qwen/qwen3.6-27b",
        note="версией ниже — для сравнения поколений",
    ),
    ModelSpec(
        provider="groq",
        model_id="openai/gpt-oss-120b",
        note="крупная открытая модель",
    ),
    ModelSpec(
        provider="groq",
        model_id="openai/gpt-oss-20b",
        note="мелкая открытая — слабый конец диапазона у Groq",
    ),
]


#: Модели, которые проверялись и НЕ подошли. Хранятся, чтобы не проверять
#: повторно и чтобы в отчёте можно было объяснить, почему их нет.
REJECTED_MODELS: dict[str, str] = {
    "google/gemini-2.5-flash": "404 — недоступна новым ключам",
    "google/gemini-2.5-flash-lite": "404 — недоступна новым ключам",
    "google/gemini-3.5-flash": "503 — нет ёмкости",
    "google/gemini-3.8-flash": "503 — нет ёмкости",
    "groq/groq-compound": "агентная система со своими встроенными инструментами — "
                          "конкурировала бы с нашими и смазала эксперимент",
    "groq/whisper-large-v3": "распознавание речи, не диалоговая модель",
    "groq/allam-2-7b": "узкоспециализированная, арабский язык",
}


def get_model(full_name: str) -> ModelSpec:
    """
    Найти модель по имени вида 'google/gemini-3.6-flash'.

    Raises:
        KeyError: если модель не в списке проверенных. Сообщение содержит
            причину отклонения, если она известна.
    """
    for spec in VERIFIED_MODELS:
        if spec.full_name == full_name:
            return spec

    if full_name in REJECTED_MODELS:
        raise KeyError(
            f"Модель '{full_name}' отклонена при проверке: "
            f"{REJECTED_MODELS[full_name]}"
        )

    raise KeyError(
        f"Модель '{full_name}' не найдена. Проверенные: "
        f"{[s.full_name for s in VERIFIED_MODELS]}"
    )
