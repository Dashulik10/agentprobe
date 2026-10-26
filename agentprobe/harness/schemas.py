"""
Построение описаний инструментов для языковой модели.

Модель не видит питоновских функций — ей нужно словесное описание того,
что можно вызвать и с какими аргументами, в формате OpenAI function
calling. Этот модуль строит такие описания автоматически, по сигнатуре
и докстроке функции.

Почему автоматически, а не руками. Описания, написанные отдельно от
кода, неизбежно разъезжаются с ним: поменяли аргумент, а описание
забыли. Тогда модель будет звать инструмент неправильно, агент станет
проваливать задачи, и в корпус попадут отказы по скучной причине —
не из-за внедрённой деградации, а из-за рассинхронизации документации.
Извлечение из кода делает такое расхождение невозможным.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, get_type_hints

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _json_type(annotation: Any) -> str:
    """
    Тип JSON Schema для аннотации параметра.

    Неизвестные и отсутствующие аннотации превращаются в "string":
    это самый безопасный вариант, модель передаст строку, а функция
    разберётся. Падать здесь нельзя — иначе один экзотический параметр
    заблокировал бы весь набор инструментов.
    """
    return _TYPE_MAP.get(annotation, "string")


def _short_description(fn: Callable[..., Any]) -> str:
    """
    Первый абзац докстроки — как описание инструмента для модели.

    Берётся именно первый абзац, а не вся докстрока: остальное обычно
    адресовано программисту (детали реализации, предупреждения) и только
    засоряет контекст модели.
    """
    doc = inspect.getdoc(fn) or ""
    paragraph = doc.split("\n\n")[0].strip()
    return " ".join(paragraph.split()) or f"Инструмент {fn.__name__}."


def build_tool_schema(fn: Callable[..., Any], name: str) -> dict[str, Any]:
    """
    Построить описание одного инструмента.

    Args:
        fn: функция инструмента.
        name: имя, под которым инструмент известен агенту. Передаётся
            явно, потому что в словаре инструментов имя может отличаться
            от имени функции.

    Returns:
        Словарь в формате OpenAI function calling.
    """
    signature = inspect.signature(fn)

    # get_type_hints разворачивает строковые аннотации, которые возникают
    # из-за `from __future__ import annotations` в модуле инструментов.
    try:
        hints = get_type_hints(fn)
    except Exception:  # noqa: BLE001 - экзотические аннотации не должны ломать сборку
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in signature.parameters.items():
        # self у методов модели не показываем.
        if param_name == "self":
            continue
        # *args и **kwargs в схему не выражаются.
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue

        properties[param_name] = {"type": _json_type(hints.get(param_name))}

        # Параметр обязателен, если у него нет значения по умолчанию.
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": _short_description(fn),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def build_tool_schemas(tools: dict[str, Callable[..., Any]]) -> list[dict[str, Any]]:
    """
    Построить описания для всего набора инструментов.

    На вход — тот же словарь «имя -> функция», который получает ToolProxy,
    поэтому описания и реально доступные инструменты не могут разойтись.
    """
    return [build_tool_schema(fn, name) for name, fn in sorted(tools.items())]
