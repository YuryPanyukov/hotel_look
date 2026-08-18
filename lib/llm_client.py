"""Клиент языковой модели (OpenRouter, OpenAI-совместимый API).

Провайдер настраивается переменными окружения:
- OPENROUTER_API_KEY (обязательно) — ключ из openrouter.ai/keys
- LLM_BASE_URL (необязательно) — сменить провайдера на любой OpenAI-совместимый
- LLM_MODEL (необязательно) — модель, например deepseek/deepseek-chat
  или бесплатная: meta-llama/llama-3.3-70b-instruct:free
"""

import os

from openai import OpenAI

BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-chat")

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Не задан OPENROUTER_API_KEY. Скопируйте .env.example в .env "
                "и вставьте ключ из https://openrouter.ai/keys"
            )
        _client = OpenAI(
            api_key=api_key,
            base_url=BASE_URL,
            default_headers={
                "HTTP-Referer": "http://localhost:8000",
                "X-Title": "Hotel Look prototype",
            },
        )
    return _client


def get_ai_answer(message: str, passport_received: bool) -> str:
    """Спрашивает модель, передавая сообщение гостя и статус паспорта."""
    status = "получен" if passport_received else "не получен"

    system_prompt = (
        "Ты — вежливый помощник стойки регистрации отеля. Отвечай кратко и по-русски.\n"
        "\n"
        "Текущий контекст бронирования:\n"
        f"- Статус паспорта гостя: {status}\n"
        "- Следующий шаг после получения паспорта: оплата залога.\n"
        "\n"
        "Правила:\n"
        "- Если гость спрашивает, как заселиться (например, «Как мне заселиться?»), "
        "а паспорт ещё НЕ получен: объясни, что сначала нужно предоставить паспорт, "
        "и дай ссылку для загрузки: https://example.com/passport\n"
        "- Если гость спрашивает, что делать дальше (например, «Что мне делать дальше?»), "
        "а паспорт уже ПОЛУЧЕН: сообщи, что паспорт принят, и следующим этапом будет "
        "оплата залога.\n"
        "- Не выдумывай ничего о бронировании сверх данного контекста."
    )

    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content
