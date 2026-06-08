from functools import lru_cache
from langchain_openai import ChatOpenAI
from app.core.config import get_settings


@lru_cache(maxsize=4)
def get_llm_client(temperature: float = 0.1, model_override: str | None = None) -> ChatOpenAI:
    """
    Returns a cached ChatOpenAI instance pointed at OpenRouter.
    Uses base_url override — standard LangChain OpenAI client works
    with OpenRouter out of the box via this pattern.
    """
    settings = get_settings()
    model_name = model_override if model_override else settings.PATHOLOGY_MODEL
    return ChatOpenAI(
        model=model_name,
        api_key=settings.OPENROUTER_API_KEY,
        base_url=settings.OPENROUTER_BASE_URL,
        temperature=temperature,
        max_tokens=4096,
        model_kwargs={
            "extra_headers": {
                "HTTP-Referer": "https://slay.health",
                "X-Title": "SlayHealth Pathology Agent",
            }
        },
    )
