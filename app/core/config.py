from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal

class Settings(BaseSettings):
    # Application Config
    APP_ENV: Literal["development", "production", "testing"] = "development"
    LOG_LEVEL: str = "DEBUG"
    REPORT_CACHE_TTL_SECONDS: int = 3600
    
    # OpenRouter API Config
    OPENROUTER_API_KEY: str = "sk-or-v1-dummy"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    PATHOLOGY_MODEL: str = "meta-llama/llama-3.3-70b-instruct"
    
    # LangGraph Config
    LANGGRAPH_CHECKPOINTER: Literal["memory", "redis"] = "memory"
    REDIS_URL: str = "redis://localhost:6379/0"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

def get_settings() -> Settings:
    return Settings()
