"""Application settings loaded from environment variables or .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for EvalForge backend and CLI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    evalforge_database_url: str = "sqlite:///./evalforge.db"
    evalforge_auto_seed: bool = True
    evalforge_cors_origins: str = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"
    evalforge_default_concurrency: int = 6

    # Optional external LLM provider credentials
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.evalforge_cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
