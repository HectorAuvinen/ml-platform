from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore")
    database_url: str = "postgresql+psycopg://agent_service:change-me@localhost:5432/agent_service"
    api_key: str = Field(min_length=16)
    artifact_dir: str = "./data/artifacts"
    max_upload_bytes: int = Field(default=20 * 1024**3, gt=0)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_seconds: float = Field(default=120, gt=0)
    portfolio_chat_enabled: bool = False
    portfolio_model: str = "hector-portfolio:latest"
    portfolio_min_interval_seconds: float = Field(default=3, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
