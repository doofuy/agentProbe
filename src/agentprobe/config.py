from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENTPROBE_", env_file=".env", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8000
    postgres_dsn: str = "postgresql://agentprobe:agentprobe@localhost:5432/agentprobe"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    default_judge_model: str = "gpt-4o-mini"
    default_concurrency: int = 8


def load_settings() -> Settings:
    return Settings()
