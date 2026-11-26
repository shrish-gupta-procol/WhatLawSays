from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    PROJECT_NAME: str = "WhatLawSays Backend"
    API_V1_STR: str = "/api/v1"

    # Up to eight keys. A call that hits a rate limit or a spent quota on one key
    # moves on to the next (see src/core/groq_pool.py). Groq counts limits per
    # account, so the extra keys only help when they come from other accounts.
    GROQ_API_KEY: str = ""
    GROQ_API_KEY_2: str = ""
    GROQ_API_KEY_3: str = ""
    GROQ_API_KEY_4: str = ""
    GROQ_API_KEY_5: str = ""
    GROQ_API_KEY_6: str = ""
    GROQ_API_KEY_7: str = ""
    GROQ_API_KEY_8: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    # Used when every key has hit its limit on GROQ_MODEL. Groq counts limits
    # per model, so this model has a budget of its own. Empty turns it off.
    GROQ_FALLBACK_MODEL: str = "openai/gpt-oss-20b"
    # Seconds to wait for Groq to start answering (and between streamed pieces)
    # before trying the next key.
    GROQ_TIMEOUT_SECONDS: float = 30.0
    CROSS_ENCODER_MODEL: str = "BAAI/bge-reranker-base"

    QDRANT_URL: str = "http://localhost:6333"
    REDIS_URL: str = "redis://localhost:6379/0"
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5433/whatlawsays"

    RATE_LIMIT_PER_MINUTE: int = 10

    CONTRACT_LLM_CONCURRENCY: int = 4
    CONTRACT_LLM_CALL_BUDGET: int = 40
    CONTRACT_HOT_BATCH: int = 4
    CONTRACT_WARM_BATCH: int = 10
    CONTRACT_CLASSIFY_BATCH: int = 12

    FIREBASE_PROJECT_ID: str = ""

    # Where the built React app lives. The Docker image copies it to /app/static.
    FRONTEND_DIST: str = str(_REPO_ROOT / "frontend" / "dist")

    @property
    def groq_api_keys(self) -> list[str]:
        """The configured Groq keys, in order, blanks and repeats left out."""
        keys = [
            self.GROQ_API_KEY,
            self.GROQ_API_KEY_2,
            self.GROQ_API_KEY_3,
            self.GROQ_API_KEY_4,
            self.GROQ_API_KEY_5,
            self.GROQ_API_KEY_6,
            self.GROQ_API_KEY_7,
            self.GROQ_API_KEY_8,
        ]
        return list(dict.fromkeys(k.strip() for k in keys if k and k.strip()))

    @property
    def groq_models(self) -> list[str]:
        """The main model, then the fallback if it is set and different."""
        models = [self.GROQ_MODEL.strip(), self.GROQ_FALLBACK_MODEL.strip()]
        return list(dict.fromkeys(m for m in models if m))


settings = Settings()
