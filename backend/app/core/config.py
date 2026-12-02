"""
Application Configuration

Centralized configuration using Pydantic Settings.
All configuration is loaded from environment variables.

Environment Variables:
    DATABASE_URL: PostgreSQL connection string (NeonDB)
    QDRANT_URL: Vector database URL
    QDRANT_API_KEY: Vector database API key
    HF_TOKEN: Hugging Face API token for Inference API calls
    ENVIRONMENT: development | staging | production
    CORS_ORIGINS: Comma-separated list of allowed CORS origins (e.g., "http://localhost:3000,https://example.com")

"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the backend root (backend/) once at import time.
# In Docker (WORKDIR /app) this is /app; locally it's the backend/ folder.
_BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )
    
    # ----- Application -----
    PROJECT_NAME: str = "LlmForge"
    VERSION: str = "0.1.0"
    API_V1_PREFIX: str = "/api/v1"
    ENVIRONMENT: str = "development"
    # Non-secret release metadata only. Normally embedded by the build workflow.
    BUILD_COMMIT: str = ""
    BUILD_ID: str = ""
    
    # ----- CORS -----
    # Comma-separated string of allowed origins, parsed into a list.
    # Trailing slashes are stripped automatically (browsers send Origin without them).
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000,https://llmforge.vercel.app"

    @property
    def cors_origins_list(self) -> list[str]:
        """Return CORS_ORIGINS as a Python list (split on commas, trailing slashes stripped)."""
        return [o.strip().rstrip("/") for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def data_dir(self) -> Path:
        """Absolute path to the data/ directory (datasets, knowledge_base, cache)."""
        return _BACKEND_ROOT / "data"

    @property
    def configs_dir(self) -> Path:
        """Absolute path to the configs/ directory (CoT examples, sample questions)."""
        return _BACKEND_ROOT / "configs"

    # ----- Database (NeonDB) -----
    DATABASE_URL: str = ""  # Required: postgresql://...
    
    DB_POOL_SIZE: int = 2
    DB_MAX_OVERFLOW: int = 1
    DB_POOL_TIMEOUT: float = 10

    # Clerk session verification. No development authentication bypass.
    CLERK_ISSUER_URL: str = ""
    CLERK_AUTHORIZED_PARTIES: str = "http://localhost:3000"
    CLERK_AUDIENCE: str = ""
    CLERK_JWT_PUBLIC_KEY: str = ""  # Optional PEM for networkless verification
    
    # ----- Local-Only RAG (Qdrant) -----
    RAG_ENABLED: bool = False
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION_NAME: str = "documents"
    
    # ----- Hugging Face -----
    HF_TOKEN: str = ""  # Hugging Face API token for Inference API calls

    # Small hosted benchmark profile. These are application budgets, not quotas.
    BENCHMARK_MAX_SAMPLES: int = Field(20, ge=1, le=500)
    BENCHMARK_MAX_CALLS: int = Field(20, ge=1, le=1000)
    BENCHMARK_MAX_SECONDS: int = Field(300, ge=1, le=3600)
    BENCHMARK_CALL_TIMEOUT_SECONDS: int = Field(30, ge=1, le=120)
    BENCHMARK_REACT_MAX_SAMPLES: int = Field(5, ge=1, le=20)
    BENCHMARK_REACT_MAX_ITERATIONS: int = Field(3, ge=1, le=20)
    
    # ----- Multi-Provider Adapters -----
    OPENROUTER_API_KEY: str = ""   # Get from https://openrouter.ai/keys
    GROQ_API_KEY: str = ""         # Get from https://console.groq.com/keys
    
    # ----- Logging -----
    LOG_LEVEL: str = "INFO"

    # ----- Observability (Sentry & Optional Tracing) -----
    SENTRY_DSN: str = ""  # Optional: Sentry DSN for error reporting
    OTEL_ENABLED: bool = False
    OTEL_EXPORTER: str = "memory"  # memory | jsonl | otlp
    OTEL_JSONL_PATH: str = ""


# Global settings instance
settings = Settings()
