"""
CLR Configuration Management
Centralized settings loaded from environment variables
"""

from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://clr_user:clr_password@localhost:5432/clr_db",
        alias="DATABASE_URL"
    )
    database_url_sync: str = Field(
        default="postgresql://clr_user:clr_password@localhost:5432/clr_db",
        alias="DATABASE_URL_SYNC"
    )
    
    # Redis
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        alias="REDIS_URL"
    )
    
    # Ollama
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        alias="OLLAMA_BASE_URL"
    )
    small_model: str = Field(
        default="llama3:8b-instruct",
        alias="SMALL_MODEL"
    )
    big_model: str = Field(
        default="llama3:70b",
        alias="BIG_MODEL"
    )
    
    # Router Settings
    default_timeout_small: int = Field(default=30, alias="DEFAULT_TIMEOUT_SMALL")
    default_timeout_big: int = Field(default=120, alias="DEFAULT_TIMEOUT_BIG")
    max_retries: int = Field(default=2, alias="MAX_RETRIES")
    escalation_threshold: float = Field(default=0.6, alias="ESCALATION_THRESHOLD")
    
    # Metrics
    enable_metrics: bool = Field(default=True, alias="ENABLE_METRICS")
    metrics_retention_days: int = Field(default=30, alias="METRICS_RETENTION_DAYS")
    
    # Training
    auto_retrain: bool = Field(default=True, alias="AUTO_RETRAIN")
    retrain_interval_hours: int = Field(default=24, alias="RETRAIN_INTERVAL_HOURS")
    min_samples_for_retrain: int = Field(default=1000, alias="MIN_SAMPLES_FOR_RETRAIN")
    
    # Model paths
    difficulty_model_path: str = Field(
        default="models/difficulty_model.pkl",
        alias="DIFFICULTY_MODEL_PATH"
    )
    embeddings_cache_path: str = Field(
        default="models/embeddings_cache",
        alias="EMBEDDINGS_CACHE_PATH"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()
