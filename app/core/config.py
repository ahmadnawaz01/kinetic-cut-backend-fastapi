from functools import lru_cache
from typing import List

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Database
    MONGODB_URI: str = Field(..., description="MongoDB Atlas connection URI")
    MONGODB_DB_NAME: str = Field(default="kinetic_cut", description="MongoDB database name")

    # Auth / JWT
    JWT_SECRET_KEY: str = Field(
        ...,
        validation_alias=AliasChoices("JWT_SECRET_KEY", "JWT_SECRET"),
        min_length=16,
        description="Secret key for signing JWTs",
    )
    JWT_ALGORITHM: str = Field(default="HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=30, ge=1)
    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(default=7, ge=1)

    # Gemini AI (single key for both transcription & structured nutrition)
    GEMINI_API_KEY: str = Field(..., description="Google Gemini API key")
    GEMINI_TRANSCRIBE_MODEL: str = Field(default="gemini-transcribe-1")
    GEMINI_MODEL: str = Field(default="gemini-3.5-flash-lite")

    # App & CORS
    ENVIRONMENT: str = Field(default="development")
    ALLOWED_ORIGINS: str = Field(
        default="*",
        description="Comma-separated list of allowed CORS origins, or '*' to allow all origins",
    )

    # Audio upload limits
    MAX_AUDIO_UPLOAD_BYTES: int = Field(default=10 * 1024 * 1024)  # 10 MB

    @field_validator("ALLOWED_ORIGINS")
    @classmethod
    def validate_allowed_origins(cls, value: str) -> str:
        origins = [origin.strip() for origin in value.split(",") if origin.strip()]
        if not origins:
            raise ValueError("ALLOWED_ORIGINS must contain at least one origin or '*'.")
        return ",".join(origins)

    @property
    def allow_all_origins(self) -> bool:
        return "*" in self.cors_origins

    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.strip().lower() in {"prod", "production"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
