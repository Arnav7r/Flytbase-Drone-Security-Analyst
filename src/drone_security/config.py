"""Application settings with independent VLM and LangChain LLM configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from drone_security.exceptions import ConfigurationError

ProviderMode = Literal["simulation", "gemini"]


class VLMConfig(BaseSettings):
    """Independent configuration for the Vision Language Model perception layer."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    provider: ProviderMode = Field(default="simulation", alias="VLM_PROVIDER")
    model_name: str = Field(default="gemini-3.8-flash", alias="GEMINI_VLM_MODEL")
    api_key: str | None = Field(default=None, alias="GEMINI_VLM_API_KEY")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0, alias="GEMINI_VLM_TEMPERATURE")
    max_output_tokens: int = Field(
        default=2048, ge=128, le=65536, alias="GEMINI_VLM_MAX_OUTPUT_TOKENS"
    )
    timeout_sec: float = Field(default=30.0, gt=0.0, alias="GEMINI_VLM_TIMEOUT_SEC")
    max_retries: int = Field(default=3, ge=0, le=10, alias="GEMINI_VLM_MAX_RETRIES")
    retry_base_delay_sec: float = Field(
        default=1.0, ge=0.0, alias="GEMINI_VLM_RETRY_BASE_DELAY_SEC"
    )
    retry_max_delay_sec: float = Field(
        default=16.0, ge=0.0, alias="GEMINI_VLM_RETRY_MAX_DELAY_SEC"
    )
    certainty_threshold: float = Field(
        default=0.65, ge=0.0, le=1.0, alias="VLM_CERTAINTY_THRESHOLD"
    )
    enable_frame_cache: bool = Field(default=True, alias="VLM_ENABLE_FRAME_CACHE")
    frame_cache_size: int = Field(default=256, ge=1, alias="VLM_FRAME_CACHE_SIZE")

    def resolve_api_key(self, fallback_key: str | None = None) -> str | None:
        """Return active API key for Gemini VLM, or None in simulation mode."""
        if self.provider == "simulation":
            return None
        resolved = (self.api_key or fallback_key or "").strip()
        if not resolved:
            raise ConfigurationError(
                "VLM_PROVIDER is set to 'gemini' but neither GEMINI_VLM_API_KEY nor "
                "GEMINI_API_KEY is configured.",
                details={"provider": self.provider, "model_name": self.model_name},
            )
        return resolved


class AgentLLMConfig(BaseSettings):
    """Independent configuration for the LangChain historical analyst LLM."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    provider: ProviderMode = Field(default="simulation", alias="AGENT_LLM_PROVIDER")
    model_name: str = Field(default="gemini-3.8-flash", alias="LANGCHAIN_LLM_MODEL")
    api_key: str | None = Field(default=None, alias="LANGCHAIN_GEMINI_API_KEY")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0, alias="LANGCHAIN_LLM_TEMPERATURE")
    max_output_tokens: int = Field(
        default=2048, ge=128, le=65536, alias="LANGCHAIN_LLM_MAX_OUTPUT_TOKENS"
    )
    timeout_sec: float = Field(default=30.0, gt=0.0, alias="LANGCHAIN_LLM_TIMEOUT_SEC")

    def resolve_api_key(self, fallback_key: str | None = None) -> str | None:
        """Return active API key for LangChain LLM, or None in simulation mode."""
        if self.provider == "simulation":
            return None
        resolved = (self.api_key or fallback_key or "").strip()
        if not resolved:
            raise ConfigurationError(
                "AGENT_LLM_PROVIDER is set to 'gemini' but neither LANGCHAIN_GEMINI_API_KEY "
                "nor GEMINI_API_KEY is configured.",
                details={"provider": self.provider, "model_name": self.model_name},
            )
        return resolved


class AppSettings(BaseSettings):
    """Top-level application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: Literal["json", "text"] = Field(default="json", alias="LOG_FORMAT")

    data_dir: Path = Field(default=Path("./data"), alias="DATA_DIR")
    sqlite_db_path: Path = Field(default=Path("./data/drone_security.db"), alias="SQLITE_DB_PATH")
    frames_dir: Path = Field(default=Path("./data/frames"), alias="FRAMES_DIR")

    default_property_id: str = Field(default="PROP-ALPHA", alias="DEFAULT_PROPERTY_ID")
    default_drone_id: str = Field(default="DRONE-01", alias="DEFAULT_DRONE_ID")

    property_zones_config: Path = Field(
        default=Path("./configs/property_zones.yaml"), alias="PROPERTY_ZONES_CONFIG"
    )
    alert_rules_config: Path = Field(
        default=Path("./configs/alert_rules.yaml"), alias="ALERT_RULES_CONFIG"
    )

    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")

    cors_allowed_origins: str = Field(default="", alias="CORS_ALLOWED_ORIGINS")
    cors_origin_regex: str | None = Field(
        default=r"^https://[a-zA-Z0-9-]+\.streamlit\.app$",
        alias="CORS_ALLOW_ORIGIN_REGEX",
    )

    vlm: VLMConfig = Field(default_factory=VLMConfig)
    agent_llm: AgentLLMConfig = Field(default_factory=AgentLLMConfig)

    @property
    def parsed_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS allowed origins into normalized origin strings."""
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_allowed_origins.split(",")
            if origin.strip()
        ]

    @model_validator(mode="after")
    def _align_storage_paths(self) -> AppSettings:
        """Align sqlite_db_path and frames_dir under data_dir when data_dir is customized."""
        if "data_dir" in self.model_fields_set:
            if "sqlite_db_path" not in self.model_fields_set:
                self.sqlite_db_path = self.data_dir / "drone_security.db"
            if "frames_dir" not in self.model_fields_set:
                self.frames_dir = self.data_dir / "frames"
        return self

    def ensure_runtime_dirs(self) -> None:
        """Create local runtime directories for DB and frame storage if absent."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)


def load_settings() -> AppSettings:
    """Instantiate AppSettings and nested independent model configurations."""
    return AppSettings(vlm=VLMConfig(), agent_llm=AgentLLMConfig())
