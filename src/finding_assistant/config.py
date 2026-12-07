from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    model_provider: Literal["openai", "azure_openai", "openai_compatible"] = "openai"
    model_name: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"

    openai_api_key: str | None = None
    openai_base_url: str | None = None

    azure_openai_api_key: str | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    faq_pdf_path: Path = Path("data/BonBon FAQ.pdf")
    chroma_path: Path = Path(".chroma")
    chroma_collection: str = "bonbon-faq"
    chunk_size: int = Field(default=800, ge=100)
    chunk_overlap: int = Field(default=120, ge=0)
    retrieval_k: int = Field(default=4, ge=1, le=20)

    @model_validator(mode="after")
    def validate_provider_configuration(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.model_provider in {"openai", "openai_compatible"} and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for the selected provider")
        if self.model_provider == "openai_compatible" and not self.openai_base_url:
            raise ValueError("OPENAI_BASE_URL is required for openai_compatible")
        if self.model_provider == "azure_openai":
            required = {
                "AZURE_OPENAI_API_KEY": self.azure_openai_api_key,
                "AZURE_OPENAI_ENDPOINT": self.azure_openai_endpoint,
                "AZURE_OPENAI_CHAT_DEPLOYMENT": self.azure_openai_chat_deployment,
                "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": self.azure_openai_embedding_deployment,
            }
            missing = [name for name, value in required.items() if not value]
            if missing:
                raise ValueError(f"missing Azure settings: {', '.join(missing)}")
        return self
