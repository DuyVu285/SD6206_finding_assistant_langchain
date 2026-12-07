import pytest
from pydantic import ValidationError

from finding_assistant.config import Settings


def test_openai_configuration_accepts_api_key() -> None:
    settings = Settings(_env_file=None, openai_api_key="test-key")
    assert settings.model_provider == "openai"
    assert settings.chunk_overlap < settings.chunk_size


def test_configuration_rejects_overlap_larger_than_chunk() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(
            _env_file=None,
            openai_api_key="test-key",
            chunk_size=200,
            chunk_overlap=200,
        )


def test_azure_configuration_lists_missing_values() -> None:
    with pytest.raises(ValidationError, match="missing Azure settings"):
        Settings(_env_file=None, model_provider="azure_openai")
