from pathlib import Path

from finding_assistant.config import Settings
from finding_assistant.indexing import load_and_split_pdf


def test_bonbon_pdf_chunks_preserve_page_numbers_and_source() -> None:
    pdf_path = Path(__file__).resolve().parents[1] / "data" / "BonBon FAQ.pdf"
    settings = Settings(
        _env_file=None,
        model_provider="openai",
        openai_api_key="test-key",
        faq_pdf_path=pdf_path,
    )

    chunks = load_and_split_pdf(settings)

    assert {chunk.metadata["page_number"] for chunk in chunks} == set(range(1, 15))
    assert all(chunk.metadata["source"] == pdf_path.name for chunk in chunks)
    assert any(
        chunk.metadata["page_number"] == 10
        and "Isolate the infected computer" in chunk.page_content
        for chunk in chunks
    )
