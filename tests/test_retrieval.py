from langchain_core.documents import Document

from finding_assistant.retrieval import render_documents


def test_render_documents_includes_one_based_page_citation() -> None:
    rendered = render_documents(
        [
            Document(
                page_content="Refunds are available within 14 days.", metadata={"page_number": 3}
            )
        ]
    )
    assert "[FAQ page 3]" in rendered
    assert "14 days" in rendered


def test_render_documents_handles_no_results() -> None:
    assert "No relevant passage" in render_documents([])
