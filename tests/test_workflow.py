from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from finding_assistant.retrieval import SearchResult, render_documents
from finding_assistant.schemas import (
    Finding,
    FindingDecision,
    GroundingValidation,
    RequestClassification,
)
from finding_assistant.workflow import FindingWorkflow


class StructuredFake:
    def __init__(self, schema: type, owner: FakeModel):
        self.schema = schema
        self.owner = owner

    def invoke(self, messages: list[Any]):
        prompt = str(messages[-1].content)
        if self.schema is RequestClassification:
            is_document = "refund" in prompt.lower() or "refunds are available" in prompt.lower()
            return RequestClassification(document_question=is_document, reasoning="test routing")
        if self.schema is FindingDecision:
            return FindingDecision(
                finding=Finding(
                    title="Refund request may expire",
                    severity="medium",
                    evidence="Refunds are available within 14 days.",
                    recommendation="Submit the request within 14 days.",
                ),
                explanation="The fixture supports the deadline.",
            )
        if self.schema is GroundingValidation:
            return GroundingValidation(
                supported=True,
                answer_supported=True,
                finding_supported=True,
                explanation="All claims match the supplied fixture.",
                cited_pages=[2],
            )
        raise AssertionError(f"unexpected schema: {self.schema}")


class FakeModel:
    def with_structured_output(self, schema: type) -> StructuredFake:
        return StructuredFake(schema, self)

    def invoke(self, messages: list[Any]) -> AIMessage:
        return AIMessage(content="Refunds are available within 14 days [page 2].")


class FakeSearcher:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.queries: list[str] = []

    def search(self, query: str) -> SearchResult:
        self.queries.append(query)
        return SearchResult(self.documents, render_documents(self.documents))


def test_supported_question_routes_retrieves_and_returns_finding() -> None:
    searcher = FakeSearcher(
        [
            Document(
                page_content="Refunds are available within 14 days.",
                metadata={"page_number": 2},
            )
        ]
    )
    workflow = FindingWorkflow(FakeModel(), searcher)  # type: ignore[arg-type]

    report = workflow.invoke("When can I request a refund?", thread_id="supported")

    assert report.route == "retrieve"
    assert report.search_called is True
    assert report.retrieved_pages == [2]
    assert report.finding is not None
    assert report.validation.supported is True
    assert len(searcher.queries) == 1


def test_same_thread_supplies_history_but_new_thread_does_not() -> None:
    document = Document(
        page_content="Refunds are available within 14 days.", metadata={"page_number": 2}
    )
    searcher = FakeSearcher([document])
    workflow = FindingWorkflow(FakeModel(), searcher)  # type: ignore[arg-type]

    workflow.invoke("Tell me about refunds", thread_id="thread-a")
    same_thread = workflow.invoke("What should I do next?", thread_id="thread-a")
    new_thread = workflow.invoke("What should I do next?", thread_id="thread-b")

    assert same_thread.route == "retrieve"
    assert new_thread.route == "no_retrieval"
    assert "Tell me about refunds" in searcher.queries[-1]


def test_no_retrieved_documents_reports_insufficient_evidence() -> None:
    workflow = FindingWorkflow(FakeModel(), FakeSearcher([]))  # type: ignore[arg-type]

    report = workflow.invoke("What is the refund rule?", thread_id="empty")

    assert report.route == "retrieve"
    assert report.finding is None
    assert report.validation.supported is False
    assert "does not provide enough evidence" in report.answer
