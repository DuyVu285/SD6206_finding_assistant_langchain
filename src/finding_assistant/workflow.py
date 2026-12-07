from __future__ import annotations

from typing import Annotated, Any, Protocol, TypedDict, cast

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from finding_assistant.agent import message_text
from finding_assistant.retrieval import SearchResult
from finding_assistant.schemas import (
    FindingDecision,
    GroundingValidation,
    Report,
    RequestClassification,
)


class Searcher(Protocol):
    def search(self, query: str) -> SearchResult: ...


class WorkflowState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    classification: dict[str, Any]
    route: str
    retrieved_documents: list[dict[str, Any]]
    answer: str
    finding: dict[str, Any] | None
    validation: dict[str, Any]
    report: dict[str, Any]
    search_called: bool


CLASSIFICATION_PROMPT = """Classify whether the latest request asks about the BonBon FAQ.
A short follow-up such as 'what about refunds?' is a document question when earlier messages show
that it follows a FAQ discussion. Greetings and unrelated general questions are not document
questions. Return the classification and a short reason.
"""

ANSWER_PROMPT = """Answer the user's latest question using only the retrieved FAQ passages.
Cite every factual claim with [page N]. If the passages are insufficient, say so clearly. Do not
use outside knowledge.
"""

FINDING_PROMPT = """Extract a finding only if the FAQ passages and answer establish a concrete
risk, gap, inconsistency, or actionable issue. Evidence must be traceable to the supplied passages.
Ordinary neutral FAQ answers usually have no finding. Return finding=null when evidence is weak.
"""

VALIDATION_PROMPT = """Check whether every claim in the answer and optional finding is supported
by the retrieved FAQ passages. Treat a null finding as supported. Reject invented facts, severity,
recommendations, or page citations. cited_pages must include only pages actually supplied.
"""

OUT_OF_SCOPE_ANSWER = "I can answer BonBon FAQ questions. Please ask a question about that FAQ."
NO_EVIDENCE_ANSWER = "The retrieved FAQ has insufficient evidence to answer this question."


def _history_text(messages: list[AnyMessage], *, limit: int = 8) -> str:
    lines: list[str] = []
    for item in messages[-limit:]:
        role = "user" if isinstance(item, HumanMessage) else "assistant"
        lines.append(f"{role}: {message_text(item)}")
    return "\n".join(lines)


def _document_to_dict(document: Document) -> dict[str, Any]:
    return {"page_content": document.page_content, "metadata": dict(document.metadata)}


def _render_state_documents(documents: list[dict[str, Any]]) -> str:
    passages: list[str] = []
    for document in documents:
        page = document["metadata"].get("page_number", "unknown")
        passages.append(f"[FAQ page {page}]\n{document['page_content'].strip()}")
    return "\n\n".join(passages)


class FindingWorkflow:
    def __init__(
        self,
        model: BaseChatModel,
        searcher: Searcher,
        *,
        checkpointer: InMemorySaver | None = None,
    ) -> None:
        self._model = model
        self._searcher = searcher
        self._classification_model = model.with_structured_output(RequestClassification)
        self._finding_model = model.with_structured_output(FindingDecision)
        self._validation_model = model.with_structured_output(GroundingValidation)
        self.graph = self._build_graph(checkpointer or InMemorySaver())

    def _build_graph(self, checkpointer: InMemorySaver):
        builder = StateGraph(WorkflowState)
        builder.add_node("classify", self._classify)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("generate", self._generate)
        builder.add_node("extract_finding", self._extract_finding)
        builder.add_node("validate_grounding", self._validate_grounding)
        builder.add_node("assemble_report", self._assemble_report)

        builder.add_edge(START, "classify")
        builder.add_conditional_edges(
            "classify",
            self._route,
            {"retrieve": "retrieve", "no_retrieval": "generate"},
        )
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", "extract_finding")
        builder.add_edge("extract_finding", "validate_grounding")
        builder.add_edge("validate_grounding", "assemble_report")
        builder.add_edge("assemble_report", END)
        return builder.compile(checkpointer=checkpointer)

    def _classify(self, state: WorkflowState) -> dict[str, Any]:
        result = self._classification_model.invoke(
            [
                SystemMessage(content=CLASSIFICATION_PROMPT),
                HumanMessage(content=_history_text(state.get("messages", []))),
            ]
        )
        classification = cast(RequestClassification, result)
        route = "retrieve" if classification.document_question else "no_retrieval"
        return {"classification": classification.model_dump(), "route": route}

    @staticmethod
    def _route(state: WorkflowState) -> str:
        return state["route"]

    def _retrieve(self, state: WorkflowState) -> dict[str, Any]:
        history = _history_text(state.get("messages", []), limit=4)
        result = self._searcher.search(history or state["question"])
        return {
            "retrieved_documents": [_document_to_dict(doc) for doc in result.documents],
            "search_called": True,
        }

    def _generate(self, state: WorkflowState) -> dict[str, Any]:
        if state["route"] == "no_retrieval":
            return {
                "answer": OUT_OF_SCOPE_ANSWER,
                "retrieved_documents": [],
                "search_called": False,
            }

        documents = state.get("retrieved_documents", [])
        if not documents:
            return {
                "answer": NO_EVIDENCE_ANSWER,
            }

        response = self._model.invoke(
            [
                SystemMessage(content=ANSWER_PROMPT),
                HumanMessage(
                    content=(
                        f"Conversation:\n{_history_text(state.get('messages', []))}\n\n"
                        f"Retrieved passages:\n{_render_state_documents(documents)}"
                    )
                ),
            ]
        )
        return {"answer": message_text(response)}

    def _extract_finding(self, state: WorkflowState) -> dict[str, Any]:
        documents = state.get("retrieved_documents", [])
        if not documents:
            return {"finding": None}
        result = self._finding_model.invoke(
            [
                SystemMessage(content=FINDING_PROMPT),
                HumanMessage(
                    content=(
                        f"Answer:\n{state['answer']}\n\n"
                        f"Passages:\n{_render_state_documents(documents)}"
                    )
                ),
            ]
        )
        decision = cast(FindingDecision, result)
        return {"finding": decision.finding.model_dump() if decision.finding else None}

    def _validate_grounding(self, state: WorkflowState) -> dict[str, Any]:
        documents = state.get("retrieved_documents", [])
        if state["route"] == "no_retrieval":
            validation = GroundingValidation(
                supported=True,
                answer_supported=True,
                finding_supported=True,
                explanation="No FAQ claim or finding was made for the out-of-scope request.",
                cited_pages=[],
            )
            return {"validation": validation.model_dump()}
        if not documents:
            validation = GroundingValidation(
                supported=False,
                answer_supported=False,
                finding_supported=True,
                explanation="No FAQ passages were retrieved.",
                cited_pages=[],
            )
            return {"validation": validation.model_dump()}

        result = self._validation_model.invoke(
            [
                SystemMessage(content=VALIDATION_PROMPT),
                HumanMessage(
                    content=(
                        f"Answer:\n{state['answer']}\n\nFinding:\n{state.get('finding')}\n\n"
                        f"Passages:\n{_render_state_documents(documents)}"
                    )
                ),
            ]
        )
        validation = cast(GroundingValidation, result)
        return {"validation": validation.model_dump()}

    @staticmethod
    def _assemble_report(state: WorkflowState) -> dict[str, Any]:
        validation = GroundingValidation.model_validate(state["validation"])
        answer = state["answer"]
        finding = state.get("finding")
        if not validation.answer_supported:
            answer = (
                "The retrieved FAQ does not provide enough evidence for a grounded answer. "
                f"Validation detail: {validation.explanation}"
            )
        if not validation.finding_supported:
            finding = None

        pages = sorted(
            {
                int(item["metadata"]["page_number"])
                for item in state.get("retrieved_documents", [])
                if isinstance(item.get("metadata", {}).get("page_number"), int)
            }
        )
        report = Report(
            question=state["question"],
            route=cast(Any, state["route"]),
            answer=answer,
            finding=finding,
            validation=validation,
            retrieved_pages=pages,
            search_called=state.get("search_called", False),
        )
        return {
            "answer": answer,
            "finding": report.finding.model_dump() if report.finding else None,
            "report": report.model_dump(),
            "messages": [AIMessage(content=answer)],
        }

    def invoke(self, question: str, *, thread_id: str) -> Report:
        result = self.graph.invoke(
            {"question": question, "messages": [HumanMessage(content=question)]},
            {"configurable": {"thread_id": thread_id}},
        )
        return Report.model_validate(result["report"])
