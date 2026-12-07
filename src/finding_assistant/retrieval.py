from __future__ import annotations

from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool


@dataclass(frozen=True)
class SearchResult:
    documents: list[Document]
    rendered: str


def render_documents(documents: list[Document]) -> str:
    if not documents:
        return "No relevant passage was found in the FAQ."
    passages: list[str] = []
    for document in documents:
        page = document.metadata.get("page_number", "unknown")
        passages.append(f"[FAQ page {page}]\n{document.page_content.strip()}")
    return "\n\n".join(passages)


class DocumentSearcher:
    def __init__(self, store: Chroma, *, k: int = 4):
        self._retriever = store.as_retriever(search_kwargs={"k": k})

    def search(self, query: str) -> SearchResult:
        documents = self._retriever.invoke(query)
        return SearchResult(documents=documents, rendered=render_documents(documents))

    def as_tool(self) -> BaseTool:
        @tool("search_document")
        def search_document(query: str) -> str:
            """Search BonBon FAQ and return relevant passages with page citations."""
            return self.search(query).rendered

        return search_document
