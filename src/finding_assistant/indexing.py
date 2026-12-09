from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from finding_assistant.config import Settings


def load_and_split_pdf(settings: Settings) -> list[Document]:
    pdf_path = settings.faq_pdf_path
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"FAQ PDF not found at {pdf_path}. Add it there or set FAQ_PDF_PATH."
        )

    with pdf_path.open("rb") as pdf_file:
        reader = PdfReader(pdf_file)
        page_labels = reader.page_labels
        pages = [
            Document(
                page_content=page.extract_text().strip(),
                metadata={
                    "source": pdf_path.name,
                    "page": index,
                    "page_label": page_labels[index],
                    "page_number": index + 1,
                    "total_pages": len(reader.pages),
                },
            )
            for index, page in enumerate(reader.pages)
        ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(pages)


def vector_store(settings: Settings, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_path),
    )


def build_index(settings: Settings, embeddings: Embeddings, *, reset: bool = False) -> int:
    documents = load_and_split_pdf(settings)
    store = vector_store(settings, embeddings)

    existing = store.get(include=[])
    if existing.get("ids") and not reset:
        raise RuntimeError("the collection already contains documents; rerun with --reset")
    if existing.get("ids"):
        store.delete_collection()
        store = vector_store(settings, embeddings)

    store.add_documents(documents)
    return len(documents)


def index_exists(settings: Settings) -> bool:
    return Path(settings.chroma_path).exists()
