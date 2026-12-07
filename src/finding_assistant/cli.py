from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from finding_assistant.agent import FAQAgent
from finding_assistant.config import Settings
from finding_assistant.indexing import build_index, vector_store
from finding_assistant.models import build_chat_model, build_embeddings
from finding_assistant.retrieval import DocumentSearcher
from finding_assistant.workflow import FindingWorkflow


def _runtime() -> tuple[Settings, Any, DocumentSearcher]:
    settings = Settings()
    embeddings = build_embeddings(settings)
    store = vector_store(settings, embeddings)
    if not store.get(include=[]).get("ids"):
        raise RuntimeError("the Chroma index is empty; run `finding-assistant index` first")
    return settings, build_chat_model(settings), DocumentSearcher(store, k=settings.retrieval_k)


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _write_output(path: str | None, value: dict[str, Any]) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BonBon FAQ finding assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="index the configured FAQ PDF")
    index_parser.add_argument("--reset", action="store_true", help="replace an existing collection")

    agent_parser = subparsers.add_parser("agent", help="ask the LangChain tool-calling agent")
    agent_parser.add_argument("question")
    agent_parser.add_argument("--thread-id", default="demo-agent")
    agent_parser.add_argument(
        "--follow-up",
        help="ask a second question in the same thread and compare it with a new thread",
    )

    graph_parser = subparsers.add_parser("graph", help="run the verified LangGraph workflow")
    graph_parser.add_argument("question")
    graph_parser.add_argument("--thread-id", default="demo-graph")
    graph_parser.add_argument("--output")

    subparsers.add_parser("demo", help="demonstrate retrieval and same-thread memory")
    return parser


def main() -> None:
    args = make_parser().parse_args()

    if args.command == "index":
        settings = Settings()
        count = build_index(settings, build_embeddings(settings), reset=args.reset)
        print(f"Indexed {count} chunks from {settings.faq_pdf_path} into {settings.chroma_path}")
        return

    _, model, searcher = _runtime()
    if args.command == "agent":
        agent = FAQAgent(model, searcher)
        first = agent.ask(args.question, thread_id=args.thread_id)
        if not args.follow_up:
            _print_json(first)
            return
        same_thread = agent.ask(args.follow_up, thread_id=args.thread_id)
        new_thread = agent.ask(args.follow_up, thread_id=f"{args.thread_id}-new")
        _print_json(
            {
                "first_turn": first,
                "same_thread_follow_up": same_thread,
                "different_thread_same_words": new_thread,
            }
        )
        return

    workflow = FindingWorkflow(model, searcher)
    if args.command == "graph":
        report = workflow.invoke(args.question, thread_id=args.thread_id)
        value = report.model_dump(mode="json")
        print(f"routing_decision={report.route}")
        print(f"search_document_called={str(report.search_called).lower()}")
        _print_json(value)
        _write_output(args.output, value)
        return

    first = workflow.invoke("What does the FAQ say about refunds?", thread_id="same-thread")
    follow_up = workflow.invoke("What steps should I take?", thread_id="same-thread")
    new_thread = workflow.invoke("What steps should I take?", thread_id="new-thread")
    _print_json(
        {
            "first_turn": first.model_dump(mode="json"),
            "same_thread_follow_up": follow_up.model_dump(mode="json"),
            "different_thread_same_words": new_thread.model_dump(mode="json"),
        }
    )
