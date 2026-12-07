from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from finding_assistant.retrieval import DocumentSearcher

SYSTEM_PROMPT = """You answer questions using the BonBon FAQ.
For every FAQ question, call search_document before answering. Use only the passages returned by
the tool. Cite claims as [page N]. If the passages do not support an answer, explicitly say that
the FAQ contains insufficient evidence. Never invent a policy, page, or finding.
"""


def message_text(message: BaseMessage) -> str:
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
    if isinstance(message.content, str):
        return message.content
    if isinstance(message.content, list):
        return "".join(
            block.get("text", "")
            for block in message.content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(message.content)


class FAQAgent:
    def __init__(
        self,
        model: BaseChatModel,
        searcher: DocumentSearcher,
        *,
        checkpointer: InMemorySaver | None = None,
    ) -> None:
        self._agent = create_agent(
            model=model,
            tools=[searcher.as_tool()],
            system_prompt=SYSTEM_PROMPT,
            checkpointer=checkpointer or InMemorySaver(),
        )

    def ask(self, question: str, *, thread_id: str) -> dict[str, Any]:
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            {"configurable": {"thread_id": thread_id}},
        )
        messages: list[BaseMessage] = result["messages"]
        search_calls = sum(
            1
            for item in messages
            if isinstance(item, ToolMessage) and item.name == "search_document"
        )
        return {
            "thread_id": thread_id,
            "question": question,
            "answer": message_text(messages[-1]),
            "search_document_calls": search_calls,
        }
