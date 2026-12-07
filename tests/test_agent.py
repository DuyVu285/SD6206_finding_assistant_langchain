from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from finding_assistant.agent import FAQAgent


class ToolProvider:
    def as_tool(self):
        @tool("search_document")
        def search_document(query: str) -> str:
            """Return fixture FAQ evidence for a query."""
            return f"fixture for {query}"

        return search_document


def test_agent_constructs_with_langchain_v1_create_agent() -> None:
    model = ChatOpenAI(model="gpt-4.1-mini", api_key="test-key", temperature=0)
    agent = FAQAgent(model, ToolProvider())  # type: ignore[arg-type]
    assert agent is not None
