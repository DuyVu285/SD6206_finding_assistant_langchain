# Assignment 3: LangChain v1 and LangGraph Finding Assistant

## BonBon FAQ

The [BonBon FAQ](data/BonBon%20FAQ.pdf) is the source document for this assignment. The assistant retrieves passages from the FAQ and cites their page numbers so readers can verify its answers. See the [source document notes](data/README.md) for the PDF’s origin and configuration.

## Assignment purpose

The assignment is to build a document-grounded Finding Assistant using LangChain v1 and LangGraph. It demonstrates retrieval-augmented generation (RAG), tool calling, short-term conversation memory, structured output, and a workflow that checks whether the retrieved passages support the answer and any finding.

## Our implementation

- **Document retrieval.** We split the FAQ into overlapping chunks, preserve their page numbers, and store their embeddings in a local Chroma index.
- **LangChain agent.** We use `create_agent` with a `search_document` tool. An in-memory checkpointer uses `thread_id` to give same-thread follow-ups access to prior messages and keep separate threads isolated.
- **LangGraph workflow.** We use a `StateGraph` to classify requests and retrieve passages for FAQ questions. The graph generates a cited answer, extracts a Pydantic finding when the evidence supports one, checks the answer and finding against the passages, and returns a JSON report. The report states when there is insufficient evidence and drops unsupported findings.

## Workflow

```text
START -> classify -> [retrieve when FAQ-related] -> generate
                                             -> extract_finding
                                             -> validate_grounding
                                             -> assemble_report -> END
```

`InMemorySaver` stores checkpoints by `thread_id`. A follow-up in the same process and thread sees prior messages; a new thread does not. For production persistence, replace it with a durable LangGraph checkpointer.

## Setup

Use Python 3.11–3.13. Python 3.14 is excluded because some vector-store dependencies may not yet publish compatible wheels.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp .env.example .env
```

Set either OpenAI, Azure OpenAI, or OpenAI-compatible credentials in `.env`. Keep the real file out of Git.

## Index the FAQ

```bash
finding-assistant index
```

Indexing uses `PyPDFLoader`, preserves one-based `page_number` metadata, splits text with configurable size and overlap, embeds chunks, and persists them to `.chroma/`.

Use `finding-assistant index --reset` to replace an existing collection after the PDF or chunk settings change.

## Run the LangChain agent

```bash
finding-assistant agent \
  "What does the FAQ say about refunds?" \
  --thread-id customer-1
```

The JSON output includes `search_document_calls`, which demonstrates tool use. The agent is instructed to search before each FAQ answer and cite pages.

Demonstrate the agent's same-thread memory and new-thread isolation in one process:

```bash
finding-assistant agent \
  "What does the FAQ say about refunds?" \
  --follow-up "What steps should I take?" \
  --thread-id customer-1
```

## Run the LangGraph verification workflow

```bash
finding-assistant graph \
  "What does the FAQ say about refunds?" \
  --thread-id graph-demo \
  --output outputs/sample_result.json
```

The command prints the routing decision, whether document search ran, and the report JSON. The report contains:

- `answer` with page citations;
- `finding` with `title`, `severity`, `evidence`, and `recommendation`, or `null`;
- `validation` for answer/finding groundedness;
- retrieved page numbers and a search-call flag.

If retrieval or validation lacks evidence, the workflow removes unsupported findings and explicitly reports insufficient evidence.

## Demonstrate memory and routing

```bash
finding-assistant demo
```

This makes three calls in one process: a supported FAQ question, a follow-up in the same thread, and the same follow-up words in a different thread. Compare `same_thread_follow_up` with `different_thread_same_words` in the output.

For a separate insufficient-evidence capture:

```bash
finding-assistant graph \
  "What is BonBon's policy for a topic absent from the FAQ?" \
  --thread-id unsupported
```

## Tests and lint

```bash
python -m pytest
python -m ruff check .
```

The tests use deterministic in-memory fixtures and no API credentials. They cover page rendering, provider configuration, conditional routing, retrieval, findings, groundedness, insufficient evidence, same-thread memory, and different-thread isolation.

If the host Python is outside the supported range, run the checks in Docker:

```bash
docker build -t finding-assistant .
docker run --rm --entrypoint python finding-assistant -m finding_assistant --help
```

## LangSmith (optional)

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` only when tracing is allowed. Traces can contain questions and retrieved FAQ text, so confirm the document is safe to send before enabling it.

## Submission evidence

After indexing the supplied FAQ:

1. Capture indexing output and a known question retrieving the correct page.
2. Capture the agent JSON showing at least one `search_document` call.
3. Save a real supported report to `outputs/sample_result.json` (replacing the clearly marked fixture result).
4. Capture an unsupported question returning insufficient evidence.
5. Run `finding-assistant demo` and capture same-thread versus new-thread behavior.
6. Optionally capture the LangSmith trace and an exported graph image.

Never commit `.env`, `.chroma`, API keys, or confidential trace exports.

## Project structure

```text
src/finding_assistant/agent.py       LangChain v1 tool-calling agent
src/finding_assistant/workflow.py    typed LangGraph workflow
src/finding_assistant/indexing.py    PDF loading, splitting, and Chroma indexing
src/finding_assistant/retrieval.py   retriever and search_document tool
src/finding_assistant/models.py      OpenAI/Azure model factories
src/finding_assistant/schemas.py     Pydantic finding and report schemas
tests/                               credential-free deterministic tests
outputs/                             sample report and future evidence
```
