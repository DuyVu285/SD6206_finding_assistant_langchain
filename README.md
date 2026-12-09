# Assignment 3: LangChain v1 and LangGraph Finding Assistant

## BonBon FAQ

The [BonBon FAQ](data/BonBon%20FAQ.pdf) is the source document for this assignment. The assistant retrieves passages from the FAQ and cites their page numbers so readers can verify its answers. See the [source document notes](data/README.md) for the PDF’s origin and configuration.

## Assignment purpose

The assignment is to build a document-grounded Finding Assistant using LangChain v1 and LangGraph. It demonstrates retrieval-augmented generation (RAG), tool calling, short-term conversation memory, structured output, and a workflow that checks whether the retrieved passages support the answer and any finding.

## Our implementation

- **Document retrieval.** We split the FAQ into overlapping chunks, preserve their page numbers, and store their embeddings in a local Chroma index.
- **LangChain agent.** We use `create_agent` with a `search_document` tool. An in-memory checkpointer uses `thread_id` to give same-thread follow-ups access to prior messages and keep separate threads isolated.
- **LangGraph workflow.** We use a `StateGraph` to classify requests and retrieve passages for FAQ questions. The graph generates a cited answer, extracts a Pydantic finding when the evidence supports one, checks the answer and finding against the passages, and returns a JSON report. The report states when there is insufficient evidence and drops unsupported findings.

## LangGraph workflow

```mermaid
flowchart TD
    Start([START]) --> Classify[classify]
    Classify -->|FAQ question| Retrieve[retrieve]
    Classify -->|Out of scope| Generate[generate]
    Retrieve --> Generate
    Generate --> Extract[extract_finding]
    Extract --> Validate[validate_grounding]
    Validate --> Report[assemble_report]
    Report --> End([END])
```

`InMemorySaver` stores checkpoints by `thread_id`. A follow-up in the same process and thread sees prior messages; a new thread does not. For production persistence, replace it with a durable LangGraph checkpointer.

## Setup

Use Python 3.11–3.13 for a local installation. The [Dockerfile](Dockerfile) uses Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
test -f .env || cp .env.example .env
```

Configure one provider in `.env` using [`.env.example`](.env.example) as a reference.

- For **OpenAI**, set `MODEL_PROVIDER=openai` and `OPENAI_API_KEY`. Keep `OPENAI_BASE_URL` commented out to use the standard OpenAI endpoint.
- For **Azure OpenAI**, set `MODEL_PROVIDER=azure_openai` and fill in the `AZURE_OPENAI_*` settings, including both deployment names.
- For an **OpenAI-compatible endpoint**, set `MODEL_PROVIDER=openai_compatible`, `OPENAI_API_KEY`, and the provider's actual `OPENAI_BASE_URL`.

Keep `.env` and the local Chroma index out of Git.

### Docker setup

The screenshots use Docker. Copy and configure `.env` as described above, then build the image and create a shell function for running the CLI with a persistent Chroma volume.

```bash
docker build -t finding-assistant .

faq_docker() {
  docker run --rm --env-file .env \
    -v finding-assistant-chroma:/app/.chroma \
    finding-assistant "$@"
}
```

Use `faq_docker` in place of `finding-assistant` in the demo commands below. The Docker setup uses the default `CHROMA_PATH=.chroma`.

## Index the FAQ

```bash
finding-assistant index
```

Indexing uses `pypdf` to extract text and preserve one-based `page_number` metadata. It splits the text with configurable `CHUNK_SIZE` and `CHUNK_OVERLAP`, embeds the chunks, and persists them to `.chroma/`.

Use `finding-assistant index --reset` to replace an existing collection after the PDF or chunk settings change.

## Assignment 1 — Finding Assistant

Run the agent with a question about the FAQ's malware procedure. The CLI asks the same follow-up in the original thread and a fresh thread in one process.

```bash
finding-assistant agent \
  "What does the BonBon FAQ recommend if my computer is infected with malware?" \
  --follow-up "What should I do first?" \
  --thread-id evidence-agent
```

The `agent` command demonstrates retrieval, cited answers, `search_document` tool use, and short-term memory. The `graph` command below generates the structured finding. `search_document_calls` counts tool calls across the thread, so an unchanged count of `1` on the follow-up indicates that no additional tool call occurred in that turn.

## Assignment 2 — LangGraph verification

Run the graph on the FAQ scenario used in the saved finding report.

```bash
finding-assistant graph \
  "A malware-infected computer is still online and has a USB drive attached. What risk does the FAQ identify, and what immediate action does it recommend?" \
  --thread-id graph-demo
```

The report includes the cited answer, retrieved pages, search status, and a Pydantic finding with `title`, `severity`, `evidence`, and `recommendation` when applicable. The validation step checks the answer and finding against the retrieved passages. With the local Python installation, add `--output outputs/report.json` to save a separate report.

Run an unrelated question to exercise the conditional branch that skips retrieval.

```bash
finding-assistant graph "What is the capital of Japan?" \
  --thread-id evidence-out-of-scope
```

## Demo evidence

### Assignment 1 — Indexing, tool use, and memory

The indexing run embedded **43 chunks from the 14-page BonBon FAQ** and stored them in Chroma. The FAQ's malware procedure starts by isolating the infected computer. One indexed chunk contains this passage. [BonBon FAQ, page 10](data/BonBon%20FAQ.pdf#page=10)

> Disconnect any external storage devices, such as USB drives, to prevent further infection.

![Docker indexing output showing 43 FAQ chunks stored in Chroma](outputs/indexing_results.png)

The first agent turn cited page 10 and recorded one `search_document` call. When asked “What should I do first?” in the same thread, it identified isolation as the first step. The fresh thread received the same words, offered several possible interpretations, and asked for more context. [Full agent JSON](outputs/agent-demo.json)

![Agent output comparing the first turn, same-thread follow-up, and fresh thread](outputs/assignment1_FAQ_Answer.png)

### Assignment 2 — Structured finding, validation, and routing

The malware scenario took the `retrieve` route, ran document search, and produced a finding titled **Risk of Malware Spread via USB Drives**. The report cites page 10 for the risk and recommends disconnecting the infected computer from the internet and removing attached storage. The model-based validator marked the answer and finding supported. The reported `high` severity is the model's assessment. [Live structured finding and validation JSON](outputs/faq-graph-demo.json)

The capital-of-Japan question took the `no_retrieval` route, returned `search_called: false` and `finding: null`, and asked the user to submit a FAQ question. This capture demonstrates the out-of-scope branch. The validator's `supported: true` in this branch means the response made no FAQ claim. [Full out-of-scope terminal output](outputs/out-of-scope-demo.txt)

![LangGraph response showing no retrieval and a null finding for an unrelated question](outputs/Assignment2_invalid_answer.png)

The [illustrative test fixture](outputs/sample_result.json) is retained for reference. The live structured finding above is the submission sample.

## Tests and lint

```bash
python -m pytest
python -m ruff check .
```

The tests run without API credentials. They check page metadata against the supplied FAQ and use deterministic fixtures for routing, retrieval, findings, validation, and thread isolation.

If you're using the Docker image, check that the CLI starts with the command below.

```bash
docker run --rm finding-assistant --help
```

## LangSmith (optional)

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` only when tracing is allowed. Traces can contain questions and retrieved FAQ text, so confirm the document is safe to send before enabling it.

## Project structure

```text
src/finding_assistant/agent.py       LangChain v1 tool-calling agent
src/finding_assistant/workflow.py    typed LangGraph workflow
src/finding_assistant/indexing.py    PDF loading, splitting, and Chroma indexing
src/finding_assistant/retrieval.py   retriever and search_document tool
src/finding_assistant/models.py      OpenAI/Azure model factories
src/finding_assistant/schemas.py     Pydantic finding and report schemas
tests/                               credential-free deterministic tests
outputs/                             live demo transcripts, screenshots, and sample report
```
