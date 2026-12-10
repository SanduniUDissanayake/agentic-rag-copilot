# Annual Report Copilot

**Live demo:** [huggingface.co/spaces/LiuYi15/annual-report-copilot](https://huggingface.co/spaces/LiuYi15/annual-report-copilot). The demo has a daily token limit, so it may stop answering until the next day.

[![CI/CD](https://github.com/SanduniUDissanayake/agentic-rag-copilot/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/SanduniUDissanayake/agentic-rag-copilot/actions)

An AI agent that answers questions about real company annual reports. It searches the documents for facts and uses a calculator tool for arithmetic, so numbers are computed rather than guessed.

The knowledge base is four 2026 annual reports (BHP, Commonwealth Bank, Telstra and Woolworths), about 775 pages across mining, banking, telecommunications and retail.

## Screenshots

![Home screen with the knowledge base cards and example questions](docs/home.png)

![An answer with provider, response time and token chips, the agent steps and source passages](docs/answer.png)

![Knowledge base panel listing the four annual reports](docs/knowledge-base.png)

## How it works

```mermaid
flowchart TD
    visitor(["Visitor"]) --> ui

    subgraph front["User interface and API"]
        ui["Streamlit chat<br/>app.py"]
        api["FastAPI service<br/>api.py"]
        ui -->|"POST /query"| api
        ui -.->|"GET /documents, /usage/today"| api
    end

    api --> core

    subgraph agentic["Agent and retrieval"]
        core["Agent orchestration<br/>core.py"]
        docs["document_search<br/>all four reports"]
        comp["company_search<br/>one report, top 5 + cover page"]
        calc["Safe calculator<br/>tools.py"]
        core --> docs
        core --> comp
        core --> calc
    end

    subgraph models["LLM providers with failover"]
        hf["Hugging Face<br/>Inference Providers"]
        gem["Gemini"]
        groq["Groq"]
    end
    core -->|"order set by PROVIDERS"| models

    subgraph acct["Token accounting"]
        budget["Per-question budget<br/>llm/budget.py"]
        ledger["Usage ledger and daily total<br/>llm/ledger.py, llm/capture.py"]
    end
    core --> budget
    core --> ledger
    api -->|"GET /usage"| ledger

    subgraph kb["Report knowledge base"]
        pdfs["Annual report PDFs<br/>data/"]
        ingest["PDF ingestion<br/>ingest.py: one document per page"]
        index[("Persisted vector index<br/>storage/")]
        manifest["documents.json<br/>make_manifest.py"]
        pdfs --> ingest --> index
        pdfs --> manifest
    end
    docs --> index
    comp --> index
    core -->|"sources: separate retrieval"| index
    api -->|"GET /documents"| manifest

    subgraph evalg["Evaluation"]
        evalpy["RAGAS evaluation<br/>evaluate.py"]
    end
    evalpy --> index
```

Deployed as a single Docker image (start.sh runs the API and Streamlit), live on a Hugging Face Space.

1. **Ingestion:** each PDF is read page by page with PyMuPDF and stored as one document per page, with the file name, company and page number in its metadata. Pages are split into chunks and embedded locally with BAAI/bge-small-en-v1.5 (GPU when available). The index is stored on disk.
2. **Agent:** for each question the agent decides whether to search all reports, search one company's report, run a calculation, or a combination.
3. **Company search:** `company_search` returns the top 5 passages from one report and always adds that report's cover page (deduplicated). Company details such as the ABN often appear only on the cover, which rarely wins on similarity alone.
4. **Provider failover:** if a provider fails or is rate limited, the request moves to the next configured provider (see [Providers](#providers)).
5. **API:** a FastAPI service with typed request and response schemas and auto-generated docs at `/docs`:
   - `POST /query`: answer, provider used, tool calls, source passages (with page numbers), token usage and response time
   - `GET /health`: status and the providers configured on the server
   - `GET /documents`: the reports in the knowledge base (company, sector, page count, topics)
   - `GET /usage/today`: tokens used today and the daily limit
   - `GET /usage`: token totals by agent and model
6. **Frontend:** a Streamlit chat app that calls the API. Answers show the provider, response time and tokens used, plus the agent's steps and the source passages with page numbers. A Knowledge base panel lists the four reports with example questions. A recent-chats sidebar lets you switch between conversations; chats are kept only while the page is open.

## Providers

Three LLM providers are supported:

- **Groq** (openai/gpt-oss-120b)
- **Google Gemini**
- **Hugging Face Inference Providers** (OpenAI-compatible router; model set by `HF_MODEL`, default openai/gpt-oss-120b)

The failover order is set by the `PROVIDERS` environment variable (comma-separated, default `Groq,Gemini`). The provider chosen in the sidebar goes first, and providers without an API key are skipped. The public Space uses Hugging Face, then Gemini.

## Stack

Python, LlamaIndex, FastAPI, Streamlit, PyMuPDF, Hugging Face sentence embeddings, Groq (openai/gpt-oss-120b), Google Gemini, Hugging Face Inference Providers, Docker, RAGAS, pytest, ruff, GitHub Actions.

## Evaluation

Scored with RAGAS on a hand-written set of 4 questions with reference answers (`eval/testset.py`).

What `evaluate.py` runs: each question goes through a plain LlamaIndex query engine over the index (top 5 passages), not through the agent, so `company_search`, the cover-page rule and the calculator are not exercised. Groq (openai/gpt-oss-120b) writes the answers and is also the RAGAS judge for faithfulness, answer relevancy and context precision; the local bge-small embeddings are used for answer relevancy. As written, the script loads the embedding model on CUDA and overwrites `eval/results.md`.

| Metric | Result | Runs |
|---|---|---|
| Faithfulness | 1.00 | 3 completed runs |
| Answer relevancy | 0.92 | 1 completed run |
| Context precision | 0.75 to 1.00 | 2 completed runs |

These scores were measured on the earlier index, before the switch to one document per page. A re-run on the current index is planned.

These numbers come from a small sample and should be read as a smoke test, not a benchmark. RAGAS uses an LLM as judge, which makes many extra calls. Running it on free tiers exhausted the daily quotas of both Groq and Gemini, so several runs returned partial results. The table only reports metrics that completed. A larger test set and a paid tier or result caching are the next step.

## Engineering notes

- **PDF extraction failure:** the default reader returned raw PDF bytes instead of text, so the first answers were vague. I traced it with an extraction check script and switched to PyMuPDF, which fixed retrieval.
- **Tool use is verified:** the agent trace shows the document search followed by the calculator for percentage questions.
- **Safe calculator:** arithmetic is parsed with Python's `ast` module rather than `eval`, and unit tests check that code injection is rejected.
- **Secrets:** API keys, source PDFs and the built index are excluded from the repository.

## Known limitations

- Answers are independent: the agent has no memory of earlier questions, so follow-ups need to repeat the context.
- Company-detail questions such as the ABN are reliable because `company_search` always includes the report's cover page, not because similarity search finds the cover on its own.
- Comparison questions across all four companies use far more tokens (about 25,500 prompt tokens) than single-company questions (about 3,500 to 6,000), so the demo's daily limit covers fewer of them.
- The daily token counter is the ledger file `ledger/usage.jsonl` inside the container. The Space has no persistent storage configured, so a Space restart resets the counter (and the `/usage` totals).
- Figures come from retrieved report text and should be checked against the source report. Retrieval can return a nearby but wrong passage, which is why the UI shows the agent's steps and source passages.
- The "Sources" panel runs a separate retrieval for the same question, so it shows relevant context but not necessarily the exact passages the agent used.
- The evaluation set is small (4 questions), so the RAGAS results are a smoke test, not a benchmark.
- No authentication on the API; usage is bounded by the per-question and daily token limits.
- Research and demonstration only. Not financial advice.

## Run locally

1. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # macOS / Linux
   ```
2. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Put the reports in a `data/` folder. They are the companies' public 2026 annual reports, saved under these exact file names (the company search and the manifest look them up by name):
   - `260818_bhpannualreport2026.pdf`
   - `CBA-2026-Annual-Report.pdf`
   - `telstra-financial-results-and-annual-report-for-the-year-ended-30-jun-2026.pdf`
   - `woolworths-2026-annual-report.pdf`
4. Create a `.env` file with the API key for each provider you want to use (`GROQ_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`). Optional: `PROVIDERS`, `HF_MODEL`, `MAX_TOKENS_PER_QUESTION`, `DAILY_TOKEN_LIMIT`.
5. Build the index (one document per page, written to `storage/`):
   ```
   python ingest.py
   ```
6. Build the report list for the Knowledge base panel (`storage/documents.json`, read by `GET /documents`):
   ```
   python make_manifest.py
   ```
7. Start the API:
   ```
   uvicorn api:app --port 8001
   ```
8. In a second terminal, start the UI:
   ```
   streamlit run app.py
   ```
9. Run the tests and the linter:
   ```
   pip install pytest ruff
   pytest
   ruff check . --select E9,F63,F7,F82
   ```

## Run with Docker

The image runs both services: `start.sh` starts the API on port 8001 inside the container, waits for `/health`, then starts Streamlit on port 7860. The index is not built in the image: the prebuilt `storage/` folder (including `documents.json`) is copied in, so run steps 5 and 6 above first. The embedding model is downloaded at build time.

```
docker build -t annual-report-copilot .
docker run -p 7860:7860 \
  -e HF_TOKEN=... -e GEMINI_API_KEY=... \
  -e PROVIDERS=HuggingFace,Gemini \
  annual-report-copilot
```

(The line breaks use bash syntax; in PowerShell use a backtick instead of `\`.)

Open http://localhost:7860. Pass the key for each provider listed in `PROVIDERS` (`GROQ_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`); `.env` is not copied into the image. Add `-p 8001:8001` to reach the API directly.

## CI

Every push runs ruff and the pytest suite through GitHub Actions.

## Token accounting and budgets

Every LLM call made through the copilot is recorded in a local ledger, and each question runs under a token budget.

- **Ledger (`llm/ledger.py`, `llm/capture.py`):** one JSON line per question with the provider, model, prompt tokens and completion tokens. Usage is read from LlamaIndex instrumentation events and the provider's own usage fields (OpenAI-style, Groq and Gemini, including Gemini thinking tokens). A rough length-based estimate is used only if a provider reports nothing. Totals by model are available at `GET /usage`.
- **Budget (`llm/budget.py`):** each question has a token cap (`MAX_TOKENS_PER_QUESTION`, default 30,000). If the cap is passed, the agent run is cancelled and the API returns HTTP 429. A budget error does not fall back to the other provider.
- **Daily limit:** `DAILY_TOKEN_LIMIT` (0 = off) caps the total for the current UTC day. Once the ledger reaches it, new questions get HTTP 429 before any LLM call. The UI shows progress from `GET /usage/today`.
- **Measured (Hugging Face provider, current index):** single-company questions use about 3,500 to 6,000 prompt tokens and 250 to 600 completion tokens. One four-company comparison used about 25,500 prompt tokens.
- **Limit:** the cap is checked between agent steps, so it is a soft cap. With the cap set to 1,000, one question still used about 3,800 tokens before it was stopped. It protects against runaway tool loops, not against a single large call. A tighter version would estimate each call's size before sending it.
- **Tested:** unit tests cover the ledger and budget logic and run in CI. Live counting and cancellation were checked by hand against Groq, and token counting was also confirmed on the live Hugging Face Space (usage bar and ledger). Gemini token counting is still only lightly tested.

## Roadmap

1. Docker image publish to GitHub Container Registry
2. A self-hosted AWS EC2 instance
3. Larger evaluation set, cross-company retrieval and reranking

License: MIT
