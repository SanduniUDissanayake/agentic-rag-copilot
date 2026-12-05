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

```
Streamlit UI  ->  FastAPI service  ->  Agent (LlamaIndex)
                                          |-- document_search tool -> vector index, all four reports (top 5)
                                          |-- company_search tool  -> one report: top 5 + its cover page
                                          |-- calculator tool      -> safe arithmetic evaluator
                                          '-- LLM: Groq, Gemini or Hugging Face, with failover (see Providers)
```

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

Scored with RAGAS on a hand-written set of 4 questions with reference answers.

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
- Comparison questions across all four companies use far more tokens (about 25,000 in) than single-company questions (about 4,000 to 6,000), so the demo's daily limit covers fewer of them.
- Figures come from retrieved report text and should be checked against the source report. Retrieval can return a nearby but wrong passage, which is why the UI shows the agent's steps and source passages.
- The "Sources" panel runs a separate retrieval for the same question, so it shows relevant context but not necessarily the exact passages the agent used.
- The evaluation set is small (4 questions), so the RAGAS results are a smoke test, not a benchmark.
- No authentication on the API; usage is bounded by the per-question and daily token limits.
- Research and demonstration only. Not financial advice.

## Run locally

```
pip install -r requirements.txt
python ingest.py
uvicorn api:app --port 8001
streamlit run app.py
```

Create a `.env` file with the API keys for the providers you want to use (`GROQ_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`), optionally set `PROVIDERS`, and place the report PDFs in a `data/` folder.

## CI

Every push runs ruff and the pytest suite through GitHub Actions.

## Token accounting and budgets

Every LLM call made through the copilot is recorded in a local ledger, and each question runs under a token budget.

- **Ledger (`llm/ledger.py`, `llm/capture.py`):** one JSON line per question with the provider, model, prompt tokens and completion tokens. Usage is read from LlamaIndex instrumentation events and the provider's own usage fields (OpenAI-style, Groq and Gemini, including Gemini thinking tokens). A rough length-based estimate is used only if a provider reports nothing. Totals by model are available at `GET /usage`.
- **Budget (`llm/budget.py`):** each question has a token cap (`MAX_TOKENS_PER_QUESTION`, default 30,000). If the cap is passed, the agent run is cancelled and the API returns HTTP 429. A budget error does not fall back to the other provider.
- **Measured:** a typical question ("Telstra total income FY2026") used about 4,300 tokens across 3 LLM calls (about 3,970 prompt and 330 completion).
- **Limit:** the cap is checked between agent steps, so it is a soft cap. With the cap set to 1,000, one question still used about 3,800 tokens before it was stopped. It protects against runaway tool loops, not against a single large call. A tighter version would estimate each call's size before sending it.
- **Tested:** unit tests cover the ledger and budget logic and run in CI. The live counting and cancellation were checked by hand against Groq. Gemini was tested for connectivity only, not for token counting.

## Roadmap

1. Docker image publish to GitHub Container Registry
2. A self-hosted AWS EC2 instance
3. Larger evaluation set, cross-company retrieval and reranking
