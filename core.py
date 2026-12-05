import os
import time

import torch
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool, QueryEngineTool
from google.genai import types as genai_types
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.llms.groq import Groq as GroqLLM
from llama_index.llms.openai_like import OpenAILike

from tools import calculate
import uuid

from llm.budget import Budget, BudgetExceeded, estimate_tokens
from llm.capture import track
from llm.ledger import record, tokens_today
from llm.providers import (
    LLM_CONTEXT_WINDOW,
    configured_providers,
    failover_order,
    provider_list,
    run_failover,
)
from llm.cover_retriever import CoverAwareRetriever
from llm.retrieval import find_cover_node
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters

COMPANY_FILES = {
    "BHP": "260818_bhpannualreport2026.pdf",
    "CBA": "CBA-2026-Annual-Report.pdf",
    "Telstra": "telstra-financial-results-and-annual-report-for-the-year-ended-30-jun-2026.pdf",
    "Woolworths": "woolworths-2026-annual-report.pdf",
}

load_dotenv()
MAX_TOKENS_PER_QUESTION = int(os.getenv("MAX_TOKENS_PER_QUESTION", "30000"))
DAILY_TOKEN_LIMIT = int(os.getenv("DAILY_TOKEN_LIMIT", "0"))  # 0 = disabled
MODELS = {
    "Groq": "openai/gpt-oss-120b",
    "Gemini": "gemini-3.6-flash",
    "HuggingFace": os.getenv("HF_MODEL", "openai/gpt-oss-120b"),
}
HF_API_BASE = "https://router.huggingface.co/v1"
# GoogleGenAI fetches model metadata over the network in __init__ unless both
# context_window and max_tokens are given; this caps Gemini's output tokens.
GEMINI_MAX_OUTPUT_TOKENS = 8192
LLM_TIMEOUT_S = 45
COMPANY_TOP_K = 5  # per-page chunks are short; 3 missed BHP's copper capex (rank 4)
_index = None
_covers = {}


def get_index():
    global _index
    if _index is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5", device=device)
        ctx = StorageContext.from_defaults(persist_dir="storage")
        _index = load_index_from_storage(ctx, embed_model=embed_model)
    return _index


def get_llm(provider: str):
    if provider == "Groq":
        # OpenAI-client semantics: timeout in seconds, max_retries = retries only.
        return GroqLLM(
            model=MODELS["Groq"],
            api_key=os.getenv("GROQ_API_KEY"),
            timeout=float(LLM_TIMEOUT_S),
            max_retries=1,
            # explicit: llama-index's 3,900 default splits retrieval over refine calls
            context_window=LLM_CONTEXT_WINDOW,
        )
    if provider == "HuggingFace":
        # HF Inference Providers router: OpenAI-compatible chat completions.
        return OpenAILike(
            model=MODELS["HuggingFace"],
            api_base=HF_API_BASE,
            api_key=os.getenv("HF_TOKEN"),
            is_chat_model=True,
            is_function_calling_model=True,
            # explicit: llama-index's 3,900 default splits retrieval over refine calls
            context_window=LLM_CONTEXT_WINDOW,
            timeout=float(LLM_TIMEOUT_S),
            max_retries=1,
        )
    # google-genai HttpOptions.timeout is in milliseconds; llama-index's Gemini
    # max_retries is total attempts (tenacity stop_after_attempt), so 2 = 1 retry.
    return GoogleGenAI(
        model=MODELS["Gemini"],
        api_key=os.getenv("GEMINI_API_KEY"),
        http_options=genai_types.HttpOptions(timeout=LLM_TIMEOUT_S * 1000),
        max_retries=2,
        # explicit window (no 3,900/metadata fallback); with max_tokens, no init network call
        context_window=LLM_CONTEXT_WINDOW,
        max_tokens=GEMINI_MAX_OUTPUT_TOKENS,
    )



def cover_node(file_name):
    """Cached page-1 chunk of a report (None if the index has no page labels)."""
    if file_name not in _covers:
        _covers[file_name] = find_cover_node(get_index().docstore.docs.values(), file_name)
    return _covers[file_name]


def company_retriever(index, file_name, top_k=COMPANY_TOP_K):
    filters = MetadataFilters(filters=[MetadataFilter(key="file_name", value=file_name)])
    base = index.as_retriever(similarity_top_k=top_k, filters=filters)
    return CoverAwareRetriever(base, cover_node(file_name))


def build_agent(provider: str):
    llm = get_llm(provider)
    index = get_index()
    query_engine = index.as_query_engine(llm=llm, similarity_top_k=5)
    doc_tool = QueryEngineTool.from_defaults(
        query_engine=query_engine,
        name="document_search",
        description="Searches all four annual reports (BHP, CBA, Telstra, Woolworths) at once.",
    )

    def company_search(company: str, question: str) -> str:
        """Search ONE company's annual report only. company must be exactly one of:
        BHP, CBA, Telstra, Woolworths. Use this for comparisons, once per company."""
        key = next((k for k in COMPANY_FILES if k.lower() == company.strip().lower()), None)
        if key is None:
            return "Unknown company. Choose from: " + ", ".join(COMPANY_FILES)
        retriever = company_retriever(index, COMPANY_FILES[key])
        engine = RetrieverQueryEngine.from_args(retriever=retriever, llm=llm)
        return str(engine.query(question))

    company_tool = FunctionTool.from_defaults(fn=company_search, name="company_search")
    calc_tool = FunctionTool.from_defaults(fn=calculate, name="calculator")
    return FunctionAgent(
        tools=[doc_tool, company_tool, calc_tool],
        llm=llm,
        system_prompt=(
            "You are a financial analyst assistant. Use document_search for general "
            "questions about the reports. For questions that compare or involve several "
            "companies, call company_search once per company. Use calculator for any "
            "arithmetic on retrieved numbers. Never do math in your head. Say which "
            "company each figure is from. "
            "Format answers in clear Markdown. Lead with the direct answer in one "
            "sentence. Only add bullets for extra detail that is not already in that "
            "sentence. Use short bullet points or a small table for comparisons. Always state the "
            "units and the company for each figure. If the reports do not contain the "
            "answer, say so plainly. No preamble."
        ),
    )


async def run_agent(agent, question: str, counter=None, budget=None):
    calls = []
    run = agent.run(question)
    try:
        async for event in run.stream_events():
            if hasattr(event, "tool_name"):
                entry = {"name": event.tool_name, "args": str(getattr(event, "tool_kwargs", ""))}
                if entry not in calls:
                    calls.append(entry)
            if counter is not None and budget is not None:
                budget.used = counter["prompt"] + counter["completion"]
                budget.check()
        response = await run
    except BudgetExceeded:
        try:
            result = run.cancel_run()
            if hasattr(result, "__await__"):
                await result
        except Exception:
            pass
        raise
    return str(response), calls


PAGE_KEYS = ("page_label", "page_number", "page", "source")


def _page_of(metadata: dict):
    """Page number from node metadata, if the ingest stored one (else None).

    The current index only stores file_name, so this is None until the
    reports are re-ingested with a page-aware reader.
    """
    for key in PAGE_KEYS:
        value = metadata.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def get_sources(question: str, k: int = 3):
    nodes = get_index().as_retriever(similarity_top_k=k).retrieve(question)
    return [
        {
            "file": n.metadata.get("file_name", "unknown"),
            "score": float(n.score or 0.0),
            "text": n.text[:400] + "...",
            "page": _page_of(n.metadata),
        }
        for n in nodes
    ]


async def answer(question: str, preferred: str = "Groq") -> dict:
    if DAILY_TOKEN_LIMIT > 0 and tokens_today() >= DAILY_TOKEN_LIMIT:
        raise BudgetExceeded("Daily demo token limit reached. Please try again tomorrow.")
    # PROVIDERS sets the failover order; the caller's preferred provider goes first.
    order = failover_order(preferred, provider_list())
    run_id = uuid.uuid4().hex[:8]

    async def attempt(provider):
        budget = Budget(MAX_TOKENS_PER_QUESTION, name=f"question {run_id}")
        with track() as counter:
            try:
                started = time.perf_counter()
                agent = build_agent(provider)
                text, calls = await run_agent(agent, question, counter, budget)
                latency_s = round(time.perf_counter() - started, 2)
            except BudgetExceeded as e:
                print(f"[copilot] {run_id} {provider} budget exceeded: {e}", flush=True)
                record("copilot", provider, MODELS[provider],
                       counter["prompt"], counter["completion"], run_id=run_id)
                raise
            prompt_t = counter["prompt"]
            completion_t = counter["completion"]
            if prompt_t + completion_t == 0:
                # Counter saw nothing: fall back to a rough estimate.
                prompt_t = estimate_tokens(question)
                completion_t = estimate_tokens(text)
            record("copilot", provider, MODELS[provider], prompt_t,
                   completion_t, run_id=run_id)
            return {
                "answer": text,
                "provider": provider,
                "fallback_used": provider != order[0],
                "tool_calls": calls,
                "sources": get_sources(question),
                "usage": {
                    "prompt_tokens": prompt_t,
                    "completion_tokens": completion_t,
                    "total_tokens": prompt_t + completion_t,
                },
                "latency_s": latency_s,
            }

    return await run_failover(order, attempt, run_id=run_id, fatal=(BudgetExceeded,))


def available_providers():
    """Providers from PROVIDERS that have an API key (for /health and the UI)."""
    return configured_providers()