import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import core
from llm.budget import BudgetExceeded

DOCUMENTS_PATH = Path("storage") / "documents.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    core.get_index()  # load the index once at startup
    yield


app = FastAPI(
    title="Annual Report Copilot API",
    description="Agentic RAG over BHP, CBA, Telstra and Woolworths 2026 annual reports.",
    version="0.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str
    provider: Literal["Groq", "Gemini", "HuggingFace"] = "Groq"


class ToolCall(BaseModel):
    name: str
    args: str


class Source(BaseModel):
    file: str
    score: float
    text: str
    page: Optional[str] = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class QueryResponse(BaseModel):
    answer: str
    provider: str
    fallback_used: bool
    tool_calls: list[ToolCall]
    sources: list[Source]
    usage: Optional[Usage] = None
    latency_s: Optional[float] = None


@app.get("/health")
def health():
    return {"status": "ok", "providers": core.available_providers()}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty")
    try:
        return await core.answer(req.question, req.provider)
    except BudgetExceeded as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/usage")
def usage():
    from llm.ledger import summarize
    return summarize()


@app.get("/usage/today")
def usage_today():
    from llm.ledger import tokens_today
    return {"used": tokens_today(), "limit": core.DAILY_TOKEN_LIMIT}


@app.get("/documents")
def documents():
    if not DOCUMENTS_PATH.exists():
        return []
    return json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
