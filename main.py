import asyncio
import os
import traceback
from functools import lru_cache
from pathlib import Path
from typing import List

import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Security, APIRouter
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel

from graph.extract import completer_from_llm
from workflows.document_cache import get_document_cache
from workflows.policy_session import (
    answer_from_session,
    ensure_graph_for_questions,
    load_or_index_document,
)
from workflows.state import ABSTAIN_ANSWER

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EXTRACT_LLM_MODEL = "llama-3.1-8b-instant"
HACKATHON_API_KEY = os.getenv("HACKATHON_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Render free tier is 512MB RAM — cap chunks to avoid OOM during FAISS build.
MAX_CHUNKS_TO_PROCESS = int(os.getenv("MAX_CHUNKS_TO_PROCESS", "800"))
STATIC_DIR = Path(__file__).resolve().parent / "static"


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required. Set it in Render env or .env")
    print("Loading Groq answer model...")
    # gpt-oss spends the token budget on hidden reasoning and leaves content empty
    # unless reasoning effort is set and max_tokens leaves room for the answer.
    return ChatGroq(
        model=LLM_MODEL,
        temperature=0,
        max_tokens=1024,
        reasoning_effort="low",
        timeout=40,
        max_retries=1,
        groq_api_key=GROQ_API_KEY,
    )


@lru_cache(maxsize=1)
def get_extract_llm() -> ChatGroq:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required. Set it in Render env or .env")
    print("Loading Groq extraction model...")
    return ChatGroq(
        model=EXTRACT_LLM_MODEL,
        temperature=0,
        max_tokens=1200,
        timeout=40,
        max_retries=1,
        groq_api_key=GROQ_API_KEY,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    print("Loading embedding model (lazy)...")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )

security_scheme = HTTPBearer()


def get_current_user(credentials: HTTPAuthorizationCredentials = Security(security_scheme)):
    if credentials.scheme != "Bearer" or credentials.credentials != HACKATHON_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return True


class HackathonRequest(BaseModel):
    documents: str
    questions: List[str]


class HackathonResponse(BaseModel):
    answers: List[str]


app = FastAPI(title="PolicyPilot — HackRx 6.0 RAG API")
router = APIRouter(prefix="/api/v1")

qa_prompt_template = f"""You are a specialized AI assistant for processing insurance claims. Your function is to answer questions about an insurance policy based ONLY on the context provided.
**Instructions:**
- Use only the CONTEXT. Do not use outside knowledge.
- If the CONTEXT has a RELATIONS block, name each linked clause, quote the durations or conditions from the passages, and then state which one applies.
- If the question compares two or more clauses, periods, limits, or conditions, show that comparison as a markdown table with a header row, then state the conclusion in a short paragraph.
- If there is no RELATIONS block, give a direct answer in the words of the passages.
- If the CONTEXT does not support an answer, respond with exactly: {ABSTAIN_ANSWER}
**CONTEXT:**
{{context}}
**QUESTION:**
{{question}}
"""
qa_prompt = ChatPromptTemplate.from_template(qa_prompt_template)


def run_policy_qa(document_url: str, questions: List[str]) -> List[str]:
    cache = get_document_cache()
    document_id = cache.document_id_for_url(document_url)
    cached_entry = cache.get(document_id) if document_id else None

    pdf_bytes: bytes | None = None
    if cached_entry is None:
        print("Downloading policy PDF...", flush=True)
        response = requests.get(document_url, timeout=60)
        response.raise_for_status()
        pdf_bytes = response.content
    else:
        print(f"Skipping download for cached document {cached_entry.document_id}.", flush=True)

    embedder = get_embeddings()

    def embed_documents(docs: list[Document]) -> FAISS:
        return FAISS.from_documents(docs, embedder)

    entry = load_or_index_document(
        document_url,
        pdf_bytes,
        max_chunks=MAX_CHUNKS_TO_PROCESS,
        embed_documents=embed_documents,
    )
    def embed_texts(texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return embedder.embed_documents(texts)

    ensure_graph_for_questions(
        entry,
        questions,
        completer_from_llm(get_extract_llm()),
        extraction_concurrency=2,
        embed_texts=embed_texts,
    )

    answer_chain = qa_prompt | get_llm() | StrOutputParser()

    def answer_question(question: str, context: str) -> str:
        return answer_chain.invoke({"context": context, "question": question})

    print(f"Answering {len(questions)} question(s).", flush=True)
    return answer_from_session(entry, questions, document_url, answer_question)


@router.post("/hackrx/run", response_model=HackathonResponse)
async def process_documents(
    request: HackathonRequest,
    authorized: bool = Depends(get_current_user),
):
    return await _answer_request(request)


@router.post("/hackrx/ui-run", response_model=HackathonResponse)
async def process_documents_ui(request: HackathonRequest):
    """Browser UI endpoint — same-origin demo without Bearer token."""
    return await _answer_request(request)


async def _answer_request(request: HackathonRequest) -> HackathonResponse:
    try:
        # The pipeline is synchronous. Running it off the event loop keeps /health reachable.
        answers = await asyncio.to_thread(run_policy_qa, request.documents, request.questions)
        return HackathonResponse(answers=answers)
    except Exception as exc:
        print(f"An error occurred: {exc}")
        traceback.print_exc()
        raise _public_http_error(exc)


def _public_http_error(exc: Exception) -> HTTPException:
    message = str(exc).lower()
    if "invalid api key" in message or "invalid_api_key" in message:
        detail = (
            "Groq rejected the API key. Put a key that starts with gsk_ in .env, "
            "then run: docker compose up -d --force-recreate"
        )
        status = 502
    elif "model_not_found" in message or "does not exist or you do not have access" in message:
        detail = "Groq does not serve the configured model. Use GROQ_MODEL=openai/gpt-oss-20b."
        status = 502
    elif "rate limit" in message or "rate_limit" in message:
        detail = "Groq rate limit reached while answering. Wait a few minutes and run the question again."
        status = 502
    else:
        detail = "An internal error occurred while processing the document."
        status = 500
    return HTTPException(status_code=status, detail=detail)


app.include_router(router)


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    # Lightweight probe — models load lazily on first /hackrx request, not on keep-alive pings.
    cached_docs = get_document_cache().cached_document_count()
    return {
        "status": "ok",
        "models_loaded": get_embeddings.cache_info().currsize > 0,
        "max_chunks": MAX_CHUNKS_TO_PROCESS,
        "cached_documents": cached_docs,
    }


@app.get("/")
def read_root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"message": "PolicyPilot API is running.", "ui": "Add static/index.html"}


@app.get("/api")
def api_info():
    return {
        "service": "PolicyPilot — HackRx 6.0 RAG",
        "endpoints": {
            "health": "GET /health",
            "run": "POST /api/v1/hackrx/run (Bearer auth)",
            "ui_run": "POST /api/v1/hackrx/ui-run",
            "ui": "GET /",
        },
    }


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
