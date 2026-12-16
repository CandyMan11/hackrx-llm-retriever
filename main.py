import asyncio
import gc
import os
import tempfile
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
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel

from graph.extract import completer_from_llm
from graph.retrieve import question_needs_graph
from ingestion.chunking import chunk_pages, document_id_from_bytes
from workflows.policy_qa import PolicyDeps, answer_questions, load_policy_graph
from workflows.state import ABSTAIN_ANSWER

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
HACKATHON_API_KEY = os.getenv("HACKATHON_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Render free tier is 512MB RAM — cap chunks to avoid OOM during FAISS build.
MAX_CHUNKS_TO_PROCESS = int(os.getenv("MAX_CHUNKS_TO_PROCESS", "800"))
STATIC_DIR = Path(__file__).resolve().parent / "static"


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required. Set it in Render env or .env")
    print("Loading Groq LLM...")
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
1. You MUST answer using ONLY the provided CONTEXT. Do not use external knowledge.
2. If the context states the fact, answer with it. A waiting period may be written as an exclusion that lasts until a stated duration expires. Report that duration when it answers the question.
3. If the context does not state the fact, you MUST respond with "{ABSTAIN_ANSWER}".
4. Your response must be a direct and concise answer.
**CONTEXT:**
{{context}}
**QUESTION:**
{{question}}
**Final Answer:**
"""
qa_prompt = ChatPromptTemplate.from_template(qa_prompt_template)


def run_policy_qa(document_url: str, questions: List[str]) -> List[str]:
    response = requests.get(document_url, timeout=60)
    response.raise_for_status()
    pdf_bytes = response.content

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_bytes)
        tmp_file_path = tmp_file.name

    try:
        loader = PyMuPDFLoader(tmp_file_path)
        documents = loader.load()
        pages = [_page_text(index, doc) for index, doc in enumerate(documents)]
        records = chunk_pages(
            pages,
            document_id=document_id_from_bytes(pdf_bytes),
            source=document_url,
        )

        if len(records) > MAX_CHUNKS_TO_PROCESS:
            print(
                f"Warning: Document is very large ({len(records)} chunks). "
                f"Capping to the first {MAX_CHUNKS_TO_PROCESS} chunks."
            )
            records = records[:MAX_CHUNKS_TO_PROCESS]

        docs = [
            Document(
                page_content=record.text,
                metadata={
                    "chunk_id": record.chunk_id,
                    "page_number": record.page_number,
                    "source": record.source,
                    "document_id": record.document_id,
                },
            )
            for record in records
        ]
        print(f"Indexed {len(records)} chunks. Building the vector index.")
        embedder = get_embeddings()
        vectorstore = FAISS.from_documents(docs, embedder)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

        if any(question_needs_graph(question) for question in questions):
            graph_records = _records_for_graph(records, retriever, questions)
            print(
                f"Building the document graph from {len(graph_records)} retrieved chunk(s) "
                f"of {len(records)}."
            )
            policy_graph, _graph_errors = load_policy_graph(
                graph_records,
                completer_from_llm(get_llm()),
                concurrency=2,
            )
        else:
            print("Answering from the vector index. These questions do not need the graph.")
            policy_graph = None
        answer_chain = qa_prompt | get_llm() | StrOutputParser()

        def vector_search(question: str):
            found = retriever.invoke(question)[:5]
            passages = []
            for index, doc in enumerate(found):
                metadata = doc.metadata or {}
                passages.append(
                    {
                        "chunk_id": str(metadata.get("chunk_id") or f"vector:{index}"),
                        "text": doc.page_content,
                        "page_number": _as_int(metadata.get("page_number"), 0),
                        "source": str(metadata.get("source") or document_url),
                        "origin": "vector",
                        "has_relation": False,
                    }
                )
            return passages

        def answer_question(question: str, context: str) -> str:
            return answer_chain.invoke({"context": context, "question": question})

        # Sequential inference uses less peak RAM than batch() on small Render instances.
        # The policy graph is built once above and reused for every question.
        print(f"Answering {len(questions)} question(s).")
        answers = answer_questions(
            questions,
            PolicyDeps(
                graph=policy_graph,
                vector_search=vector_search,
                answer_question=answer_question,
            ),
        )
        del vectorstore
        del policy_graph
        gc.collect()
        return answers
    finally:
        os.unlink(tmp_file_path)


def _records_for_graph(records, retriever, questions: List[str]):
    """Keep one graph for the request, limited to chunks the questions already retrieved."""
    by_id = {record.chunk_id: record for record in records}
    selected = []
    seen: set[str] = set()
    for question in questions:
        for doc in retriever.invoke(question)[:5]:
            metadata = doc.metadata or {}
            chunk_id = str(metadata.get("chunk_id") or "")
            record = by_id.get(chunk_id)
            if record is None or chunk_id in seen:
                continue
            seen.add(chunk_id)
            selected.append(record)
    if selected:
        return selected
    return records[:6]


def _page_text(index: int, doc) -> tuple[int, str]:
    metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
    try:
        page_index = int(metadata.get("page", index))
    except (TypeError, ValueError):
        page_index = index
    return page_index, doc.page_content or ""


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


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
    return {
        "status": "ok",
        "models_loaded": get_embeddings.cache_info().currsize > 0,
        "max_chunks": MAX_CHUNKS_TO_PROCESS,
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
