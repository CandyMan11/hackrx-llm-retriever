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
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
LLM_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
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
    return ChatGroq(model=LLM_MODEL, temperature=0, groq_api_key=GROQ_API_KEY)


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

qa_prompt_template = """You are a specialized AI assistant for processing insurance claims. Your function is to answer questions about an insurance policy based ONLY on the context provided.
**Instructions:**
1. You MUST answer using ONLY the provided CONTEXT. Do not use external knowledge.
2. If the information is not in the CONTEXT, you MUST respond with "Information not found in the provided document."
3. Your response must be a direct and concise answer.
**CONTEXT:**
{context}
**QUESTION:**
{question}
**Final Answer:**
"""
qa_prompt = ChatPromptTemplate.from_template(qa_prompt_template)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def run_policy_qa(document_url: str, questions: List[str]) -> List[str]:
    response = requests.get(document_url, timeout=60)
    response.raise_for_status()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(response.content)
        tmp_file_path = tmp_file.name

    try:
        loader = PyMuPDFLoader(tmp_file_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)

        if len(chunks) > MAX_CHUNKS_TO_PROCESS:
            print(
                f"Warning: Document is very large ({len(chunks)} chunks). "
                f"Capping to the first {MAX_CHUNKS_TO_PROCESS} chunks."
            )
            chunks = chunks[:MAX_CHUNKS_TO_PROCESS]

        embedder = get_embeddings()
        vectorstore = FAISS.from_documents(chunks, embedder)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | qa_prompt
            | get_llm()
            | StrOutputParser()
        )

        # Sequential inference uses less peak RAM than batch() on small Render instances.
        answers = [rag_chain.invoke(q) for q in questions]
        del vectorstore
        gc.collect()
        return answers
    finally:
        os.unlink(tmp_file_path)


@router.post("/hackrx/run", response_model=HackathonResponse)
async def process_documents(
    request: HackathonRequest,
    authorized: bool = Depends(get_current_user),
):
    try:
        answers = run_policy_qa(request.documents, request.questions)
        return HackathonResponse(answers=answers)
    except Exception as e:
        print(f"An error occurred: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the document.",
        )


@router.post("/hackrx/ui-run", response_model=HackathonResponse)
async def process_documents_ui(request: HackathonRequest):
    """Browser UI endpoint — same-origin demo without Bearer token."""
    try:
        answers = run_policy_qa(request.documents, request.questions)
        return HackathonResponse(answers=answers)
    except Exception as e:
        print(f"An error occurred: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the document.",
        )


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
