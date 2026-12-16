from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from graph.extract import CompleteFn
from graph.retrieve import question_needs_graph
from ingestion.chunking import ChunkRecord, chunk_pages, document_id_from_bytes
from workflows.document_cache import CachedDocument, ensure_policy_graph, get_document_cache
from workflows.policy_qa import PolicyDeps, answer_questions
from workflows.state import Passage


def load_or_index_document(
    document_url: str,
    pdf_bytes: bytes | None,
    *,
    max_chunks: int,
    embed_documents: Callable[[list[Document]], FAISS],
) -> CachedDocument:
    """Return a cached entry, downloading and indexing only on the first sight of this PDF."""
    cache = get_document_cache()
    document_id: str | None = cache.document_id_for_url(document_url)
    if document_id is None and pdf_bytes is not None:
        document_id = document_id_from_bytes(pdf_bytes)
        cache.remember_url(document_url, document_id)

    entry = cache.get(document_id) if document_id else None
    if entry is not None:
        print(
            f"Reusing cached index for document {entry.document_id} ({len(entry.records)} chunks).",
            flush=True,
        )
        return entry

    if pdf_bytes is None:
        raise ValueError("pdf_bytes are required when the document is not cached")

    document_id = document_id_from_bytes(pdf_bytes)
    cache.remember_url(document_url, document_id)
    records = _chunk_pdf_bytes(pdf_bytes, document_url, document_id, max_chunks)
    docs = [_document_from_record(record) for record in records]
    print(f"Indexed {len(records)} chunks. Building the vector index.", flush=True)
    vectorstore = embed_documents(docs)
    entry = CachedDocument(
        document_id=document_id,
        source=document_url,
        records=records,
        vectorstore=vectorstore,
    )
    cache.put(entry)
    return entry


def ensure_graph_for_questions(
    entry: CachedDocument,
    questions: Sequence[str],
    extract_complete: CompleteFn,
    *,
    extraction_concurrency: int = 2,
    embed_texts=None,
) -> None:
    if not any(question_needs_graph(question) for question in questions):
        print(
            "Answering from the vector index. These questions do not need the graph.",
            flush=True,
        )
        return
    if entry.extraction_attempted:
        print("Reusing cached graph facts for this document.", flush=True)
        return
    print(
        f"Building the document graph from all {len(entry.records)} chunk(s).",
        flush=True,
    )
    ensure_policy_graph(
        entry,
        extract_complete,
        concurrency=extraction_concurrency,
        embed_texts=embed_texts,
    )


def vector_search_from_entry(entry: CachedDocument, document_url: str) -> Callable[[str], list[Passage]]:
    retriever = entry.vectorstore.as_retriever(search_kwargs={"k": 5})

    def vector_search(question: str) -> list[Passage]:
        found = retriever.invoke(question)[:5]
        passages: list[Passage] = []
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
                    "relations": (),
                    "hop": 99,
                }
            )
        return passages

    return vector_search


def answer_from_session(
    entry: CachedDocument,
    questions: list[str],
    document_url: str,
    answer_question: Callable[[str, str], str],
) -> list[str]:
    return answer_questions(
        questions,
        PolicyDeps(
            graph=entry.graph,
            vector_search=vector_search_from_entry(entry, document_url),
            answer_question=answer_question,
        ),
    )


def _chunk_pdf_bytes(
    pdf_bytes: bytes,
    document_url: str,
    document_id: str,
    max_chunks: int,
) -> list[ChunkRecord]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_bytes)
        tmp_path = tmp_file.name
    try:
        loader = PyMuPDFLoader(tmp_path)
        documents = loader.load()
        pages = [_page_text(index, doc) for index, doc in enumerate(documents)]
        records = chunk_pages(
            pages,
            document_id=document_id,
            source=document_url,
        )
        if len(records) > max_chunks:
            print(
                f"Warning: Document is very large ({len(records)} chunks). "
                f"Capping to the first {max_chunks} chunks.",
                flush=True,
            )
            records = records[:max_chunks]
        return records
    finally:
        os.unlink(tmp_path)


def _document_from_record(record: ChunkRecord) -> Document:
    return Document(
        page_content=record.text,
        metadata={
            "chunk_id": record.chunk_id,
            "page_number": record.page_number,
            "source": record.source,
            "document_id": record.document_id,
        },
    )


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