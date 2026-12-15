from __future__ import annotations

import hashlib
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


@dataclass(frozen=True)
class ChunkRecord:
    """One retrievable passage and the provenance needed to cite it."""

    document_id: str
    chunk_id: str
    page_number: int
    text: str
    source: str

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("document_id is required")
        if not self.chunk_id:
            raise ValueError("chunk_id is required")
        if self.page_number < 1:
            raise ValueError("page_number must be 1-based and positive")
        if not self.text or not self.text.strip():
            raise ValueError("chunk text is required")
        if not self.source or not self.source.strip():
            raise ValueError("source is required")


def document_id_from_bytes(data: bytes) -> str:
    """Stable id for one PDF body. Same bytes always map to the same document."""
    return hashlib.sha256(data).hexdigest()[:16]


def chunk_pages(
    pages: list[tuple[int, str]],
    *,
    document_id: str,
    source: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """Split each page on its own so a chunk never borrows text from another page.

    ``pages`` uses PyMuPDF's 0-based page index. Stored ``page_number`` is 1-based.
    Chunk size and overlap match the live ``run_policy_qa`` splitter.
    """
    if not document_id:
        raise ValueError("document_id is required")
    if not source or not source.strip():
        raise ValueError("source is required")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    records: list[ChunkRecord] = []
    index = 0
    for page_index, text in pages:
        if page_index < 0:
            raise ValueError("page index must be 0-based and non-negative")
        if not text or not text.strip():
            continue
        for part in splitter.split_text(text):
            if not part.strip():
                continue
            records.append(
                ChunkRecord(
                    document_id=document_id,
                    chunk_id=f"{document_id}:{index}",
                    page_number=page_index + 1,
                    text=part,
                    source=source,
                )
            )
            index += 1
    return records
