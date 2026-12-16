from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

from langchain_community.vectorstores import FAISS

from graph.extract import CompleteFn
from graph.store import PolicyGraph
from ingestion.chunking import ChunkRecord
from workflows.policy_qa import load_policy_graph

MAX_CACHED_DOCUMENTS = 2


@dataclass
class CachedDocument:
    """One indexed PDF kept for the life of the process."""

    document_id: str
    source: str
    records: list[ChunkRecord]
    vectorstore: FAISS
    graph: PolicyGraph | None = None
    extraction_attempted: bool = False


class DocumentCache:
    def __init__(self, max_size: int = MAX_CACHED_DOCUMENTS) -> None:
        self._max_size = max_size
        self._by_id: OrderedDict[str, CachedDocument] = OrderedDict()
        self._url_to_id: dict[str, str] = {}
        self._lock = Lock()

    def document_id_for_url(self, url: str) -> str | None:
        with self._lock:
            return self._url_to_id.get(url)

    def remember_url(self, url: str, document_id: str) -> None:
        with self._lock:
            self._url_to_id[url] = document_id

    def get(self, document_id: str) -> CachedDocument | None:
        with self._lock:
            entry = self._by_id.get(document_id)
            if entry is None:
                return None
            self._by_id.move_to_end(document_id)
            return entry

    def put(self, entry: CachedDocument) -> None:
        with self._lock:
            self._by_id[entry.document_id] = entry
            self._by_id.move_to_end(entry.document_id)
            while len(self._by_id) > self._max_size:
                self._by_id.popitem(last=False)

    def reset(self) -> None:
        with self._lock:
            self._by_id.clear()
            self._url_to_id.clear()

    def cached_document_count(self) -> int:
        with self._lock:
            return len(self._by_id)


_process_cache = DocumentCache()


def get_document_cache() -> DocumentCache:
    return _process_cache


def reset_document_cache_for_tests() -> None:
    _process_cache.reset()


def ensure_policy_graph(
    entry: CachedDocument,
    complete: CompleteFn,
    *,
    concurrency: int = 2,
    embed_texts=None,
) -> PolicyGraph | None:
    """Run full-document extraction once per cached PDF, even when Groq rate-limits."""
    if entry.extraction_attempted:
        return entry.graph
    entry.extraction_attempted = True
    graph, _errors = load_policy_graph(entry.records, complete, concurrency=concurrency)
    if graph is not None and embed_texts is not None and not graph.concepts_embedded:
        try:
            graph.cache_concept_embeddings(embed_texts)
        except Exception as exc:
            print(f"Concept embeddings were not cached: {exc}", flush=True)
    entry.graph = graph
    return graph