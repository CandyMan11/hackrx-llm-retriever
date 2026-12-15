from __future__ import annotations

from dataclasses import dataclass

from ingestion.chunking import ChunkRecord

from graph.extract import CompleteFn, extract_batch
from graph.store import PolicyGraph


@dataclass
class BuildResult:
    graph: PolicyGraph
    errors: list[str]


def build_policy_graph(
    chunks: list[ChunkRecord],
    complete: CompleteFn,
    *,
    batch_size: int = 6,
) -> BuildResult:
    """Build one document graph. A failed batch is recorded and the rest still load.

    The graph is built from chunks, not per question. Callers that answer several
    questions about the same PDF should reuse the returned graph.
    """
    if not chunks:
        raise ValueError("chunks are required")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    document_id = chunks[0].document_id
    if any(chunk.document_id != document_id for chunk in chunks):
        raise ValueError("all chunks must belong to the same document")

    graph = PolicyGraph(document_id)
    for chunk in chunks:
        graph.add_chunk(chunk)

    errors: list[str] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        extracted = extract_batch(batch, complete)
        errors.extend(extracted.errors)
        for entity in extracted.entities:
            if not graph.add_entity(entity):
                errors.append(f"{entity.chunk_id}: dropped entity {entity.name!r}")
        for relation in extracted.relations:
            if not graph.add_relation(relation):
                errors.append(
                    f"{relation.chunk_id}: dropped relation "
                    f"{relation.source!r} -> {relation.target!r}"
                )
    return BuildResult(graph=graph, errors=errors)
