from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ingestion.chunking import ChunkRecord

from graph.extract import CompleteFn, extract_batch
from graph.models import ExtractionResult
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
    concurrency: int = 1,
) -> BuildResult:
    """Build one document graph. A failed batch is recorded and the rest still load.

    The graph is built from chunks, not per question. Callers that answer several
    questions about the same PDF should reuse the returned graph. concurrency
    runs that many batches at once; an auth or model rejection stops later waves.
    """
    if not chunks:
        raise ValueError("chunks are required")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if concurrency < 1:
        raise ValueError("concurrency must be positive")

    document_id = chunks[0].document_id
    if any(chunk.document_id != document_id for chunk in chunks):
        raise ValueError("all chunks must belong to the same document")

    graph = PolicyGraph(document_id)
    for chunk in chunks:
        graph.add_chunk(chunk)

    batches = [chunks[start : start + batch_size] for start in range(0, len(chunks), batch_size)]
    errors: list[str] = []
    total = len(batches)
    for wave_start in range(0, total, concurrency):
        wave = batches[wave_start : wave_start + concurrency]
        end = wave_start + len(wave)
        print(f"Graph batch {wave_start + 1}-{end} of {total}.", flush=True)
        extracted_wave = _extract_wave(wave, complete, concurrency)
        if _absorb_wave(graph, extracted_wave, errors):
            break
    graph.link_section_references()
    return BuildResult(graph=graph, errors=errors)


def _extract_wave(
    wave: list[list[ChunkRecord]],
    complete: CompleteFn,
    concurrency: int,
) -> list[ExtractionResult]:
    if len(wave) == 1 or concurrency == 1:
        return [extract_batch(batch, complete) for batch in wave]
    workers = min(concurrency, len(wave))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda batch: extract_batch(batch, complete), wave))


def _absorb_wave(graph: PolicyGraph, extracted_wave: list[ExtractionResult], errors: list[str]) -> bool:
    """Add a wave's facts. Returns True when later waves should not run."""
    stopped = False
    for extracted in extracted_wave:
        errors.extend(extracted.errors)
        if any(_stops_extraction(error) for error in extracted.errors):
            stopped = True
            continue
        if stopped:
            continue
        for entity in extracted.entities:
            if not graph.add_entity(entity):
                errors.append(f"{entity.chunk_id}: dropped entity {entity.name!r}")
        for relation in extracted.relations:
            if not graph.add_relation(relation):
                errors.append(
                    f"{relation.chunk_id}: dropped relation "
                    f"{relation.source!r} -> {relation.target!r}"
                )
    if stopped:
        errors.append("stopped graph extraction after Groq rejected the connection")
    return stopped


def _stops_extraction(error: str) -> bool:
    """Auth and model errors will fail every later batch, so stop spending calls."""
    lowered = error.lower()
    return (
        "invalid api key" in lowered
        or "invalid_api_key" in lowered
        or "model_not_found" in lowered
        or "does not exist or you do not have access" in lowered
        or "rate limit" in lowered
        or "rate_limit" in lowered
    )
