from __future__ import annotations

import re
from dataclasses import dataclass

from graph.store import PolicyGraph

_DEPENDS = re.compile(
    r"\b(longer|shorter|both|apply|applies|applied|if|which|excluded|exclusion|"
    r"exclusions|excluding|except|between|difference|different|compare|compared|"
    r"comparison|versus|vs|relate|related|relation|relationship|until|depend|"
    r"depends|depending)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    page_number: int
    source: str
    text: str
    hop: int
    matched_entities: tuple[str, ...]
    relations: tuple[str, ...]


def question_needs_graph(question: str) -> bool:
    """True when the question asks how one fact depends on another, before extraction."""
    return _DEPENDS.search(question) is not None


def suggest_retrieval_mode(graph: PolicyGraph, question: str) -> str:
    """Choose vector or hybrid without an extra model call.

    Two matched concepts use the graph. One concept uses it when the question
    asks how that concept depends on something else, without a fixed cue list.
    """
    matches = graph.match_entities(question)
    if len(matches) >= 2:
        return "hybrid"
    if len(matches) == 1 and question_needs_graph(question):
        return "hybrid"
    return "vector"


def retrieve_related_chunks(
    graph: PolicyGraph,
    question: str,
    *,
    hops: int = 2,
) -> list[RetrievedChunk]:
    """Return source chunks for matched concepts and policy neighbors up to two hops.

    Identity links are not walked. Relation labels keep the PDF's wording.
    """
    if hops < 0:
        raise ValueError("hops must be >= 0")
    hops = min(hops, 2)
    matches = graph.match_entities(question)
    if not matches:
        return []

    distances: dict[str, int] = {}
    origins: dict[str, set[str]] = {}
    queue: list[str] = []
    for match in matches:
        if match.node_id in distances:
            continue
        distances[match.node_id] = 0
        origins[match.node_id] = {match.node_id}
        queue.append(match.node_id)

    while queue:
        current = queue.pop(0)
        if distances[current] >= hops:
            continue
        next_distance = distances[current] + 1
        for neighbor in graph.neighbor_ids(current):
            if neighbor not in distances:
                distances[neighbor] = next_distance
                origins[neighbor] = set(origins[current])
                queue.append(neighbor)
            elif next_distance == distances[neighbor]:
                origins[neighbor].update(origins[current])

    chunk_hop: dict[str, int] = {}
    chunk_seeds: dict[str, set[str]] = {}
    chunk_relations: dict[str, set[str]] = {}

    def include(chunk_id: str, hop: int, seed_ids: set[str]) -> None:
        try:
            graph.get_chunk(chunk_id)
        except KeyError:
            return
        previous = chunk_hop.get(chunk_id)
        if previous is None or hop < previous:
            chunk_hop[chunk_id] = hop
        chunk_seeds.setdefault(chunk_id, set()).update(seed_ids)

    for node_id, distance in distances.items():
        for mention in graph.node(node_id)["mentions"]:
            include(mention["chunk_id"], distance, origins[node_id])

    for source_id, target_id, record in graph.iter_relations():
        if source_id not in distances or target_id not in distances:
            continue
        hop = max(distances[source_id], distances[target_id])
        if hop > hops:
            continue
        if record.get("kind") == "same_as" or record.get("predicate") == "same_as":
            continue
        label = (
            f"{graph.node(source_id)['name']} -> {record['relation']} -> "
            f"{graph.node(target_id)['name']}"
        )
        seed_ids = origins[source_id] | origins[target_id]
        involved = {record["chunk_id"]}
        for endpoint in (source_id, target_id):
            for mention in graph.node(endpoint)["mentions"]:
                involved.add(mention["chunk_id"])
        for chunk_id in involved:
            include(chunk_id, hop, seed_ids)
            if chunk_id in chunk_hop:
                chunk_relations.setdefault(chunk_id, set()).add(label)

    for match in matches:
        if not match.via_alias:
            continue
        label = f"{match.matched_text} = {match.name}"
        for mention in graph.node(match.node_id)["mentions"]:
            chunk_id = mention["chunk_id"]
            if chunk_id in chunk_hop:
                chunk_relations.setdefault(chunk_id, set()).add(label)

    results: list[RetrievedChunk] = []
    for chunk_id, hop in chunk_hop.items():
        chunk = graph.get_chunk(chunk_id)
        seed_names = tuple(
            sorted(graph.node(seed_id)["name"] for seed_id in chunk_seeds.get(chunk_id, set()))
        )
        relations = tuple(sorted(chunk_relations.get(chunk_id, set())))
        results.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                source=chunk.source,
                text=chunk.text,
                hop=hop,
                matched_entities=seed_names,
                relations=relations,
            )
        )
    results.sort(key=lambda item: (item.hop, item.page_number, item.chunk_id))
    return results
