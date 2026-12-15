from __future__ import annotations

import re
from dataclasses import dataclass

import networkx as nx

from ingestion.chunking import ChunkRecord

from graph.models import AcceptedEntity, AcceptedRelation
from graph.textnorm import collapse, normalize_name, span_in_text


@dataclass(frozen=True)
class EntityMatch:
    name: str
    normalized: str
    node_id: str
    start: int
    end: int


class PolicyGraph:
    """Entities and relations for a single document.

    Chunk text stays on this object so relationship retrieval can return the
    original passage without consulting FAISS. Another document's chunk is rejected.
    """

    def __init__(self, document_id: str):
        if not document_id:
            raise ValueError("document_id is required")
        self.document_id = document_id
        self._graph = nx.DiGraph()
        self._chunks: dict[str, ChunkRecord] = {}

    @property
    def entity_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def relation_count(self) -> int:
        return sum(len(data["relations"]) for _, _, data in self._graph.edges(data=True))

    def add_chunk(self, chunk: ChunkRecord) -> None:
        if chunk.document_id != self.document_id:
            raise ValueError(
                f"chunk {chunk.chunk_id} belongs to document {chunk.document_id}, "
                f"graph holds {self.document_id}"
            )
        self._chunks[chunk.chunk_id] = chunk

    def get_chunk(self, chunk_id: str) -> ChunkRecord:
        return self._chunks[chunk_id]

    def entity_names(self) -> list[str]:
        return [data["name"] for _, data in self._graph.nodes(data=True)]

    def has_relation(self, source: str, target: str) -> bool:
        source_id = self._node_id(normalize_name(source))
        target_id = self._node_id(normalize_name(target))
        return self._graph.has_edge(source_id, target_id)

    def add_entity(self, entity: AcceptedEntity) -> bool:
        chunk = self._mention_chunk(entity.document_id, entity.chunk_id)
        if chunk is None:
            return False
        if not span_in_text(entity.name, chunk.text) or not span_in_text(entity.evidence, chunk.text):
            return False
        node_id = self._node_id(entity.normalized)
        mention = {
            "chunk_id": chunk.chunk_id,
            "page_number": chunk.page_number,
            "evidence": collapse(entity.evidence),
        }
        if node_id not in self._graph:
            self._graph.add_node(
                node_id,
                name=entity.name,
                normalized=entity.normalized,
                type=entity.type or "unspecified",
                document_id=self.document_id,
                mentions=[mention],
            )
            return True
        data = self._graph.nodes[node_id]
        if mention not in data["mentions"]:
            data["mentions"].append(mention)
        if data["type"] == "unspecified" and entity.type and entity.type != "unspecified":
            data["type"] = entity.type
        return True

    def add_relation(self, relation: AcceptedRelation) -> bool:
        chunk = self._mention_chunk(relation.document_id, relation.chunk_id)
        if chunk is None:
            return False
        if not span_in_text(relation.evidence, chunk.text):
            return False
        if not span_in_text(relation.source, chunk.text) or not span_in_text(relation.target, chunk.text):
            return False
        source_id = self._node_id(relation.source_normalized)
        target_id = self._node_id(relation.target_normalized)
        if source_id not in self._graph or target_id not in self._graph:
            return False
        record = {
            "relation": relation.relation,
            "evidence": collapse(relation.evidence),
            "chunk_id": chunk.chunk_id,
            "page_number": chunk.page_number,
        }
        if self._graph.has_edge(source_id, target_id):
            records = self._graph.edges[source_id, target_id]["relations"]
            if record not in records:
                records.append(record)
            return True
        self._graph.add_edge(source_id, target_id, relations=[record])
        return True

    def match_entities(self, question: str) -> list[EntityMatch]:
        """Longest whole-phrase matches of entity names in the question."""
        haystack = collapse(question).casefold()
        found: list[EntityMatch] = []
        for node_id, data in self._graph.nodes(data=True):
            phrase = data["normalized"]
            if len(phrase) < 3:
                continue
            pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
            match = pattern.search(haystack)
            if match is None:
                continue
            found.append(
                EntityMatch(
                    name=data["name"],
                    normalized=phrase,
                    node_id=node_id,
                    start=match.start(),
                    end=match.end(),
                )
            )
        found.sort(key=lambda item: (-(item.end - item.start), item.start))
        kept: list[EntityMatch] = []
        for item in found:
            if any(item.node_id == earlier.node_id for earlier in kept):
                continue
            contained = any(
                item.start >= earlier.start
                and item.end <= earlier.end
                and (item.start, item.end) != (earlier.start, earlier.end)
                for earlier in kept
            )
            if contained:
                continue
            kept.append(item)
        kept.sort(key=lambda item: item.start)
        return kept

    def neighbor_ids(self, node_id: str) -> list[str]:
        seen: list[str] = []
        adjacent = list(self._graph.successors(node_id)) + list(self._graph.predecessors(node_id))
        for neighbor in adjacent:
            if neighbor != node_id and neighbor not in seen:
                seen.append(neighbor)
        return seen

    def node(self, node_id: str) -> dict:
        return self._graph.nodes[node_id]

    def iter_relations(self):
        for source_id, target_id, data in self._graph.edges(data=True):
            for record in data["relations"]:
                yield source_id, target_id, record

    def _node_id(self, normalized: str) -> str:
        return f"{self.document_id}:{normalized}"

    def _mention_chunk(self, document_id: str, chunk_id: str) -> ChunkRecord | None:
        if document_id != self.document_id:
            return None
        return self._chunks.get(chunk_id)
