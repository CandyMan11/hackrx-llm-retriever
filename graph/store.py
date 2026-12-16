from __future__ import annotations

import math
import re
from dataclasses import dataclass

import networkx as nx

from ingestion.chunking import ChunkRecord

from graph.models import AcceptedEntity, AcceptedRelation
from graph.textnorm import (
    collapse,
    concept_key,
    flexible_phrase,
    is_generic_concept,
    normalize_predicate,
    same_surface,
    span_in_text,
)


@dataclass(frozen=True)
class EntityMatch:
    name: str
    normalized: str
    node_id: str
    start: int
    end: int
    matched_text: str
    via_alias: bool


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
        self._embed = None
        self._concept_vectors: dict[str, list[float]] = {}
        self._concepts_embedded = False

    @property
    def concepts_embedded(self) -> bool:
        return self._concepts_embedded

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
        source_id = self._concept_id(source)
        target_id = self._concept_id(target)
        return self._graph.has_edge(source_id, target_id)

    def policy_edges(self, source: str, target: str) -> list[dict]:
        source_id = self._concept_id(source)
        target_id = self._concept_id(target)
        if not self._graph.has_edge(source_id, target_id):
            return []
        return [
            record
            for record in self._graph.edges[source_id, target_id]["relations"]
            if record.get("kind", "policy") == "policy"
        ]

    def add_entity(self, entity: AcceptedEntity) -> bool:
        chunk = self._mention_chunk(entity.document_id, entity.chunk_id)
        if chunk is None:
            return False
        if not span_in_text(entity.name, chunk.text) or not span_in_text(entity.evidence, chunk.text):
            return False
        node_id = self._concept_id(entity.name)
        mention = {
            "chunk_id": chunk.chunk_id,
            "page_number": chunk.page_number,
            "evidence": collapse(entity.evidence),
        }
        if node_id not in self._graph:
            self._graph.add_node(
                node_id,
                name=entity.name,
                normalized=concept_key(entity.name),
                type=entity.type or "unspecified",
                document_id=self.document_id,
                mentions=[mention],
                aliases=[],
                identity=[],
                pages=[chunk.page_number],
            )
        else:
            data = self._graph.nodes[node_id]
            if mention not in data["mentions"]:
                data["mentions"].append(mention)
            if chunk.page_number not in data["pages"]:
                data["pages"].append(chunk.page_number)
            if data["type"] == "unspecified" and entity.type and entity.type != "unspecified":
                data["type"] = entity.type
        for alias in (*getattr(entity, "aliases", ()), *_aliases_written_with(entity.name, chunk.text)):
            self._remember_alias(node_id, alias)
        return True

    def add_alias(self, concept: str, alias: str) -> bool:
        """Attach a same-document alias. Unsupported synonyms are dropped."""
        node_id = self._concept_id(concept)
        if node_id not in self._graph:
            return False
        return self._remember_alias(node_id, alias)

    def add_relation(self, relation: AcceptedRelation) -> bool:
        chunk = self._mention_chunk(relation.document_id, relation.chunk_id)
        if chunk is None:
            return False
        if not span_in_text(relation.evidence, chunk.text):
            return False
        if not span_in_text(relation.source, chunk.text) or not span_in_text(relation.target, chunk.text):
            return False
        source_id = self._concept_id(relation.source)
        target_id = self._concept_id(relation.target)
        if source_id not in self._graph or target_id not in self._graph:
            return False
        record = {
            "relation": relation.relation,
            "predicate": normalize_predicate(relation.relation),
            "evidence": collapse(relation.evidence),
            "chunk_id": chunk.chunk_id,
            "page_number": chunk.page_number,
            "kind": "policy",
        }
        if self._graph.has_edge(source_id, target_id):
            records = self._graph.edges[source_id, target_id]["relations"]
            if record not in records:
                records.append(record)
            return True
        self._graph.add_edge(source_id, target_id, relations=[record])
        return True

    def cache_concept_embeddings(self, embed) -> None:
        """Embed each concept name once. Later questions reuse these vectors."""
        self._embed = embed
        names: list[str] = []
        node_ids: list[str] = []
        for node_id, data in self._graph.nodes(data=True):
            if is_generic_concept(data["name"]):
                continue
            names.append(data["name"])
            node_ids.append(node_id)
        vectors = embed(names) if names else []
        self._concept_vectors = {
            node_id: [float(item) for item in vector]
            for node_id, vector in zip(node_ids, vectors)
        }
        self._concepts_embedded = True

    def match_entities(self, question: str) -> list[EntityMatch]:
        """Longest whole-phrase matches of the canonical name and grounded aliases."""
        haystack = collapse(question)
        found: list[EntityMatch] = []
        for node_id, data in self._graph.nodes(data=True):
            phrases = [data["name"], *data.get("aliases", [])]
            best: EntityMatch | None = None
            for phrase in phrases:
                if phrase == data["name"] and is_generic_concept(phrase):
                    continue
                if phrase != data["name"] and _alias_is_boilerplate(phrase):
                    continue
                pattern = flexible_phrase(phrase)
                if pattern is None:
                    continue
                match = pattern.search(haystack)
                if match is None:
                    continue
                candidate = EntityMatch(
                    name=data["name"],
                    normalized=data["normalized"],
                    node_id=node_id,
                    start=match.start(),
                    end=match.end(),
                    matched_text=match.group(0),
                    via_alias=not same_surface(match.group(0), data["name"]),
                )
                if best is None or (candidate.end - candidate.start) > (best.end - best.start):
                    best = candidate
            if best is not None:
                found.append(best)
        found.extend(self._semantic_matches(question, {item.node_id for item in found}))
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

    def link_section_references(self) -> int:
        """Connect a citation of Excl01, Section C, or a schedule to the chunk that heads it."""
        headings: dict[str, str] = {}
        for chunk in self._chunks.values():
            for match in _SECTION_CODE.finditer(chunk.text[:180]):
                headings.setdefault(collapse(match.group(1)).casefold(), chunk.chunk_id)
        added = 0
        for chunk in self._chunks.values():
            for match in _SECTION_CODE.finditer(chunk.text):
                key = collapse(match.group(1)).casefold()
                heading_id = headings.get(key)
                if heading_id is None or heading_id == chunk.chunk_id:
                    continue
                evidence = _sentence_around(chunk.text, match.start(), match.end())
                if not span_in_text(evidence, chunk.text) or not span_in_text(match.group(1), self._chunks[heading_id].text):
                    continue
                wording = _citation_wording(evidence, match.group(1))
                if wording is None:
                    continue
                sources = self._concepts_on_chunk(chunk.chunk_id)
                targets = [node_id for node_id in self._concepts_on_chunk(heading_id) if not is_generic_concept(self._graph.nodes[node_id]["name"])]
                if not sources or not targets:
                    continue
                for source_id in sources:
                    if is_generic_concept(self._graph.nodes[source_id]["name"]):
                        continue
                    for target_id in targets:
                        if source_id == target_id:
                            continue
                        if self._add_policy_record(source_id, target_id, wording, evidence, chunk):
                            added += 1
        return added

    def _add_policy_record(self, source_id: str, target_id: str, wording: str, evidence: str, chunk: ChunkRecord) -> bool:
        record = {
            "relation": wording,
            "predicate": "refers_to",
            "evidence": collapse(evidence),
            "chunk_id": chunk.chunk_id,
            "page_number": chunk.page_number,
            "kind": "policy",
        }
        if self._graph.has_edge(source_id, target_id):
            records = self._graph.edges[source_id, target_id]["relations"]
            if record not in records:
                records.append(record)
            return True
        self._graph.add_edge(source_id, target_id, relations=[record])
        return True

    def _concepts_on_chunk(self, chunk_id: str) -> list[str]:
        found: list[str] = []
        for node_id, data in self._graph.nodes(data=True):
            if any(mention["chunk_id"] == chunk_id for mention in data["mentions"]):
                found.append(node_id)
        return found

    def _semantic_matches(self, question: str, already: set[str]) -> list[EntityMatch]:
        if not self._concepts_embedded or self._embed is None or not self._concept_vectors:
            return []
        vector = [float(item) for item in self._embed([question])[0]]
        scored: list[tuple[float, str]] = []
        for node_id, concept_vector in self._concept_vectors.items():
            scored.append((_cosine(vector, concept_vector), node_id))
        scored.sort(reverse=True)
        if not scored or scored[0][0] < _SEMANTIC_THRESHOLD:
            return []
        if len(scored) > 1 and scored[0][0] - scored[1][0] < _SEMANTIC_MARGIN:
            return []
        node_id = scored[0][1]
        if node_id in already:
            return []
        data = self._graph.nodes[node_id]
        return [
            EntityMatch(
                name=data["name"],
                normalized=data["normalized"],
                node_id=node_id,
                start=-1,
                end=-1,
                matched_text=data["name"],
                via_alias=False,
            )
        ]

    def _remember_alias(self, node_id: str, alias: str) -> bool:
        alias = collapse(alias).strip(" .,:;()")
        if len(alias) < 2 or _alias_is_boilerplate(alias):
            return False
        data = self._graph.nodes[node_id]
        if same_surface(alias, data["name"]):
            return True
        if not self._alias_supported(data, alias):
            return False
        if any(same_surface(alias, kept) or alias.casefold() == kept.casefold() for kept in data["aliases"]):
            return True
        data["aliases"].append(alias)
        data["identity"].append({"alias": alias, "kind": "same_as"})
        return True

    def _alias_supported(self, data: dict, alias: str) -> bool:
        if same_surface(alias, data["name"]):
            return True
        for mention in data["mentions"]:
            chunk = self._chunks.get(mention["chunk_id"])
            if chunk is not None and span_in_text(alias, chunk.text):
                return True
        return False

    def _concept_id(self, name: str) -> str:
        return f"{self.document_id}:{concept_key(name)}"

    def _mention_chunk(self, document_id: str, chunk_id: str) -> ChunkRecord | None:
        if document_id != self.document_id:
            return None
        return self._chunks.get(chunk_id)


_SEMANTIC_THRESHOLD = 0.82
_SEMANTIC_MARGIN = 0.08
_SECTION_CODE = re.compile(r"\b(Excl\d+|Section\s+[A-Z]|Schedule of Benefits)\b", re.IGNORECASE)
_PAREN_ALIAS = re.compile(
    r"([\w][\w\s\-]{2,80}?)\s*\(\s*([A-Za-z][A-Za-z0-9]{1,12})\s*\)"
)
_HEREINAFTER = re.compile(r"hereinafter called\s+([A-Za-z][A-Za-z0-9]{1,24})", re.IGNORECASE)
_GENERIC_ALIAS = frozenset({"policy", "cover", "period", "insurance", "insured"})


def _alias_is_boilerplate(alias: str) -> bool:
    tokens = concept_key(alias).split()
    return len(tokens) == 1 and tokens[0] in _GENERIC_ALIAS


def _aliases_written_with(name: str, text: str) -> list[str]:
    """Abbreviations written beside the name in this chunk. Nothing is inferred."""
    collapsed = collapse(text)
    found: list[str] = []
    name_pattern = flexible_phrase(name)
    if name_pattern is not None:
        for match in _PAREN_ALIAS.finditer(collapsed):
            head, abbrev = match.group(1), match.group(2)
            if name_pattern.search(head):
                found.append(abbrev)
        for match in _HEREINAFTER.finditer(collapsed):
            before = collapsed[: match.start()]
            if name_pattern.search(before):
                found.append(collapse(match.group(1)))
    return found


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start))
    right_dot = text.find(".", end)
    right_line = text.find("\n", end)
    rights = [index for index in (right_dot, right_line) if index >= 0]
    right = min(rights) if rights else len(text)
    return collapse(text[left + 1 : right + 1])


def _citation_wording(evidence: str, code: str) -> str | None:
    """Use words that already appear around the code. Do not invent a predicate."""
    pattern = re.compile(rf"(see|under|subject to|as per|refer to)\s+{re.escape(code)}", re.IGNORECASE)
    match = pattern.search(evidence)
    if match and span_in_text(match.group(0), evidence):
        return collapse(match.group(0))
    if span_in_text(code, evidence):
        return collapse(code)
    return None


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
