from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AcceptedEntity:
    name: str
    normalized: str
    type: str
    evidence: str
    chunk_id: str
    page_number: int
    document_id: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class AcceptedRelation:
    source: str
    source_normalized: str
    relation: str
    target: str
    target_normalized: str
    evidence: str
    chunk_id: str
    page_number: int
    document_id: str


@dataclass
class ExtractionResult:
    entities: list[AcceptedEntity]
    relations: list[AcceptedRelation]
    errors: list[str]
