from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence

from ingestion.chunking import ChunkRecord

from graph.models import AcceptedEntity, AcceptedRelation, ExtractionResult
from graph.textnorm import collapse, normalize_name, span_in_text

CompleteFn = Callable[[str], str]

_PROMPT = """You extract entities and relationships that are explicitly written in insurance policy excerpts.

Rules:
- Use only the excerpts. Do not add knowledge from outside them.
- Copy name, alias, and evidence strings from the excerpt. Do not paraphrase them.
- aliases are other names written in that same excerpt for the same thing, such as a parenthetical abbreviation. Do not invent synonyms.
- evidence must be a contiguous passage from that same excerpt.
- If an excerpt states nothing worth linking, return empty lists for it.
- Respond with one JSON object and no markdown.

Schema:
{{"extractions":[{{"chunk_id":"...","entities":[{{"name":"...","type":"...","evidence":"...","aliases":["..."]}}],"relationships":[{{"source":"...","relation":"...","target":"...","evidence":"..."}}]}}]}}

EXCERPTS:
{excerpts}
"""


def message_text(result: object) -> str:
    """Normalize a LangChain message or a plain string to text."""
    content = getattr(result, "content", result)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def completer_from_llm(llm: object, *, max_tokens: int = 1200) -> CompleteFn:
    """Adapt a LangChain chat model to the plain completion function the extractor uses.

    The token cap leaves room for the JSON without letting a batch run away.
    """
    target = llm
    bind = getattr(llm, "bind", None)
    if callable(bind):
        try:
            target = bind(max_tokens=max_tokens)
        except Exception:
            target = llm

    def complete(prompt: str) -> str:
        invoke = getattr(target, "invoke")
        try:
            return message_text(invoke(prompt))
        except Exception as exc:
            delay = _retry_after_seconds(exc)
            if delay is None:
                raise
            time.sleep(delay)
            return message_text(invoke(prompt))

    return complete


def _retry_after_seconds(exc: Exception) -> float | None:
    """Retry a short Groq 429 once. A multi-minute daily cap should fail immediately."""
    text = str(exc)
    lowered = text.lower()
    if "429" not in lowered and "rate limit" not in lowered:
        return None
    if "tokens per day" in lowered or "tpd" in lowered:
        return None
    wait = _stated_wait_seconds(text)
    if wait is None:
        return 8.0
    if wait > 30:
        return None
    return min(wait + 0.5, 20.0)


def _stated_wait_seconds(text: str) -> float | None:
    match = re.search(
        r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s",
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    minutes = int(match.group(1) or 0)
    return minutes * 60 + float(match.group(2))


def extract_batch(chunks: Sequence[ChunkRecord], complete: CompleteFn) -> ExtractionResult:
    """Extract from one batch. A model failure returns no entities and an error string."""
    if not chunks:
        return ExtractionResult(entities=[], relations=[], errors=[])

    chunk_ids = ", ".join(chunk.chunk_id for chunk in chunks)
    try:
        raw = complete(_prompt_for(chunks))
        if not isinstance(raw, str):
            raw = message_text(raw)
        payload = _load_json(raw)
        return _verify_payload(chunks, payload)
    except Exception as exc:
        reason = collapse(str(exc))[:200] or exc.__class__.__name__
        return ExtractionResult(
            entities=[],
            relations=[],
            errors=[f"{chunk_ids}: {reason}"],
        )


def _prompt_for(chunks: Sequence[ChunkRecord]) -> str:
    blocks = []
    for chunk in chunks:
        excerpt = chunk.text if len(chunk.text) <= 4000 else chunk.text[:4000]
        blocks.append(
            f"chunk_id: {chunk.chunk_id}\npage: {chunk.page_number}\n{excerpt}"
        )
    return _PROMPT.format(excerpts="\n\n".join(blocks))


def _load_json(text: str) -> dict:
    cleaned = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("extraction JSON must be an object")
    return value


def _verify_payload(chunks: Sequence[ChunkRecord], payload: dict) -> ExtractionResult:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    errors: list[str] = []
    entities: list[AcceptedEntity] = []
    relations: list[AcceptedRelation] = []

    for item in _raw_items(payload, chunks, errors):
        chunk_id = _resolve_chunk_id(item.get("chunk_id"), by_id, chunks)
        chunk = by_id.get(chunk_id)
        if chunk is None:
            errors.append(f"skipped extraction for unknown chunk_id {chunk_id!r}")
            continue
        accepted_entities, accepted_relations = _verify_item(chunk, item)
        entities.extend(accepted_entities)
        relations.extend(accepted_relations)
    return ExtractionResult(entities=entities, relations=relations, errors=errors)


def _resolve_chunk_id(raw, by_id: dict, chunks: Sequence[ChunkRecord]):
    """Accept the id even when the model copies the page label onto it."""
    if raw is None and len(chunks) == 1:
        return chunks[0].chunk_id
    if not isinstance(raw, str):
        return None
    candidates = [raw.strip(), raw.strip().split()[0] if raw.strip() else ""]
    if " page=" in raw:
        candidates.append(raw.split(" page=")[0].strip())
    for candidate in candidates:
        if candidate in by_id:
            return candidate
    return None


def _raw_items(payload: dict, chunks: Sequence[ChunkRecord], errors: list[str]) -> list[dict]:
    if "extractions" in payload:
        raw_items = payload["extractions"]
        if not isinstance(raw_items, list):
            raise ValueError("extractions must be a list")
    elif "entities" in payload or "relationships" in payload:
        raw_items = [payload]
    else:
        raise ValueError("model output did not include extractions")

    items: list[dict] = []
    for item in raw_items:
        if isinstance(item, dict):
            items.append(item)
        else:
            errors.append("skipped a non-object extraction item")
    if raw_items and not items:
        errors.append("model output did not include any extraction objects")
    return items


def _verify_item(chunk: ChunkRecord, item: dict) -> tuple[list[AcceptedEntity], list[AcceptedRelation]]:
    kept: dict[str, AcceptedEntity] = {}
    for raw in _dict_list(item.get("entities")):
        entity = _entity_from_raw(chunk, raw)
        if entity is not None and entity.normalized not in kept:
            kept[entity.normalized] = entity

    relations: list[AcceptedRelation] = []
    seen_relations: set[tuple[str, str, str]] = set()
    for raw in _dict_list(item.get("relationships")):
        relation = _relation_from_raw(chunk, raw, kept)
        if relation is None:
            continue
        key = (relation.source_normalized, relation.relation, relation.target_normalized)
        if key in seen_relations:
            continue
        seen_relations.add(key)
        relations.append(relation)

    return list(kept.values()), relations


def _entity_from_raw(chunk: ChunkRecord, raw: dict) -> AcceptedEntity | None:
    name = collapse(str(raw.get("name", "")))
    evidence = collapse(str(raw.get("evidence", "")))
    normalized = normalize_name(name)
    if len(normalized) < 3:
        return None
    if not span_in_text(name, chunk.text) or not span_in_text(evidence, chunk.text):
        return None
    entity_type = collapse(str(raw.get("type", "")))[:40] or "unspecified"
    aliases = []
    for raw_alias in raw.get("aliases") or []:
        alias = collapse(str(raw_alias))
        if span_in_text(alias, chunk.text):
            aliases.append(alias)
    return AcceptedEntity(
        name=name,
        normalized=normalized,
        type=entity_type,
        evidence=evidence,
        chunk_id=chunk.chunk_id,
        page_number=chunk.page_number,
        document_id=chunk.document_id,
        aliases=tuple(aliases),
    )


def _relation_from_raw(
    chunk: ChunkRecord,
    raw: dict,
    entities: dict[str, AcceptedEntity],
) -> AcceptedRelation | None:
    source = collapse(str(raw.get("source", "")))
    target = collapse(str(raw.get("target", "")))
    relation = collapse(str(raw.get("relation", "")))[:80]
    evidence = collapse(str(raw.get("evidence", "")))
    source_norm = normalize_name(source)
    target_norm = normalize_name(target)
    if not relation or source_norm == target_norm:
        return None
    if len(source_norm) < 3 or len(target_norm) < 3:
        return None
    if not span_in_text(evidence, chunk.text):
        return None
    if not span_in_text(source, chunk.text) or not span_in_text(target, chunk.text):
        return None

    for surface, normalized in ((source, source_norm), (target, target_norm)):
        if normalized not in entities:
            entities[normalized] = AcceptedEntity(
                name=surface,
                normalized=normalized,
                type="unspecified",
                evidence=surface,
                chunk_id=chunk.chunk_id,
                page_number=chunk.page_number,
                document_id=chunk.document_id,
            )
    return AcceptedRelation(
        source=source,
        source_normalized=source_norm,
        relation=relation,
        target=target,
        target_normalized=target_norm,
        evidence=evidence,
        chunk_id=chunk.chunk_id,
        page_number=chunk.page_number,
        document_id=chunk.document_id,
    )


def _dict_list(value: object) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]
