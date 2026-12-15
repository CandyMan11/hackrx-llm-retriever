from __future__ import annotations

import re
from typing import TypedDict

ABSTAIN_ANSWER = "Information not found in the provided document."

_CONTENT_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "this",
        "that",
        "with",
        "from",
        "have",
        "been",
        "were",
        "will",
        "your",
        "into",
        "only",
        "must",
        "when",
        "what",
        "which",
        "where",
        "does",
        "about",
        "their",
        "there",
        "these",
        "those",
        "such",
        "than",
        "then",
        "also",
        "under",
        "over",
        "each",
        "other",
        "more",
        "some",
        "same",
        "after",
        "before",
        "information",
        "provided",
        "document",
        "found",
    }
)


class Passage(TypedDict):
    chunk_id: str
    text: str
    page_number: int
    source: str
    origin: str
    has_relation: bool


class QAState(TypedDict, total=False):
    question: str
    retrieval_mode: str
    vector_passages: list[Passage]
    graph_passages: list[Passage]
    merged_context: str
    validation_result: str
    answer: str


def is_abstain(answer: str) -> bool:
    return " ".join(answer.split()) == ABSTAIN_ANSWER


def content_words(text: str) -> list[str]:
    return [
        word
        for word in _CONTENT_WORD.findall(text.casefold())
        if len(word) >= 4 and word not in _STOPWORDS
    ]


def answer_supported(answer: str, context: str) -> bool:
    """A generated answer must reuse the merged passages, or be the abstain sentence."""
    if is_abstain(answer):
        return True
    if not context or not context.strip():
        return False
    words = content_words(answer)
    if not words:
        return False
    haystack = context.casefold()
    hits = sum(1 for word in words if word in haystack)
    needed = len(words) if len(words) <= 3 else max(2, int(len(words) * 0.6))
    return hits >= needed
