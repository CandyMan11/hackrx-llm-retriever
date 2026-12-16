from __future__ import annotations

import re
from typing import TypedDict

ABSTAIN_ANSWER = "Information not found in the provided document."

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_CHUNK_ID = re.compile(r"\[page \d+ \| [^|]+ \| ([^\]]+)\]")
_NUMBER_WORDS = frozenset(
    {
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
    }
)


class Passage(TypedDict):
    chunk_id: str
    text: str
    page_number: int
    source: str
    origin: str
    has_relation: bool
    relations: tuple[str, ...]
    hop: int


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


def answer_supported(answer: str, context: str) -> bool:
    """Keep the abstain sentence, or a grounded answer that does not invent a number.

    Reasoning words such as longer, shorter, applies, apply, both, either, until,
    between, compared, and difference do not have to appear in the policy text.
    """
    if is_abstain(answer):
        return True
    if not context or not context.strip():
        return False
    answer_tokens = _tokens(answer)
    context_tokens = _tokens(context)
    if not _numbers_in_context(answer_tokens, context_tokens):
        return False
    return _shares_clause(answer_tokens, context_tokens) or _cites_chunk(answer, context)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def _numbers_in_context(answer_tokens: list[str], context_tokens: list[str]) -> bool:
    context_words = set(context_tokens)
    for token in answer_tokens:
        if token.isdigit() or token in _NUMBER_WORDS:
            if token not in context_words:
                return False
    return True


def _shares_clause(answer_tokens: list[str], context_tokens: list[str]) -> bool:
    if len(answer_tokens) < 2 or len(context_tokens) < 2:
        return False
    answer_text = f" {' '.join(answer_tokens)} "
    for index in range(len(context_tokens) - 1):
        clause = f" {context_tokens[index]} {context_tokens[index + 1]} "
        if clause in answer_text:
            return True
    return False


def _cites_chunk(answer: str, context: str) -> bool:
    folded = answer.casefold()
    return any(chunk_id.casefold() in folded for chunk_id in _CHUNK_ID.findall(context))
