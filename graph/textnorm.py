from __future__ import annotations

import re


def collapse(text: str) -> str:
    return " ".join(text.split())


def normalize_name(name: str) -> str:
    """Case-fold a surface form so matching does not depend on PDF line breaks."""
    collapsed = collapse(name).casefold()
    return re.sub(r"^[^\w]+|[^\w]+$", "", collapsed)


_GENERIC_CONCEPTS = frozenset(
    {
        "policy",
        "policies",
        "cover",
        "covers",
        "coverage",
        "period",
        "periods",
        "insurance",
        "insured",
    }
)


def surface_tokens(name: str) -> list[str]:
    """Tokens used to treat hyphen, spacing, and plural differences as one name."""
    cleaned = collapse(name).casefold().replace("-", " ")
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    tokens: list[str] = []
    for token in cleaned.split():
        singular = _singular(token)
        if singular:
            tokens.append(singular)
    return tokens


def concept_key(name: str) -> str:
    return " ".join(surface_tokens(name))


def is_generic_concept(name: str) -> bool:
    """Short or boilerplate names are not concepts. Grounded aliases are separate."""
    tokens = surface_tokens(name)
    if not tokens:
        return True
    if len(tokens) == 1 and (len(tokens[0]) < 4 or tokens[0] in _GENERIC_CONCEPTS):
        return True
    return len(collapse(name)) < 4


def same_surface(left: str, right: str) -> bool:
    key = concept_key(left)
    return bool(key) and key == concept_key(right)


def flexible_phrase(name: str) -> re.Pattern[str] | None:
    """Whole-phrase pattern. Hyphens, spacing, and a trailing plural may vary."""
    tokens = surface_tokens(name)
    if not tokens:
        return None
    parts = [rf"{re.escape(token)}(?:es|s)?" for token in tokens]
    body = r"[\s\-]+".join(parts)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def normalize_predicate(phrase: str) -> str:
    """Map a verb phrase onto one predicate. The original words stay on the edge."""
    text = collapse(phrase).casefold()
    if any(cue in text for cue in ("excluded until", "not covered until", "exclusion until", "not payable until")):
        return "excluded_until"
    if "excluded" in text or "not covered" in text:
        return "excluded_until"
    if any(cue in text for cue in ("exception", "except", "waiver")):
        return "exception_of"
    if any(cue in text for cue in ("defined as", "means", "hereinafter")):
        return "defined_as"
    if any(cue in text for cue in ("limit of", "limit", "capped", "maximum", "up to")):
        return "limit_of"
    if any(cue in text for cue in ("refers to", "see section", "subject to", "as defined", "schedule of")):
        return "refers_to"
    if any(cue in text for cue in ("compar", "versus", " vs", "difference", "longer", "shorter")):
        return "compared_with"
    if "appl" in text:
        return "applies_to"
    return "applies_to"


def _singular(token: str) -> str:
    if len(token) <= 3 or token.endswith("ss"):
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("s"):
        return token[:-1]
    return token


def span_in_text(span: str, text: str) -> bool:
    """True when ``span`` appears in ``text`` after whitespace is collapsed.

    PDF extraction splits words across lines. The check still requires the
    words themselves to occur in the chunk, in order.
    """
    needle = collapse(span).casefold()
    if len(needle) < 3:
        return False
    return needle in collapse(text).casefold()
