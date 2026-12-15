from __future__ import annotations

import re


def collapse(text: str) -> str:
    return " ".join(text.split())


def normalize_name(name: str) -> str:
    """Case-fold a surface form so matching does not depend on PDF line breaks."""
    collapsed = collapse(name).casefold()
    return re.sub(r"^[^\w]+|[^\w]+$", "", collapsed)


def span_in_text(span: str, text: str) -> bool:
    """True when ``span`` appears in ``text`` after whitespace is collapsed.

    PDF extraction splits words across lines. The check still requires the
    words themselves to occur in the chunk, in order.
    """
    needle = collapse(span).casefold()
    if len(needle) < 3:
        return False
    return needle in collapse(text).casefold()
