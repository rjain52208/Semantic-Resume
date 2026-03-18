import re
from typing import Iterable, List


WHITESPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_text(text: str) -> str:
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def join_fields(fields: Iterable[str]) -> str:
    parts: List[str] = []
    for f in fields:
        if f:
            parts.append(str(f))
    return " ".join(parts)

