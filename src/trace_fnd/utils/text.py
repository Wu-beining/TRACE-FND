from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional

_WORD_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)
_SENT_RE = re.compile(r"(?<=[。！？.!?])\s+|[\n]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "")]


def sentence_split(text: str) -> list[str]:
    pieces = [p.strip() for p in _SENT_RE.split(text or "") if p.strip()]
    if not pieces and text.strip():
        pieces = [text.strip()]
    return pieces


def lexical_overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def parse_date(value: object) -> Optional[datetime]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        stamp = datetime.fromisoformat(text.replace("/", "-").replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None
