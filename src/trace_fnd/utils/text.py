from __future__ import annotations

import re
from datetime import datetime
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
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:len(fmt)], fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None
