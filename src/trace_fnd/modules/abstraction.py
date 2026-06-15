from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from trace_fnd.schema import AtomicClaim, EventFrame, NarrativeState, Post, RhetoricalUnit
from trace_fnd.utils.text import sentence_split, tokenize

_TIME_RE = re.compile(r"(\b20\d{2}\b|\b19\d{2}\b|today|yesterday|tonight|last\s+week|刚刚|今天|昨日|昨天|去年|今年|\d{1,2}月\d{1,2}日)", re.I)
_LOC_RE = re.compile(r"(?:in|at|from|near)\s+([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){0,3})|在([^，。,.!！?？]+)")
_SOURCE_RE = re.compile(r"(according to|reported by|source:|via|据|报道称|消息来源|官方|警方|医院|政府)", re.I)


def _guess_relation(sent: str) -> str:
    low = sent.lower()
    if any(k in low for k in ["because", "due to", "therefore", "caused", "导致", "因为", "由于"]):
        return "cause"
    if any(k in low for k in ["before", "after", "then", "during", "随后", "之前", "之后", "期间"]):
        return "temporal"
    if any(k in low for k in ["however", "but", "although", "despite", "然而", "但是", "尽管"]):
        return "contrast"
    if any(k in low for k in ["according to", "reported", "said", "据", "称", "报道"]):
        return "attribution"
    return "elaboration"


class NarrativeRhetoricalAtomizer:
    """Rule-based abstraction module with the same interface expected by TRACE-FND.

    In a full paper implementation this class can be replaced by an LLM/RST parser.
    The rule-based version keeps the repository runnable and reproducible.
    """

    def __init__(self, max_claims: int = 4):
        self.max_claims = max_claims

    def extract(self, post: Post) -> NarrativeState:
        claims = self._claims(post.text)
        frame = self._frame(post.text, claims)
        rhetoric = self._rhetoric(post.text)
        intent = self._intent(post.text)
        omissions = self._omissions(post.text, post.image_path, frame)
        ocr_text = post.metadata.get("ocr", "") if isinstance(post.metadata, dict) else ""
        return NarrativeState(claims=claims, frame=frame, rhetorical_units=rhetoric, intent=intent, omission_slots=omissions, ocr_text=ocr_text)

    def _claims(self, text: str) -> list[AtomicClaim]:
        sents = sentence_split(text)
        claims: list[AtomicClaim] = []
        for i, sent in enumerate(sents[: self.max_claims]):
            clean = sent.strip()
            if clean:
                claims.append(AtomicClaim(claim_id=f"c{i}", text=clean))
        if not claims:
            claims.append(AtomicClaim(claim_id="c0", text=text.strip() or "empty post"))
        return claims

    def _frame(self, text: str, claims: list[AtomicClaim]) -> EventFrame:
        toks = tokenize(text)
        subject = " ".join(toks[:3]) if toks else "unknown"
        obj = " ".join(toks[3:6]) if len(toks) > 3 else "unknown"
        event = claims[0].text[:120] if claims else text[:120]
        time_match = _TIME_RE.search(text)
        time = time_match.group(0) if time_match else "unknown"
        loc_match = _LOC_RE.search(text)
        location = "unknown"
        if loc_match:
            location = next((g for g in loc_match.groups() if g), "unknown")
        context = {
            "has_source_cue": bool(_SOURCE_RE.search(text)),
            "num_tokens": len(toks),
        }
        return EventFrame(subject=subject, object=obj, event=event, time=time, location=location, context=context)

    def _rhetoric(self, text: str) -> list[RhetoricalUnit]:
        units: list[RhetoricalUnit] = []
        for i, sent in enumerate(sentence_split(text)):
            units.append(RhetoricalUnit(unit_id=f"edu{i}", text=sent, relation=_guess_relation(sent), parent_id="root"))
        units.append(RhetoricalUnit(unit_id="root", text="global rhetorical intent", relation="root", parent_id=None))
        return units

    def _intent(self, text: str) -> dict[str, float]:
        low = text.lower()
        cues = {
            "fear": ["panic", "danger", "threat", "恐慌", "危险", "致命", "威胁"],
            "incitement": ["share", "retweet", "must act", "转发", "曝光", "行动起来"],
            "pseudo_authority": ["experts say", "official", "doctor", "教授", "专家", "官方"],
            "conspiracy": ["cover up", "secret", "hidden", "阴谋", "隐瞒", "真相"],
            "emotion": ["shocking", "unbelievable", "可怕", "震惊", "愤怒"],
            "exaggeration": ["all", "never", "always", "everyone", "全部", "绝对", "所有"],
        }
        out: dict[str, float] = {}
        for k, words in cues.items():
            out[k] = min(1.0, sum(1 for w in words if w in low) / 2.0)
        return out

    def _omissions(self, text: str, image_path: Optional[str], frame: EventFrame) -> list[str]:
        missing: list[str] = []
        if frame.time == "unknown":
            missing.append("event_time")
        if frame.location == "unknown":
            missing.append("event_location")
        if not _SOURCE_RE.search(text):
            missing.append("source_provenance")
        if image_path:
            missing.extend(["image_original_context", "image_capture_time", "image_capture_location"])
        # Deduplicate while preserving order.
        return list(dict.fromkeys(missing))
