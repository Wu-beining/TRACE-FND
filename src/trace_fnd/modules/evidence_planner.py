from __future__ import annotations

import math
from dataclasses import dataclass

from trace_fnd.config import RetrievalConfig
from trace_fnd.retrieval.retrievers import (
    KnowledgeGraphRetriever,
    LocalEvidenceRetriever,
    MemoryRetriever,
    TavilyWebRetriever,
)
from trace_fnd.schema import EvidenceCard, HypothesisSet, NarrativeState, Post
from trace_fnd.utils.text import lexical_overlap, parse_date

STANCE_SCORE = {
    "support": 0.8,
    "refute": 1.0,
    "weaken": 0.7,
    "missing": 0.9,
    "uncertain": 0.3,
}


@dataclass
class EvidencePlanner:
    cfg: RetrievalConfig

    def __post_init__(self) -> None:
        self.retrievers = [
            LocalEvidenceRetriever(self.cfg.evidence_store_path),
            KnowledgeGraphRetriever(self.cfg.kg_path),
            MemoryRetriever(self.cfg.memory_path),
        ]
        if self.cfg.use_tavily:
            self.retrievers.append(TavilyWebRetriever(self.cfg.tavily_api_key_env))

    def retrieve(self, post: Post, state: NarrativeState, hypotheses: HypothesisSet) -> list[EvidenceCard]:
        evidence: list[EvidenceCard] = []
        queries = self._build_queries(post, state, hypotheses)
        for round_id in range(max(1, self.cfg.max_rounds)):
            q = queries[round_id % len(queries)]
            for retriever in self.retrievers:
                cards = retriever.retrieve(q, post, state, hypotheses, top_k=self.cfg.top_k)
                for card in cards:
                    card.discriminative_weight = self._score_card(card, q, post, state, hypotheses)
                    if self._temporal_allowed(card, post):
                        evidence.append(card)
        evidence = self._deduplicate(evidence)
        evidence.sort(key=lambda c: c.discriminative_weight, reverse=True)
        return evidence[: self.cfg.top_k]

    def _build_queries(self, post: Post, state: NarrativeState, hypotheses: HypothesisSet) -> list[str]:
        frame = state.frame
        base = state.claim_text()
        queries = [
            base,
            f"{frame.subject} {frame.event} {frame.time} {frame.location}",
            hypotheses.truth[:240],
            hypotheses.deception[:240],
            hypotheses.omission[:240],
        ]
        if state.ocr_text:
            queries.append(state.ocr_text)
        return [q for q in queries if q.strip()] or [post.text]

    def _score_card(self, card: EvidenceCard, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet) -> float:
        rel = lexical_overlap(query, card.text) + lexical_overlap(state.claim_text(), card.text)
        hyp_gain = max(lexical_overlap(h, card.text) for h in hypotheses.as_list())
        stance = STANCE_SCORE.get(card.stance, 0.3)
        return float(hyp_gain + 0.8 * rel + 0.4 * card.reliability + 0.2 * card.freshness + 0.4 * stance)

    def _temporal_allowed(self, card: EvidenceCard, post: Post) -> bool:
        if not self.cfg.temporal_filter:
            return True
        post_time = parse_date((post.metadata or {}).get("timestamp"))
        ev_time = parse_date(card.timestamp)
        if post_time is None or ev_time is None:
            return True
        return ev_time <= post_time

    def _deduplicate(self, evidence: list[EvidenceCard]) -> list[EvidenceCard]:
        seen = set()
        out = []
        for card in evidence:
            key = (card.url or card.source, card.text[:120])
            if key in seen:
                continue
            seen.add(key)
            out.append(card)
        return out


def evidence_quality_features(evidence: list[EvidenceCard], state: NarrativeState) -> list[float]:
    if not evidence:
        return [0.0, 0.0, 0.0, 0.0]
    claim_slots = {"subject", "object", "event", "time", "location"} | set(state.omission_slots)
    covered = set()
    all_text = " ".join(c.text.lower() for c in evidence)
    for slot in claim_slots:
        if slot.lower() in all_text or slot in ("time", "location"):
            # For time/location use raw values if known.
            pass
    if state.frame.time != "unknown" and state.frame.time.lower() in all_text:
        covered.add("time")
    if state.frame.location != "unknown" and state.frame.location.lower() in all_text:
        covered.add("location")
    for slot in state.omission_slots:
        if slot.replace("_", " ") in all_text or slot in all_text:
            covered.add(slot)
    coverage = len(covered) / max(1, len(claim_slots))
    stances = [c.stance for c in evidence]
    conflict = float(("support" in stances) and ("refute" in stances or "weaken" in stances))
    reliability = sum(c.reliability for c in evidence) / len(evidence)
    temporal = sum(c.freshness for c in evidence) / len(evidence)
    return [float(coverage), conflict, float(reliability), float(temporal)]
