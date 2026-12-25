from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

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
    split: str = "infer"

    def __post_init__(self) -> None:
        if self.cfg.replay_only and not self.cfg.cache_dir:
            raise ValueError("Replay requires cache_dir")
        self.stats = Counter()
        self.retrievers = [] if self.cfg.replay_only else [
            LocalEvidenceRetriever(self.cfg.evidence_store_path),
            KnowledgeGraphRetriever(self.cfg.kg_path),
            MemoryRetriever(self.cfg.memory_path),
        ]
        if self.cfg.use_tavily and not self.cfg.replay_only:
            self.retrievers.append(TavilyWebRetriever(self.cfg.tavily_api_key_env))

    def retrieve(self, post: Post, state: NarrativeState, hypotheses: HypothesisSet) -> list[EvidenceCard]:
        queries = self._build_queries(post, state, hypotheses)
        rounds = [queries[i % len(queries)] for i in range(max(1, self.cfg.max_rounds))]
        path = None
        if self.cfg.cache_dir:
            settings = asdict(self.cfg)
            for key in ("cache_dir", "replay_only", "student", "student_top_k", "top_k"):
                settings.pop(key)
            identity = [post.post_id, post.metadata.get("timestamp"), rounds, asdict(state),
                        asdict(hypotheses), settings]
            digest = sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
            path = Path(self.cfg.cache_dir) / self.split / f"{digest}.json"
        if path and (path.exists() or self.cfg.replay_only):
            record = json.loads(path.read_text(encoding="utf-8"))
            evidence = [EvidenceCard(**row) for row in record["candidates"]]
            self.stats.update(record["counts"])
        else:
            evidence, events, counts = self._candidates(post, state, hypotheses, rounds)
            self.stats.update(counts)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                record = {"sample_id": post.post_id, "snapshot": self.cfg.retrieval_snapshot,
                          "retrieval_time": datetime.now(timezone.utc).isoformat(),
                          "queries": rounds, "events": events, "counts": counts,
                          "candidates": [asdict(card) for card in evidence]}
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
                    json.dump(record, f, ensure_ascii=False)
                Path(f.name).replace(path)
        evidence.sort(key=lambda c: c.discriminative_weight, reverse=True)
        limit = self.cfg.student_top_k if self.cfg.student else self.cfg.top_k
        return self._deduplicate(evidence)[:limit]

    def _candidates(self, post, state, hypotheses, rounds):
        evidence, events, counts = [], [], Counter()
        post_time = parse_date(post.metadata.get("timestamp"))
        limits = {"text": self.cfg.text_candidates, "visual": self.cfg.visual_candidates,
                  "kg": self.cfg.kg_candidates}
        for index, query in enumerate(rounds):
            pool = {key: [] for key in limits}
            for retriever in self.retrievers:
                k = self.cfg.kg_candidates if isinstance(retriever, KnowledgeGraphRetriever) else None
                cards = retriever.retrieve(query, post, state, hypotheses, top_k=k)
                accepted = Counter()
                for rank, card in enumerate(cards, 1):
                    kind = "visual" if card.modality in {"image", "visual"} else "kg" if card.modality == "kg" else "text"
                    if accepted[kind] >= limits[kind]:
                        if not isinstance(retriever, LocalEvidenceRetriever):
                            break
                        continue
                    stamp = parse_date(card.timestamp)
                    status = "unresolved" if stamp is None or post_time is None else "future" if stamp > post_time else "valid"
                    exclude = self.cfg.temporal_filter and status == "future"
                    counts["candidates"] += 1
                    counts[status] += 1
                    counts[f"source:{card.source}"] += 1
                    if self.cfg.cache_dir:
                        events.append({"round": index + 1, "rank": rank, "source": card.source,
                                       "id": card.evidence_id, "url": card.url, "publication_time": card.timestamp,
                                       "content_hash": sha256(card.text.encode()).hexdigest(),
                                       "temporal_status": status, "exclusion_reason": "future" if exclude else None})
                    if exclude:
                        counts["excluded_future"] += 1
                        continue
                    weight = 0.25 if self.cfg.temporal_filter and status == "unresolved" else 1.0
                    card.metadata.update(temporal_status=status, temporal_weight=weight)
                    card.discriminative_weight = weight * self._score_card(card, query, post, state, hypotheses)
                    pool[kind].append(card)
                    accepted[kind] += 1
            for kind, cards in pool.items():
                cards.sort(key=lambda c: c.discriminative_weight, reverse=True)
                evidence.extend(cards[:limits[kind]])
        return evidence, events, counts

    def summary(self):
        total = max(1, self.stats["candidates"])
        return {**self.stats, "future_exclusion_rate": self.stats["excluded_future"] / total,
                "unresolved_rate": self.stats["unresolved"] / total}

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


def evidence_quality_features(evidence: list[EvidenceCard], state: NarrativeState, post: Post | None = None) -> list[float]:
    if not evidence:
        return [0.0, 0.0, 0.0, 0.0]
    slots = {"subject", "object", "event", "time", "location"}
    required = slots | set(state.omission_slots)
    covered = set()
    for card in evidence:
        text = card.text.casefold()
        covered.update(required.intersection(card.metadata.get("covered_slots", [])))
        for slot in slots:
            value = getattr(state.frame, slot).strip().casefold()
            if value and value != "unknown" and value in text:
                covered.add(slot)
        for slot in state.omission_slots:
            if slot.replace("_", " ") in text or slot in text:
                covered.add(slot)
    support = [card for card in evidence if card.stance == "support"]
    refute = [card for card in evidence if card.stance == "refute"]
    conflict = any(
        set(a.linked_nodes).intersection(b.linked_nodes) if a.linked_nodes and b.linked_nodes
        else lexical_overlap(a.text, b.text) >= 0.5
        for a in support for b in refute
    )
    post_time = parse_date(post.metadata.get("timestamp")) if post else None
    times = [t for card in evidence if (t := parse_date(card.timestamp)) is not None]
    temporal = sum(t <= post_time for t in times) / max(1, len(times)) if post_time else 0.0
    reliability = sum(c.reliability for c in evidence) / len(evidence)
    return [len(covered) / len(required), float(conflict), float(reliability), temporal]
