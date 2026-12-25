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
from trace_fnd.modules.ranking import leakage, rank
from trace_fnd.utils.text import lexical_overlap, parse_date


@dataclass
class EvidencePlanner:
    cfg: RetrievalConfig
    split: str = "infer"

    def bind(self, encoders, model, agents):
        self.encoders = encoders
        self.head = model.stance_head if self.cfg.stance_mode == "learned" else None
        self.agents = agents

    def __post_init__(self) -> None:
        if self.cfg.replay_only and not self.cfg.cache_dir:
            raise ValueError("Replay requires cache_dir")
        if self.cfg.stance_mode not in {"provided", "learned"}:
            raise ValueError("Expected provided or learned stance mode")
        if self.cfg.max_rounds < 1 or self.cfg.top_k < 1 or (self.cfg.student and not 0 < self.cfg.student_top_k <= self.cfg.top_k):
            raise ValueError("Invalid round or student evidence budget")
        self.stats = Counter()
        self.retrievers = [] if self.cfg.replay_only else [
            LocalEvidenceRetriever(self.cfg.evidence_store_path),
            KnowledgeGraphRetriever(self.cfg.kg_path),
            MemoryRetriever(self.cfg.memory_path),
        ]
        if self.cfg.use_tavily and not self.cfg.replay_only:
            self.retrievers.append(TavilyWebRetriever(self.cfg.tavily_api_key_env))

    def retrieve(self, post: Post, state: NarrativeState, hypotheses: HypothesisSet, image=None, supervise=False) -> list[EvidenceCard]:
        queries = self._build_queries(post, state, hypotheses)
        rounds = [queries[i % len(queries)] for i in range(max(1, self.cfg.max_rounds))]
        path = None
        if self.cfg.cache_dir:
            settings = asdict(self.cfg)
            for key in ("cache_dir", "replay_only", "student", "student_top_k", "top_k"):
                settings.pop(key)
            for key in ("qwen_url", "qwen_model", "nli_path", "agent_cache", "stance_mode"):
                settings.pop(key)
            identity = ["raw-v2", post.post_id, post.metadata.get("timestamp"), rounds, asdict(state),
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
        safe = [c for c in evidence if not leakage(c, self.cfg.blocked_domains)]
        ranked, self.pairs = rank(safe, post, state, hypotheses, self.encoders, self.head, self.agents,
                                  supervise, self.cfg.top_k, image)
        return ranked

    def _candidates(self, post, state, hypotheses, rounds):
        evidence, events, counts = [], [], Counter()
        post_time = parse_date(post.metadata.get("timestamp"))
        limits = {"text": self.cfg.text_candidates, "visual": self.cfg.visual_candidates,
                  "kg": self.cfg.kg_candidates}
        seen = set()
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
                    key = " ".join(card.text.casefold().split())
                    if leakage(card, self.cfg.blocked_domains):
                        exclude = "leakage"
                    elif self.cfg.temporal_filter and status == "future":
                        exclude = "future"
                    elif key in seen:
                        exclude = "duplicate"
                    else:
                        exclude = None
                    counts["candidates"] += 1
                    counts[status] += 1
                    counts[f"source:{card.source}"] += 1
                    if self.cfg.cache_dir:
                        events.append({"round": index + 1, "rank": rank, "source": card.source,
                                       "id": card.evidence_id, "url": card.url, "publication_time": card.timestamp,
                                       "content_hash": sha256(card.text.encode()).hexdigest(),
                                       "temporal_status": status, "exclusion_reason": exclude})
                    if exclude:
                        counts[f"excluded_{exclude}"] += 1
                        continue
                    weight = 0.25 if self.cfg.temporal_filter and status == "unresolved" else 1.0
                    seen.add(key)
                    target = ("claim", "deception", "omission")[index % 3]
                    card.metadata.update(temporal_status=status, temporal_weight=weight, target=target, round=index)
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
        return [state.claim_text() or post.text, hypotheses.deception, hypotheses.omission]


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
