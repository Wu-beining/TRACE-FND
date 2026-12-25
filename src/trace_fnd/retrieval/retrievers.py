from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol
from uuid import NAMESPACE_URL, uuid5

from trace_fnd.schema import EvidenceCard, HypothesisSet, NarrativeState, Post
from trace_fnd.utils.io import read_jsonl
from trace_fnd.utils.text import lexical_overlap


class Retriever(Protocol):
    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int | None) -> Iterable[EvidenceCard]:
        ...


@dataclass
class LocalEvidenceRetriever:
    evidence_path: str

    def __post_init__(self) -> None:
        self.rows = read_jsonl(self.evidence_path)

    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int | None = 5) -> Iterable[EvidenceCard]:
        scored: list[tuple[float, dict]] = []
        for row in self.rows:
            text = str(row.get("text", ""))
            score = lexical_overlap(query, text) + 0.5 * lexical_overlap(state.claim_text(), text)
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        cards = (
            EvidenceCard(
                evidence_id=str(row.get("id", f"local_{_stable_suffix(row.get('source'), row.get('text'))}")),
                source=str(row.get("source", "local")),
                timestamp=str(row.get("timestamp", "")),
                modality=str(row.get("modality", "text")),
                text=str(row.get("text", "")),
                stance=str(row.get("stance", "uncertain")),
                reliability=float(row.get("reliability", 0.6)),
                freshness=float(row.get("freshness", 0.5)),
                discriminative_weight=float(score),
                url=str(row.get("url", "")),
                linked_nodes=list(row.get("linked_nodes") or []),
                metadata={"retriever": "local", "covered_slots": row.get("covered_slots") or [],
                          "leakage_risk": any(row.get(k) for k in ("leakage_risk", "label_revealing",
                                               "copied_annotation", "benchmark_page", "exposes_split")),
                          "trust_components": row.get("trust_components"),
                          "stance_probs": row.get("stance_probs")},
            )
            for rank, (score, row) in enumerate(scored[:top_k])
        )
        return cards if top_k is None else list(cards)


@dataclass
class KnowledgeGraphRetriever:
    kg_path: str

    def __post_init__(self) -> None:
        self.triples: list[tuple[str, str, str]] = []
        path = Path(self.kg_path)
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 3:
                        self.triples.append((parts[0], parts[1], parts[2]))

    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int | None = 5) -> list[EvidenceCard]:
        scored: list[tuple[float, tuple[str, str, str]]] = []
        for triple in self.triples:
            text = " ".join(triple)
            score = lexical_overlap(query, text) + lexical_overlap(state.frame.linearize(), text)
            if score > 0:
                scored.append((score, triple))
        scored.sort(key=lambda x: x[0], reverse=True)
        cards = []
        for rank, (score, (s, r, o)) in enumerate(scored[:top_k]):
            cards.append(
                EvidenceCard(
                    evidence_id=f"kg_{rank}_{_stable_suffix(s, r, o)}",
                    source="local_kg",
                    timestamp="",
                    modality="kg",
                    text=f"({s}, {r}, {o})",
                    stance="uncertain",
                    reliability=0.7,
                    freshness=0.5,
                    discriminative_weight=float(score),
                    metadata={"subject": s, "relation": r, "object": o, "retriever": "kg"},
                )
            )
        return cards


@dataclass
class MemoryRetriever:
    memory_path: str

    def __post_init__(self) -> None:
        self.rows = read_jsonl(self.memory_path)

    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int | None = 5) -> Iterable[EvidenceCard]:
        scored = []
        for row in self.rows:
            if str(row.get("id", "")) == post.post_id:
                continue
            text = str(row.get("text", ""))
            score = lexical_overlap(query, text) + lexical_overlap(state.claim_text(), text)
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        cards = (
            EvidenceCard(
                evidence_id=f"memory_{row.get('id', rank)}",
                source="narrative_memory",
                timestamp=str((row.get("metadata") or {}).get("timestamp", "")),
                modality="memory",
                text=f"Similar historical narrative: {row.get('text', '')}",
                stance="uncertain",
                reliability=0.55,
                freshness=0.4,
                discriminative_weight=float(score),
                metadata={"retriever": "memory", "original_id": row.get("id", "")},
            )
            for rank, (score, row) in enumerate(scored[:top_k])
        )
        return cards if top_k is None else list(cards)


@dataclass
class TavilyWebRetriever:
    api_key_env: str = "TAVILY_API_KEY"

    def __post_init__(self) -> None:
        self.api_key = os.getenv(self.api_key_env, "")
        self.client = None
        if self.api_key:
            try:
                from tavily import TavilyClient
                self.client = TavilyClient(api_key=self.api_key)
            except Exception:
                self.client = None

    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int | None = 5) -> list[EvidenceCard]:
        if self.client is None:
            return []
        try:
            response = self.client.search(query=query, max_results=min(top_k or 10, 10), include_answer=False)
            results = response.get("results", []) if isinstance(response, dict) else []
        except Exception:
            return []
        cards: list[EvidenceCard] = []
        for rank, item in enumerate(results[:top_k]):
            content = item.get("content", "") or item.get("snippet", "") or item.get("title", "")
            cards.append(
                EvidenceCard(
                    evidence_id=f"web_{rank}_{_stable_suffix(item.get('url', ''))}",
                    source=item.get("title", "web"),
                    timestamp=item.get("published_date", ""),
                    modality="text",
                    text=content,
                    stance="uncertain",
                    reliability=float(item.get("score", 0.6)),
                    freshness=0.7,
                    discriminative_weight=float(item.get("score", 0.0)),
                    url=item.get("url", ""),
                    metadata={"retriever": "tavily"},
                )
            )
        return cards


def _stable_suffix(*parts: object) -> str:
    key = "\t".join(str(part) for part in parts)
    return uuid5(NAMESPACE_URL, key).hex[:8]
