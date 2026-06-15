from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

from trace_fnd.schema import EvidenceCard, HypothesisSet, NarrativeState, Post
from trace_fnd.utils.io import read_jsonl
from trace_fnd.utils.text import lexical_overlap, parse_date


class Retriever(Protocol):
    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int) -> list[EvidenceCard]:
        ...


@dataclass
class LocalEvidenceRetriever:
    evidence_path: str

    def __post_init__(self) -> None:
        self.rows = read_jsonl(self.evidence_path)

    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int = 5) -> list[EvidenceCard]:
        scored: list[tuple[float, dict]] = []
        for row in self.rows:
            text = str(row.get("text", ""))
            score = lexical_overlap(query, text) + 0.5 * lexical_overlap(state.claim_text(), text)
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        cards: list[EvidenceCard] = []
        for rank, (score, row) in enumerate(scored[:top_k]):
            cards.append(
                EvidenceCard(
                    evidence_id=str(row.get("id", f"local_{rank}")),
                    source=str(row.get("source", "local")),
                    timestamp=str(row.get("timestamp", "")),
                    modality=str(row.get("modality", "text")),
                    text=str(row.get("text", "")),
                    stance=str(row.get("stance", "uncertain")),
                    reliability=float(row.get("reliability", 0.6)),
                    freshness=float(row.get("freshness", 0.5)),
                    discriminative_weight=float(score),
                    url=str(row.get("url", "")),
                    metadata={"retriever": "local"},
                )
            )
        return cards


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

    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int = 5) -> list[EvidenceCard]:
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

    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int = 5) -> list[EvidenceCard]:
        scored = []
        for row in self.rows:
            if str(row.get("id", "")) == post.post_id:
                continue
            text = str(row.get("text", ""))
            score = lexical_overlap(query, text) + lexical_overlap(state.claim_text(), text)
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        cards = []
        for rank, (score, row) in enumerate(scored[:top_k]):
            label = row.get("label", None)
            stance = "refute" if label == 1 else "support" if label == 0 else "uncertain"
            cards.append(
                EvidenceCard(
                    evidence_id=f"memory_{row.get('id', rank)}",
                    source="narrative_memory",
                    timestamp=str(row.get("metadata", {}).get("timestamp", "")),
                    modality="memory",
                    text=f"Similar historical narrative: {row.get('text', '')}",
                    stance=stance,
                    reliability=0.55,
                    freshness=0.4,
                    discriminative_weight=float(score),
                    metadata={"retriever": "memory", "original_id": row.get("id", "")},
                )
            )
        return cards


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

    def retrieve(self, query: str, post: Post, state: NarrativeState, hypotheses: HypothesisSet, top_k: int = 5) -> list[EvidenceCard]:
        if self.client is None:
            return []
        try:
            response = self.client.search(query=query, max_results=min(top_k, 10), include_answer=False)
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
