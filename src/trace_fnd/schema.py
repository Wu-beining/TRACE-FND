from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import torch


@dataclass
class Post:
    post_id: str
    text: str
    image_path: str | list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    label: Optional[int] = None  # 1=fake, 0=real


@dataclass
class AtomicClaim:
    claim_id: str
    text: str


@dataclass
class EventFrame:
    subject: str = "unknown"
    object: str = "unknown"
    event: str = "unknown"
    time: str = "unknown"
    location: str = "unknown"
    context: dict[str, Any] = field(default_factory=dict)

    def linearize(self) -> str:
        return (
            f"subject: {self.subject}; object: {self.object}; event: {self.event}; "
            f"time: {self.time}; location: {self.location}; context: {self.context}"
        )


@dataclass
class RhetoricalUnit:
    unit_id: str
    text: str
    relation: str = "elaboration"
    parent_id: Optional[str] = None


@dataclass
class NarrativeState:
    claims: list[AtomicClaim]
    frame: EventFrame
    rhetorical_units: list[RhetoricalUnit]
    intent: dict[str, float]
    omission_slots: list[str]
    ocr_text: str = ""

    def claim_text(self) -> str:
        return " ".join(c.text for c in self.claims)


@dataclass
class HypothesisSet:
    truth: str
    deception: str
    omission: str
    deception_types: dict[str, str] = field(default_factory=dict)

    def as_list(self) -> list[str]:
        return [self.truth, self.deception, self.omission]


@dataclass
class EvidenceCard:
    evidence_id: str
    source: str
    timestamp: str
    modality: str
    text: str
    stance: str = "uncertain"  # support, refute, weaken, missing, uncertain
    reliability: float = 0.5
    freshness: float = 0.5
    discriminative_weight: float = 0.0
    linked_nodes: list[str] = field(default_factory=list)
    url: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def linearize(self) -> str:
        return (
            f"[{self.evidence_id}] source={self.source}; time={self.timestamp}; "
            f"modality={self.modality}; stance={self.stance}; reliability={self.reliability:.2f}; "
            f"freshness={self.freshness:.2f}; text={self.text}"
        )


@dataclass
class DebateTrace:
    affirmative: list[str]
    counter: list[str]
    moderator_notes: list[str]

    def linearize(self) -> str:
        parts = ["Affirmative:"] + self.affirmative + ["Counter:"] + self.counter + ["Moderator:"] + self.moderator_notes
        return "\n".join(parts)


@dataclass
class GraphItem:
    node_features: torch.Tensor           # [N, D]
    edge_index: torch.Tensor              # [2, E]
    rel_ids: torch.Tensor                 # [E]
    node_type_ids: torch.Tensor           # [N]
    hypothesis_features: torch.Tensor     # [3, D]
    base_features: torch.Tensor           # [4D]
    quality_features: torch.Tensor        # [4]
    debate_features: torch.Tensor         # [D]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchGraph:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    rel_ids: torch.Tensor
    node_type_ids: torch.Tensor
    graph_ids: torch.Tensor
    hypothesis_features: torch.Tensor
    base_features: torch.Tensor
    quality_features: torch.Tensor
    debate_features: torch.Tensor
    labels: Optional[torch.Tensor] = None
    ids: list[str] = field(default_factory=list)
    stance_inputs: Optional[torch.Tensor] = None
    stance_labels: Optional[torch.Tensor] = None


def batch_graph_items(items: list[GraphItem], labels: Optional[list[int]] = None, ids: Optional[list[str]] = None) -> BatchGraph:
    node_features = []
    edge_indices = []
    rel_ids = []
    node_type_ids = []
    graph_ids = []
    hypotheses = []
    base = []
    quality = []
    debate = []
    offset = 0
    for gi, item in enumerate(items):
        n = item.node_features.size(0)
        node_features.append(item.node_features)
        node_type_ids.append(item.node_type_ids)
        graph_ids.append(torch.full((n,), gi, dtype=torch.long))
        if item.edge_index.numel() > 0:
            edge_indices.append(item.edge_index + offset)
            rel_ids.append(item.rel_ids)
        hypotheses.append(item.hypothesis_features)
        base.append(item.base_features)
        quality.append(item.quality_features)
        debate.append(item.debate_features)
        offset += n
    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=1)
        rel = torch.cat(rel_ids, dim=0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        rel = torch.zeros((0,), dtype=torch.long)
    y = None if labels is None else torch.tensor(labels, dtype=torch.float32)
    return BatchGraph(
        node_features=torch.cat(node_features, dim=0),
        edge_index=edge_index,
        rel_ids=rel,
        node_type_ids=torch.cat(node_type_ids, dim=0),
        graph_ids=torch.cat(graph_ids, dim=0),
        hypothesis_features=torch.stack(hypotheses, dim=0),
        base_features=torch.stack(base, dim=0),
        quality_features=torch.stack(quality, dim=0),
        debate_features=torch.stack(debate, dim=0),
        labels=y,
        ids=ids or [],
    )
