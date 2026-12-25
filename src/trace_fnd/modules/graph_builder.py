from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from trace_fnd.modules.encoders import EncoderBundle
from trace_fnd.modules.evidence_planner import evidence_quality_features
from trace_fnd.schema import DebateTrace, EvidenceCard, GraphItem, HypothesisSet, NarrativeState, Post

NODE_TYPES = {
    "claim": 0,
    "event_slot": 1,
    "image_region": 2,
    "ocr": 3,
    "rhetoric": 4,
    "intent": 5,
    "omission": 6,
    "evidence": 7,
    "kg": 8,
    "source_time": 9,
}

RELATIONS = {
    "self": 0,
    "claim_event": 1,
    "claim_image": 2,
    "claim_ocr": 3,
    "claim_rhetoric": 4,
    "claim_intent": 5,
    "claim_omission": 6,
    "claim_evidence_entail": 7,
    "claim_evidence_refute": 8,
    "claim_evidence_uncertain": 9,
    "evidence_source": 10,
    "evidence_time": 11,
    "kg_support": 12,
    "same_event": 13,
    "different_event": 14,
    "narrative_similarity": 15,
}

STANCE_TO_REL = {
    "support": "claim_evidence_entail",
    "refute": "claim_evidence_refute",
    "weaken": "claim_evidence_refute",
    "missing": "claim_omission",
    "uncertain": "claim_evidence_uncertain",
}


@dataclass
class TemporalRhetoricalEvidenceGraphBuilder:
    encoders: EncoderBundle

    def build(
        self,
        post: Post,
        state: NarrativeState,
        hypotheses: HypothesisSet,
        evidence: list[EvidenceCard],
        debate: DebateTrace,
        pooled_image: torch.Tensor | None = None,
    ) -> GraphItem:
        node_features: list[torch.Tensor] = []
        node_types: list[int] = []
        node_names: list[str] = []
        edges: list[tuple[int, int, int]] = []

        def add_node(name: str, node_type: str, text: str | None = None) -> int:
            if node_type == "image_region":
                feat = (self.encoders.image.project(pooled_image) if pooled_image is not None
                        else self.encoders.encode_image(post.image_path))
            else:
                feat = self.encoders.encode_text(text or name)
            idx = len(node_features)
            node_features.append(feat.float())
            node_types.append(NODE_TYPES[node_type])
            node_names.append(name)
            return idx

        claim_ids = []
        for c in state.claims:
            claim_ids.append(add_node(c.claim_id, "claim", text=c.text))
        if not claim_ids:
            claim_ids = [add_node("claim_empty", "claim", text=post.text)]

        # Event slots.
        slot_values = {
            "subject": state.frame.subject,
            "object": state.frame.object,
            "event": state.frame.event,
            "time": state.frame.time,
            "location": state.frame.location,
        }
        for slot, val in slot_values.items():
            sid = add_node(f"slot_{slot}", "event_slot", text=f"{slot}: {val}")
            for cid in claim_ids:
                edges.append((cid, sid, RELATIONS["claim_event"]))
                edges.append((sid, cid, RELATIONS["claim_event"]))

        image_id = add_node("image_global", "image_region")
        for cid in claim_ids:
            edges.append((cid, image_id, RELATIONS["claim_image"]))
            edges.append((image_id, cid, RELATIONS["claim_image"]))

        if state.ocr_text:
            oid = add_node("ocr", "ocr", text=state.ocr_text)
            for cid in claim_ids:
                edges.append((cid, oid, RELATIONS["claim_ocr"]))
                edges.append((oid, cid, RELATIONS["claim_ocr"]))

        for unit in state.rhetorical_units:
            rid = add_node(f"rhet_{unit.unit_id}", "rhetoric", text=f"{unit.relation}: {unit.text}")
            for cid in claim_ids:
                edges.append((cid, rid, RELATIONS["claim_rhetoric"]))
                edges.append((rid, cid, RELATIONS["claim_rhetoric"]))

        for key, score in state.intent.items():
            if score > 0:
                iid = add_node(f"intent_{key}", "intent", text=f"intent {key} score {score:.2f}")
                for cid in claim_ids:
                    edges.append((cid, iid, RELATIONS["claim_intent"]))
                    edges.append((iid, cid, RELATIONS["claim_intent"]))

        for slot in state.omission_slots:
            oid = add_node(f"omit_{slot}", "omission", text=f"missing information slot: {slot}")
            for cid in claim_ids:
                edges.append((cid, oid, RELATIONS["claim_omission"]))
                edges.append((oid, cid, RELATIONS["claim_omission"]))

        for e in evidence:
            if e.modality == "kg":
                etype = "kg"
            else:
                etype = "evidence"
            eid = add_node(e.evidence_id, etype, text=e.linearize())
            rel = RELATIONS[STANCE_TO_REL.get(e.stance, "claim_evidence_uncertain")]
            for cid in claim_ids:
                edges.append((cid, eid, rel))
                edges.append((eid, cid, rel))
            stid = add_node(f"source_{e.evidence_id}", "source_time", text=f"source {e.source}; time {e.timestamp}; url {e.url}")
            edges.append((eid, stid, RELATIONS["evidence_source"]))
            edges.append((stid, eid, RELATIONS["evidence_source"]))

        # Self-loops stabilize graph propagation.
        for i in range(len(node_features)):
            edges.append((i, i, RELATIONS["self"]))

        x = torch.stack(node_features, dim=0)
        if edges:
            edge_index = torch.tensor([[s for s, _, _ in edges], [t for _, t, _ in edges]], dtype=torch.long)
            rel_ids = torch.tensor([r for _, _, r in edges], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            rel_ids = torch.zeros((0,), dtype=torch.long)

        h_text = self.encoders.encode_text(post.text)
        h_img = node_features[image_id]
        h_claim = self.encoders.encode_text(state.claim_text())
        h_frame = self.encoders.encode_text(state.frame.linearize())
        base_features = torch.cat([h_text, h_img, h_claim, h_frame], dim=-1).float()
        hypothesis_features = self.encoders.encode_text(hypotheses.as_list()).float()
        debate_features = self.encoders.encode_text(debate.linearize()).float()
        quality_features = torch.tensor(evidence_quality_features(evidence, state, post), dtype=torch.float32)
        return GraphItem(
            node_features=x,
            edge_index=edge_index,
            rel_ids=rel_ids,
            node_type_ids=torch.tensor(node_types, dtype=torch.long),
            hypothesis_features=hypothesis_features,
            base_features=base_features,
            quality_features=quality_features,
            debate_features=debate_features,
            metadata={"node_names": node_names, "num_evidence": len(evidence)},
        )
