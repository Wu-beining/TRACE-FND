from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch

from trace_fnd.config import Config, load_config
from trace_fnd.modules.abstraction import NarrativeRhetoricalAtomizer
from trace_fnd.modules.debate import EvidenceContractDebater
from trace_fnd.modules.encoders import EncoderBundle
from trace_fnd.modules.evidence_planner import EvidencePlanner
from trace_fnd.modules.graph_builder import TemporalRhetoricalEvidenceGraphBuilder
from trace_fnd.modules.hypothesis import CompetingHypothesisGenerator
from trace_fnd.modules.model import TraceFNDModel
from trace_fnd.schema import Post, batch_graph_items, EvidenceCard
from trace_fnd.utils.seed import auto_device
from trace_fnd.utils.metrics import calibrated_probabilities


class TraceFNDPipeline:
    def __init__(self, cfg: Config, checkpoint: Optional[str] = None, device: str = "auto"):
        if not checkpoint:
            raise ValueError("Prediction requires a checkpoint")
        self.cfg = cfg
        self.device = auto_device(device)
        self.encoders = EncoderBundle(cfg.encoders)
        self.atomizer = NarrativeRhetoricalAtomizer()
        self.hyp_gen = CompetingHypothesisGenerator()
        self.planner = EvidencePlanner(cfg.retrieval)
        self.debater = EvidenceContractDebater()
        self.builder = TemporalRhetoricalEvidenceGraphBuilder(self.encoders)
        self.model = TraceFNDModel(cfg.encoders, cfg.model).to(self.device)
        self.model.eval()
        self.load_checkpoint(checkpoint)

    @classmethod
    def from_config(cls, config_path: str, checkpoint: Optional[str] = None, device: str = "auto") -> "TraceFNDPipeline":
        return cls(load_config(config_path), checkpoint=checkpoint, device=device)

    def load_checkpoint(self, checkpoint: str) -> None:
        state = torch.load(checkpoint, map_location=self.device)
        if "model" in state:
            state = state["model"]
        self.model.load_state_dict(state, strict=True)

    @torch.no_grad()
    def predict(self, post: Post, threshold: Optional[float] = None) -> dict[str, Any]:
        threshold = self.cfg.inference.threshold if threshold is None else threshold
        state = self.atomizer.extract(post)
        hypotheses = self.hyp_gen.generate(post, state)
        evidence = self.planner.retrieve(post, state, hypotheses)
        debate = self.debater.debate(evidence, hypotheses)
        graph = self.builder.build(post, state, hypotheses, evidence, debate)
        batch = batch_graph_items([graph], ids=[post.post_id])
        batch = move_batch_to_device(batch, self.device)
        out = self.model(batch)
        temperature = self.cfg.inference.temperature
        prob = float(calibrated_probabilities(out["logits"].item(), temperature))
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")
        label = "fake" if prob > threshold else "real"
        explanation = self._explain(label, prob, state, hypotheses, evidence, out)
        return {
            "id": post.post_id,
            "label": label,
            "fake_probability": prob,
            "threshold": threshold,
            "temperature": temperature,
            "uncertainty": float(out["uncertainty"].cpu().item()),
            "hypothesis_scores": {
                "truth": float(out["hypothesis_scores"][0, 0].cpu().item()),
                "deception": float(out["hypothesis_scores"][0, 1].cpu().item()),
                "omission": float(out["hypothesis_scores"][0, 2].cpu().item()),
            },
            "claims": [c.text for c in state.claims],
            "event_frame": state.frame.__dict__,
            "omission_slots": state.omission_slots,
            "evidence": [e.__dict__ for e in evidence[: self.cfg.inference.evidence_top_k]],
            "explanation": explanation,
        }

    def _explain(self, label: str, prob: float, state, hypotheses, evidence: list[EvidenceCard], out: dict[str, torch.Tensor]) -> str:
        top = evidence[: self.cfg.inference.evidence_top_k]
        evidence_lines = "\n".join([f"- {e.evidence_id} ({e.stance}, {e.source}): {e.text[:220]}" for e in top]) or "- No external evidence was retrieved."
        slots = ", ".join(state.omission_slots) if state.omission_slots else "none"
        scores = out["hypothesis_scores"][0].detach().cpu().tolist()
        return (
            f"Verdict: {label} (fake probability={prob:.3f}).\n"
            f"Core claim(s): {state.claim_text()}\n"
            f"Hypothesis scores: truth={scores[0]:.3f}, deception={scores[1]:.3f}, omission={scores[2]:.3f}.\n"
            f"Potential missing slots: {slots}.\n"
            f"Key evidence cards:\n{evidence_lines}\n"
            "The verdict is produced by comparing truth, deception, and omission hypotheses over the temporal-rhetorical evidence graph."
        )


def move_batch_to_device(batch, device: torch.device):
    for name in [
        "node_features",
        "edge_index",
        "rel_ids",
        "node_type_ids",
        "graph_ids",
        "hypothesis_features",
        "base_features",
        "quality_features",
        "debate_features",
        "labels",
    ]:
        value = getattr(batch, name, None)
        if value is not None:
            setattr(batch, name, value.to(device))
    return batch
