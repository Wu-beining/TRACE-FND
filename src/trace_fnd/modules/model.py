from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from trace_fnd.config import EncoderConfig, ModelConfig
from trace_fnd.schema import BatchGraph
from trace_fnd.modules.graph_model import HypothesisAttentionPool, RelationAwareGraphEncoder


class TraceFNDModel(nn.Module):
    def __init__(self, enc_cfg: EncoderConfig, model_cfg: ModelConfig):
        super().__init__()
        dim = enc_cfg.embedding_dim
        hidden = model_cfg.hidden_dim
        self.input_proj = nn.Linear(dim, hidden) if dim != hidden else nn.Identity()
        self.hyp_proj = nn.Linear(dim, hidden) if dim != hidden else nn.Identity()
        self.debate_proj = nn.Linear(dim, hidden)
        self.stance_head = nn.Linear(4 * dim, 3)
        self.noise_std = model_cfg.noise_std
        if self.noise_std < 0:
            raise ValueError("noise_std must be nonnegative")
        self.base_proj = nn.Sequential(
            nn.Linear(dim * 4, hidden),
            nn.ReLU(),
            nn.Dropout(model_cfg.dropout),
        )
        self.graph_encoder = RelationAwareGraphEncoder(
            dim=hidden,
            num_layers=model_cfg.num_graph_layers,
            num_relations=model_cfg.num_relations,
            num_bases=model_cfg.num_bases,
            dropout=model_cfg.dropout,
        )
        self.pool = HypothesisAttentionPool(hidden)
        self.hyp_score = nn.Linear(hidden * 2, 1)
        judge_in = hidden + hidden * 3 + 3 + hidden + model_cfg.q_dim + 1
        self.judge = nn.Sequential(
            nn.Linear(judge_in, hidden),
            nn.ReLU(),
            nn.Dropout(model_cfg.dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(model_cfg.dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.beta_conflict = nn.Parameter(torch.tensor(0.0))
        self.beta_coverage = nn.Parameter(torch.tensor(0.0))

    def forward(self, batch: BatchGraph) -> dict[str, torch.Tensor]:
        x = self.input_proj(batch.node_features)
        hyp = self.hyp_proj(batch.hypothesis_features)
        debate = self.debate_proj(batch.debate_features)
        base = self.base_proj(batch.base_features)
        node_h = self.graph_encoder(x, batch.edge_index, batch.rel_ids)
        g = self.pool(node_h, batch.graph_ids, hyp)  # [B, 3, H]
        bsz = g.size(0)
        hyp_cat = torch.cat([g, hyp], dim=-1)
        hyp_scores = self.hyp_score(hyp_cat).squeeze(-1)  # [B, 3]
        hyp_prob = torch.softmax(hyp_scores, dim=-1)
        entropy = -(hyp_prob * (hyp_prob.clamp_min(1e-8).log())).sum(dim=-1, keepdim=True)
        conflict = batch.quality_features[:, 1:2]
        coverage = batch.quality_features[:, 0:1]
        uncertainty = (entropy / math.log(3) + F.softplus(self.beta_conflict) * conflict
                       + F.softplus(self.beta_coverage) * (1 - coverage))
        z = torch.cat([
            base,
            g.reshape(bsz, -1),
            hyp_scores,
            debate,
            batch.quality_features,
            uncertainty,
        ], dim=-1)
        if self.training and self.noise_std:
            z = z + self.noise_std * torch.randn_like(z)
        logits = self.judge(z).squeeze(-1)
        result = {
            "logits": logits,
            "prob": torch.sigmoid(logits),
            "hypothesis_scores": hyp_scores,
            "uncertainty": uncertainty.squeeze(-1),
            "graph_repr": g,
        }
        if batch.stance_inputs is not None:
            result["stance_logits"] = self.stance_head(batch.stance_inputs)
        return result


def load_model(cfg, checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if "model_config" in state:
        qwen_model = cfg.retrieval.qwen_model if cfg.retrieval.qwen_url else None
        if qwen_model != state.get("qwen_model"):
            raise ValueError("Use the checkpoint's matching Qwen configuration")
        cfg.model = ModelConfig(**state["model_config"])
        cfg.retrieval.student = state["student"]
        cfg.retrieval.stance_mode = state["stance_mode"]
        if state["encoder_config"] != vars(cfg.encoders):
            raise ValueError("Checkpoint and encoder configurations differ")
    model = TraceFNDModel(cfg.encoders, cfg.model).to(device)
    model.load_state_dict(state.get("model", state), strict=True)
    return model.eval(), state.get("seed")
