from __future__ import annotations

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
        self.debate_proj = nn.Linear(dim, hidden) if dim != hidden else nn.Identity()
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
        self.beta_conflict = nn.Parameter(torch.tensor(1.0))
        self.beta_coverage = nn.Parameter(torch.tensor(1.0))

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
        uncertainty = entropy + self.beta_conflict.abs() * conflict - self.beta_coverage.abs() * coverage
        z = torch.cat([
            base,
            g.reshape(bsz, -1),
            hyp_scores,
            debate,
            batch.quality_features,
            uncertainty,
        ], dim=-1)
        logits = self.judge(z).squeeze(-1)
        return {
            "logits": logits,
            "prob": torch.sigmoid(logits),
            "hypothesis_scores": hyp_scores,
            "uncertainty": uncertainty.squeeze(-1),
            "graph_repr": g,
        }
