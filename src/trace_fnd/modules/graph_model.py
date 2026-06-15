from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class RelationAwareGraphLayer(nn.Module):
    def __init__(self, dim: int, num_relations: int, num_bases: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_relations = num_relations
        # A lightweight relation-aware layer. It uses a shared message transform
        # plus relation gates. This is much faster on CPU than per-edge full
        # relation matrices and is sufficient for the project scaffold.
        self.msg_linear = nn.Linear(dim, dim)
        self.self_linear = nn.Linear(dim, dim)
        self.rel_gate = nn.Embedding(num_relations, dim)
        self.rel_bias = nn.Embedding(num_relations, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.msg_linear.weight)
        nn.init.zeros_(self.msg_linear.bias)
        nn.init.xavier_uniform_(self.self_linear.weight)
        nn.init.zeros_(self.self_linear.bias)
        nn.init.normal_(self.rel_gate.weight, std=0.02)
        nn.init.normal_(self.rel_bias.weight, std=0.02)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, rel_ids: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(F.relu(self.self_linear(x)))
        src, dst = edge_index[0], edge_index[1]
        msg = self.msg_linear(x[src])
        msg = msg * torch.sigmoid(self.rel_gate(rel_ids)) + self.rel_bias(rel_ids)
        out = torch.zeros_like(x)
        out.index_add_(0, dst, msg)
        deg = torch.zeros(x.size(0), device=x.device).index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        out = out / deg.clamp_min(1.0).unsqueeze(-1)
        h = self.self_linear(x) + out
        h = self.dropout(F.relu(h))
        return self.norm(x + h)


class RelationAwareGraphEncoder(nn.Module):
    def __init__(self, dim: int, num_layers: int, num_relations: int, num_bases: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList([
            RelationAwareGraphLayer(dim, num_relations, num_bases, dropout) for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, rel_ids: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index, rel_ids)
        return x


class HypothesisAttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def forward(self, node_h: torch.Tensor, graph_ids: torch.Tensor, hyp: torch.Tensor) -> torch.Tensor:
        # hyp: [B, 3, D]. output [B, 3, D]
        bsz = hyp.size(0)
        out = []
        q_all = self.query(hyp)
        k_all = self.key(node_h)
        v_all = self.value(node_h)
        for b in range(bsz):
            mask = graph_ids == b
            if not torch.any(mask):
                out.append(torch.zeros_like(hyp[b]))
                continue
            k = k_all[mask]  # [N, D]
            v = v_all[mask]
            qb = q_all[b]    # [3, D]
            scores = torch.matmul(qb, k.t()) / (k.size(-1) ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            out.append(torch.matmul(attn, v))
        return torch.stack(out, dim=0)
