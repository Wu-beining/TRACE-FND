from __future__ import annotations

import torch

from trace_fnd.modules.agents import FrozenAgents
from trace_fnd.modules.debate import EvidenceContractDebater
from trace_fnd.modules.graph_builder import TemporalRhetoricalEvidenceGraphBuilder
from trace_fnd.schema import Post, batch_graph_items


class TraceCollator:
    def __init__(self, encoders, planner, model=None, *, train=False, distill=False):
        self.agents = FrozenAgents(planner.cfg, planner.split)
        if planner.cfg.stance_mode == "learned" and model is None:
            raise ValueError("Learned stances require a model")
        self.planner = planner
        self.planner.bind(encoders, model, self.agents)
        self.debater = EvidenceContractDebater()
        self.builder = TemporalRhetoricalEvidenceGraphBuilder(encoders)
        self.distill = distill
        self.supervise = train and not distill and planner.cfg.stance_mode == "learned"

    def prepare(self, post):
        state, hypotheses = self.agents.parse(post)
        image = self.builder.encoders.image.pooled(post.image_path)
        cards = self.planner.retrieve(post, state, hypotheses, image, self.supervise)

        def build(selected):
            debate = self.debater.debate(selected, hypotheses)
            return self.builder.build(post, state, hypotheses, selected, debate, image)

        teacher_graph = build(cards) if self.distill else None
        if self.planner.cfg.student:
            cards = cards[:self.planner.cfg.student_top_k]
        return build(cards), teacher_graph, state, hypotheses, cards

    def __call__(self, posts: list[Post]):
        items, teachers, pairs = [], [], []
        labels = [int(p.label) for p in posts if p.label is not None]
        if labels and len(labels) != len(posts):
            raise ValueError("Partially labeled batch")
        ids = [p.post_id for p in posts]
        for post in posts:
            graph, teacher_graph, *_ = self.prepare(post)
            items.append(graph)
            pairs.extend(self.planner.pairs)
            if teacher_graph is not None:
                teachers.append(teacher_graph)
        batch = batch_graph_items(items, labels=labels or None, ids=ids)
        if pairs:
            inputs, targets = zip(*pairs)
            batch.stance_inputs = torch.stack(inputs)
            batch.stance_labels = torch.tensor(targets, dtype=torch.long)
        if self.distill:
            return batch, batch_graph_items(teachers, ids=ids)
        return batch
