from __future__ import annotations

from typing import Callable

from trace_fnd.modules.abstraction import NarrativeRhetoricalAtomizer
from trace_fnd.modules.debate import EvidenceContractDebater
from trace_fnd.modules.encoders import EncoderBundle
from trace_fnd.modules.evidence_planner import EvidencePlanner
from trace_fnd.modules.graph_builder import TemporalRhetoricalEvidenceGraphBuilder
from trace_fnd.modules.hypothesis import CompetingHypothesisGenerator
from trace_fnd.schema import Post, batch_graph_items, BatchGraph


class TraceCollator:
    def __init__(self, encoders: EncoderBundle, planner: EvidencePlanner):
        self.atomizer = NarrativeRhetoricalAtomizer()
        self.hyp_gen = CompetingHypothesisGenerator()
        self.planner = planner
        self.debater = EvidenceContractDebater()
        self.builder = TemporalRhetoricalEvidenceGraphBuilder(encoders)

    def __call__(self, posts: list[Post]) -> BatchGraph:
        items = []
        labels = []
        ids = []
        for post in posts:
            state = self.atomizer.extract(post)
            hypotheses = self.hyp_gen.generate(post, state)
            evidence = self.planner.retrieve(post, state, hypotheses)
            debate = self.debater.debate(evidence, hypotheses)
            graph = self.builder.build(post, state, hypotheses, evidence, debate)
            items.append(graph)
            if post.label is not None:
                labels.append(int(post.label))
            ids.append(post.post_id)
        if labels and len(labels) != len(posts):
            raise ValueError("Partially labeled batch")
        return batch_graph_items(items, labels=labels or None, ids=ids)
