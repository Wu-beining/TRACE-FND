from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from trace_fnd.config import load_config
from trace_fnd.data.dataset import TraceFNDDataset
from trace_fnd.data.collate import TraceCollator
from trace_fnd.modules.encoders import EncoderBundle
from trace_fnd.modules.evidence_planner import EvidencePlanner
from trace_fnd.modules.model import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--output", default="outputs/precomputed_graphs.pkl")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    cfg = load_config(args.config)
    path = {"train": cfg.data.train_path, "val": cfg.data.val_path, "test": cfg.data.test_path}[args.split]
    dataset = TraceFNDDataset(path, cfg.data, args.split)
    model = load_model(cfg, args.checkpoint, "cpu")[0] if args.checkpoint else None
    collator = TraceCollator(EncoderBundle(cfg.encoders), EvidencePlanner(cfg.retrieval, args.split), model)
    rows = []
    for post in dataset:
        graph = collator.prepare(post)[0]
        rows.append((post.post_id, post.label, graph))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(rows, f)
    print(f"Saved {len(rows)} graphs to {args.output}")


if __name__ == "__main__":
    main()
