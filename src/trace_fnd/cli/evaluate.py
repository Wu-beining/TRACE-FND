from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from trace_fnd.config import load_config
from trace_fnd.data.dataset import TraceFNDDataset
from trace_fnd.data.collate import TraceCollator
from trace_fnd.modules.encoders import EncoderBundle
from trace_fnd.modules.evidence_planner import EvidencePlanner
from trace_fnd.modules.model import TraceFNDModel
from trace_fnd.pipeline import move_batch_to_device
from trace_fnd.utils.metrics import classification_metrics
from trace_fnd.utils.seed import auto_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    batch_size = args.batch_size if args.batch_size is not None else cfg.inference.batch_size
    if batch_size is None:
        batch_size = cfg.training.batch_size
    if batch_size < 1:
        parser.error("batch size must be positive")
    device = auto_device(cfg.training.device)
    encoders = EncoderBundle(cfg.encoders)
    planner = EvidencePlanner(cfg.retrieval)
    collator = TraceCollator(encoders, planner)
    path = {"train": cfg.data.train_path, "val": cfg.data.val_path, "test": cfg.data.test_path}[args.split]
    dataset = TraceFNDDataset(path, cfg.data, args.split)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=cfg.training.num_workers, collate_fn=collator)
    model = TraceFNDModel(cfg.encoders, cfg.model).to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state.get("model", state), strict=False)
    model.eval()
    y_true, y_prob, rows, batch_sizes = [], [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"eval-{args.split}"):
            batch = move_batch_to_device(batch, device)
            out = model(batch)
            probs = out["prob"].detach().cpu().tolist()
            labels = batch.labels.detach().cpu().int().tolist() if batch.labels is not None else [None] * len(probs)
            batch_sizes.append(len(probs))
            y_prob.extend(probs)
            if batch.labels is not None:
                y_true.extend(labels)
            for pid, label, prob in zip(batch.ids, labels, probs):
                rows.append({"id": pid, "label": label, "fake_probability": prob})
    if y_true and len(y_true) != len(y_prob):
        raise ValueError("Evaluation requires labels for all batches or none")
    metrics = classification_metrics(y_true, y_prob, cfg.inference.threshold, batch_sizes=batch_sizes) if y_true else {}
    result = {
        "metrics": metrics,
        "batch_sizes": batch_sizes,
        "threshold": cfg.inference.threshold,
        "predictions": rows,
    }
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
