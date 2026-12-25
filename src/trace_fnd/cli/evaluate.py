from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from trace_fnd.config import load_config, save_config
from trace_fnd.data.dataset import TraceFNDDataset, validate_splits
from trace_fnd.data.collate import TraceCollator
from trace_fnd.modules.encoders import EncoderBundle
from trace_fnd.modules.evidence_planner import EvidencePlanner
from trace_fnd.modules.model import TraceFNDModel
from trace_fnd.pipeline import move_batch_to_device
from trace_fnd.utils.metrics import classification_metrics, calibrated_probabilities, fit_calibration
from trace_fnd.utils.seed import auto_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fit-calibration", metavar="OUTPUT_YAML")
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
    if args.fit_calibration and args.split != "val":
        parser.error("Calibration can only be fitted on the validation split")
    validate_splits(cfg.data, (args.split,))
    device = auto_device(cfg.training.device)
    model = TraceFNDModel(cfg.encoders, cfg.model).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state.get("model", state), strict=True)
    model.eval()
    seed = state.get("seed")
    if seed is not None:
        cfg.seed = seed
    encoders = EncoderBundle(cfg.encoders)
    planner = EvidencePlanner(cfg.retrieval, args.split)
    collator = TraceCollator(encoders, planner)
    path = {"train": cfg.data.train_path, "val": cfg.data.val_path, "test": cfg.data.test_path}[args.split]
    dataset = TraceFNDDataset(path, cfg.data, args.split)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collator)
    logits, labels, ids, batch_sizes = [], [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"eval-{args.split}"):
            batch = move_batch_to_device(batch, device)
            scores = model(batch)["logits"].cpu().tolist()
            if batch.labels is None or len(scores) != len(batch.ids) or len(scores) != len(batch.labels):
                raise ValueError("Expected one prediction and label per sample")
            logits.extend(scores)
            labels.extend(batch.labels.cpu().int().tolist())
            ids.extend(batch.ids)
            batch_sizes.append(len(scores))
    if len(ids) != len(dataset) or len(set(ids)) != len(ids):
        raise ValueError("Incomplete or duplicate predictions")
    if args.fit_calibration:
        cfg.inference.temperature, cfg.inference.threshold = fit_calibration(logits, labels)
        save_config(cfg, args.fit_calibration)
    probs = calibrated_probabilities(logits, cfg.inference.temperature).tolist()
    metrics = classification_metrics(labels, probs, cfg.inference.threshold, batch_sizes=batch_sizes)
    result = {
        "seed": seed,
        "split": args.split,
        "temperature": cfg.inference.temperature,
        "decision_rule": ">",
        "metrics": metrics,
        "retrieval": planner.summary(),
        "batch_sizes": batch_sizes,
        "threshold": cfg.inference.threshold,
        "predictions": [
            {"id": pid, "label": label, "logit": score, "fake_probability": prob}
            for pid, label, score, prob in zip(ids, labels, logits, probs)
        ],
    }
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
