from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from trace_fnd.config import load_config, save_config
from trace_fnd.data.dataset import TraceFNDDataset, validate_splits
from trace_fnd.data.collate import TraceCollator
from trace_fnd.modules.encoders import EncoderBundle
from trace_fnd.modules.evidence_planner import EvidencePlanner
from trace_fnd.modules.model import TraceFNDModel, load_model
from trace_fnd.modules.losses import trace_fnd_loss
from trace_fnd.pipeline import move_batch_to_device
from trace_fnd.utils.metrics import classification_metrics
from trace_fnd.utils.seed import auto_device, set_seed


def run_epoch(model, loader, optimizer, device, cfg, train: bool, scheduler=None, teacher=None):
    model.train(train)
    losses = []
    supervised = 0
    y_true, y_prob = [], []
    for batch in tqdm(loader, desc="train" if train else "eval", leave=False):
        teacher_out = None
        if train and teacher is not None:
            batch, teacher_batch = batch
            if batch.ids != teacher_batch.ids:
                raise ValueError("Distillation sample mismatch")
            with torch.no_grad():
                teacher_out = teacher(move_batch_to_device(teacher_batch, device))
        batch = move_batch_to_device(batch, device)
        if batch.stance_labels is not None:
            supervised += batch.stance_labels.numel()
        if batch.labels is None:
            raise ValueError("Training and validation require labels")
        with torch.set_grad_enabled(train):
            out = model(batch)
            loss_dict = trace_fnd_loss(
                out, batch.labels, cfg.training.lambda_hyp, cfg.training.lambda_cal,
                stance_labels=batch.stance_labels, lambda_stance=cfg.training.lambda_stance,
                teacher=teacher_out, lambda_distill=cfg.training.lambda_distill,
            )
            loss = loss_dict["total"]
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.training.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        losses.append(float(loss.detach().cpu().item()))
        y_true.extend(batch.labels.detach().cpu().int().tolist())
        y_prob.extend(out["prob"].detach().cpu().tolist())
    metrics = classification_metrics(y_true, y_prob, 0.5)
    if train and teacher is None and cfg.retrieval.stance_mode == "learned" and not supervised:
        raise ValueError("No agreed evidence-target labels in this training epoch")
    metrics["stance_pairs"] = supervised
    metrics["loss"] = sum(losses) / max(1, len(losses))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--student-hidden", type=int, default=128)
    parser.add_argument("--student-layers", type=int, default=1)
    parser.add_argument("--noise-std", type=float)
    parser.add_argument("--qwen-url")
    parser.add_argument("--nli-path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_splits(cfg.data, ("train", "val"))
    if args.seed is not None:
        cfg.seed = args.seed
        cfg.run_name += f"_seed{cfg.seed}"
    if not 0 <= cfg.training.warmup_ratio <= 1:
        parser.error("warmup_ratio must be in [0, 1]")
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.noise_std is not None:
        cfg.model.noise_std = args.noise_std
    if args.qwen_url:
        cfg.retrieval.qwen_url = args.qwen_url
    if args.nli_path:
        cfg.retrieval.nli_path = args.nli_path
        cfg.retrieval.stance_mode = "learned"
    if args.student_hidden < 2 or args.student_layers < 1:
        parser.error("Student requires hidden dimension >= 2 and at least one graph layer")
    if cfg.training.num_workers:
        parser.error("Set num_workers=0 to keep the stance classifier synchronized")
    if cfg.retrieval.student and not args.teacher_checkpoint:
        parser.error("Student training requires --teacher-checkpoint")
    set_seed(cfg.seed)
    device = auto_device(cfg.training.device)
    teacher = None
    if args.teacher_checkpoint:
        teacher_cfg = deepcopy(cfg)
        teacher, _ = load_model(teacher_cfg, args.teacher_checkpoint, device)
        if teacher_cfg.retrieval.student:
            parser.error("Expected a Teacher checkpoint")
        teacher.requires_grad_(False)
        cfg.retrieval.stance_mode = teacher_cfg.retrieval.stance_mode
        cfg.retrieval.student = True
        cfg.model.hidden_dim = args.student_hidden
        cfg.model.num_graph_layers = args.student_layers
        cfg.run_name += "_student"
    elif cfg.retrieval.stance_mode == "learned":
        if not (cfg.retrieval.nli_path and cfg.retrieval.qwen_url and cfg.training.lambda_stance > 0):
            parser.error("Learned stance requires nli_path, qwen_url and positive lambda_stance")
    if cfg.retrieval.qwen_url and not cfg.retrieval.agent_cache:
        cfg.retrieval.agent_cache = str(Path(cfg.output_dir) / cfg.run_name / "agents")
    out_dir = Path(cfg.output_dir) / cfg.run_name
    if args.teacher_checkpoint and Path(args.teacher_checkpoint).resolve() == (out_dir / "best.pt").resolve():
        parser.error("Choose a different output directory for the Student")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    encoders = EncoderBundle(cfg.encoders)
    model = TraceFNDModel(cfg.encoders, cfg.model).to(device)
    if teacher is not None:
        model.stance_head.load_state_dict(teacher.stance_head.state_dict())
    model.stance_head.requires_grad_(teacher is None and cfg.retrieval.stance_mode == "learned")
    train_collator = TraceCollator(encoders, EvidencePlanner(cfg.retrieval, "train"), model,
                                   train=True, distill=teacher is not None)
    val_collator = TraceCollator(encoders, EvidencePlanner(cfg.retrieval, "val"), model)
    train_data = TraceFNDDataset(cfg.data.train_path, cfg.data, "train", cfg.data.max_train_samples)
    val_data = TraceFNDDataset(cfg.data.val_path, cfg.data, "val")
    train_loader = DataLoader(train_data, batch_size=cfg.training.batch_size, shuffle=True, num_workers=cfg.training.num_workers, collate_fn=train_collator)
    val_loader = DataLoader(val_data, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.training.num_workers, collate_fn=val_collator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)

    warmup = math.ceil(cfg.training.warmup_ratio * len(train_loader) * cfg.training.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup)
    ) if warmup else None
    best_f1 = -1.0
    bad = 0
    history = []
    for epoch in range(1, cfg.training.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, cfg, train=True, scheduler=scheduler, teacher=teacher)
        val_metrics = run_epoch(model, val_loader, optimizer, device, cfg, train=False)
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        print(json.dumps(row, indent=2, ensure_ascii=False))
        f1 = val_metrics.get("macro_f1", 0.0)
        if f1 > best_f1:
            best_f1 = f1
            bad = 0
            torch.save({
                "model": model.state_dict(), "seed": cfg.seed, "best_f1": best_f1,
                "model_config": asdict(cfg.model), "encoder_config": asdict(cfg.encoders),
                "qwen_model": cfg.retrieval.qwen_model if cfg.retrieval.qwen_url else None,
                "student": cfg.retrieval.student, "stance_mode": cfg.retrieval.stance_mode,
                "cfg": str(out_dir / "config.yaml"),
            }, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= cfg.training.patience:
                break
    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"Saved best checkpoint to {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
