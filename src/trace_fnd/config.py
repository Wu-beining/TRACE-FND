from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import yaml


@dataclass
class DataConfig:
    train_path: str = "data/train.jsonl"
    val_path: str = "data/val.jsonl"
    test_path: str = "data/test.jsonl"
    image_root: str = "data/images"
    label_key: str = "label"
    id_key: str = "id"
    text_key: str = "text"
    image_key: str = "image"
    metadata_key: str = "metadata"
    max_train_samples: Optional[int] = None


@dataclass
class EncoderConfig:
    backend: str = "hf"
    text_model_name: str = "roberta-base"
    image_backend: str = "clip"
    image_model_name: str = "openai/clip-vit-base-patch32"
    embedding_dim: int = 256
    freeze_hf: bool = True


@dataclass
class RetrievalConfig:
    max_rounds: int = 2
    top_k: int = 6
    evidence_store_path: str = "data/evidence_store.jsonl"
    kg_path: str = "data/kg_triples.tsv"
    memory_path: str = "data/train.jsonl"
    use_tavily: bool = False
    tavily_api_key_env: str = "TAVILY_API_KEY"
    temporal_filter: bool = True
    cache_dir: Optional[str] = None
    replay_only: bool = False
    text_candidates: int = 6
    visual_candidates: int = 4
    kg_candidates: int = 20
    student_top_k: int = 5
    student: bool = False
    stance_mode: str = "provided"
    qwen_url: Optional[str] = None
    qwen_model: str = "Qwen/Qwen2.5-72B-Instruct"
    nli_path: Optional[str] = None
    agent_cache: Optional[str] = None
    blocked_domains: list[str] = field(default_factory=list)
    retrieval_snapshot: str = "2026-01-01"


@dataclass
class ModelConfig:
    hidden_dim: int = 256
    num_graph_layers: int = 2
    num_relations: int = 16
    num_bases: int = 4
    dropout: float = 0.2
    q_dim: int = 4
    noise_std: float = 0.0


@dataclass
class TrainingConfig:
    warmup_ratio: float = 0.0
    epochs: int = 3
    batch_size: int = 2
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    patience: int = 5
    num_workers: int = 0
    device: str = "auto"
    lambda_hyp: float = 0.50
    lambda_cal: float = 0.10
    lambda_stance: float = 0.30
    lambda_distill: float = 0.20
    lambda_l2: float = 0.0


@dataclass
class InferenceConfig:
    temperature: float = 1.0
    threshold: float = 0.5
    evidence_top_k: int = 5
    batch_size: Optional[int] = None


@dataclass
class Config:
    seed: int = 42
    run_name: str = "trace_fnd_default"
    output_dir: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    encoders: EncoderConfig = field(default_factory=EncoderConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def _update_dataclass(obj: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        if not hasattr(obj, key):
            continue
        current = getattr(obj, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(obj, key, value)
    return obj


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = Config()
    _update_dataclass(cfg, raw)
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    import dataclasses
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataclasses.asdict(cfg), f, allow_unicode=True, sort_keys=False)
