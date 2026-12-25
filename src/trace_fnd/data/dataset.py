from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from torch.utils.data import Dataset

from trace_fnd.config import DataConfig
from trace_fnd.schema import Post
from trace_fnd.utils.io import read_jsonl


class TraceFNDDataset(Dataset):
    def __init__(self, path: str, data_cfg: DataConfig, split: str = "train", max_samples: Optional[int] = None):
        self.path = Path(path)
        self.data_cfg = data_cfg
        self.split = split
        rows = read_jsonl(path)
        if max_samples is not None:
            rows = rows[:max_samples]
        self.rows = rows
        self.image_root = Path(data_cfg.image_root)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Post:
        row = self.rows[idx]
        image_value = row.get(self.data_cfg.image_key)
        def resolve_image(value):
            return str(self.image_root / str(value))

        if isinstance(image_value, list):
            image_path = [resolve_image(v) for v in image_value if v]
        else:
            image_path = resolve_image(image_value) if image_value else None
        label = row.get(self.data_cfg.label_key)
        if label is not None:
            label = int(label)
        return Post(
            post_id=str(row.get(self.data_cfg.id_key, idx)),
            text=str(row.get(self.data_cfg.text_key, "")),
            image_path=image_path,
            metadata=dict(row.get(self.data_cfg.metadata_key, {}) or {}),
            label=label,
        )


def validate_splits(cfg: DataConfig, required: tuple[str, ...]) -> None:
    seen = set()
    for split in ("train", "val", "test"):
        path = Path(getattr(cfg, f"{split}_path"))
        if not path.exists() and split not in required:
            continue
        rows = read_jsonl(path)
        if not rows and split in required:
            raise ValueError(f"Missing or empty {split} split: {path}")
        for row in rows:
            pid = str(row.get(cfg.id_key, "")).strip()
            if row.get(cfg.id_key) is None or not pid or pid in seen:
                raise ValueError(f"Missing or duplicate sample ID in {split}: {pid}")
            seen.add(pid)
            if split in required and row.get(cfg.label_key) not in (0, 1, "0", "1"):
                raise ValueError(f"Missing or invalid label in {split}: {pid}")
