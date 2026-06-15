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
        image_path = None
        if image_value:
            p = Path(str(image_value))
            image_path = str(p if p.is_absolute() else self.image_root / p)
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
