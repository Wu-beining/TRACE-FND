from __future__ import annotations

import os
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    # Keep CPU runs responsive on shared machines. Users can override via OMP/MKL env vars.
    try:
        torch.set_num_threads(int(os.getenv("TRACE_FND_NUM_THREADS", "1")))
    except Exception:
        pass


def auto_device(device: str = "auto") -> torch.device:
    try:
        torch.set_num_threads(int(os.getenv("TRACE_FND_NUM_THREADS", "1")))
    except Exception:
        pass
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
